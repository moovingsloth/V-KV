"""
Fused low-bit KV decode attention for QuantizedKVCache (docs/fused_kernel.md)

QuantKVLayer.attend dequantizes the stored INT4 / INT2 tokens to the model dtype in tiles of 4096 tokens, runs
FlashAttention on each tile and merges the tiles by log-sum-exp: about 15 kernels per tile and layer, and every
dequantized tile goes through global memory. With cache.fused_attn, a call with at most cache.fused_max_q queries
(decode, the question prefill) runs instead:

    FlashAttention over the FP16 part (system tokens, recent frames, text)  -> out_fp, lse_fp
    one bmm of the queries with the key transform (OSCAR R_k / minmax std, and the key mean as a bias column)
    kernels/kivi/fused_decode.cu: split-K decode over the INT codes (scores, softmax, value sum in one kernel)
    combine kernel: merge the splits, rotate OSCAR values back (o @ R_v^T), merge with (out_fp, lse_fp)

Format: the stored uint8 packs (value i of a byte at bits [i * bits, (i + 1) * bits)) are, read as little-endian int32,
exactly KIVI's int32 pack along head_dim (value j of a word at bits [j * bits, (j + 1) * bits)), so the kernel reads
the stored tensors through a zero-copy int32 view; nothing is re-packed or duplicated. KIVI packs its keys along
tokens because a key group (32 consecutive tokens) shares one scale / zero point per channel; after per-head eviction
the tokens of a group are scattered and every head keeps a different subset, so keys stay packed along head_dim and
each token finds its group's statistics through a small lookup table group id -> live row (built once per
compression, aux_bytes()).

The extension is compiled on first use with torch.utils.cpp_extension.load (JIT) for the local GPU. Environment:
scripts/fused_env.sh (CUDA_HOME, TORCH_CUDA_ARCH_LIST, TORCH_EXTENSIONS_DIR, ninja / setuptools on PYTHONPATH).
"""

import os
from typing import Optional

import torch

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "kivi")
HEAD_DIM = 128
TILE = 64  # tokens per tile of the kernel; split sizes are multiples of it
TARGET_BLOCKS = 256  # split-K: aim for about this many thread blocks per call
_ext = None


def load_extension(verbose: bool = False):
    """Compile (first call, cached in TORCH_EXTENSIONS_DIR) and import the CUDA extension"""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        _ext = load(
            name="infinipot_fused_kv",
            sources=[os.path.join(KERNEL_DIR, f) for f in ("pybind.cpp", "fused_decode.cu", "gemv_cuda.cu")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math", "-U__CUDA_NO_HALF_OPERATORS__",
                               "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                               "--expt-relaxed-constexpr"],
            verbose=verbose,
        )
    return _ext


def _pick_chunk(n_max: int, n_heads: int, n_rows: int) -> int:
    """Tokens per split: enough splits for about TARGET_BLOCKS blocks, in whole tiles"""
    row_blocks = -(-n_rows // 8)
    splits = max(1, TARGET_BLOCKS // (n_heads * row_blocks))
    chunk = -(-max(1, n_max) // splits)
    return -(-chunk // TILE) * TILE


class FusedKV:
    """
    Quantized tokens of one layer in the kernel's layout (views of the stored tensors where possible).

    bits: 2 / 4. kmode: 0 = keys per channel over token groups (KIVI), 1 = keys per token (OSCAR, minmax).
    k_codes, v_codes: int32 [H, Nmax, D * bits / 32]. kmode 0: k_scale / k_zero [H, G, D], pos int32 [H, Nmax], lut
    int32 (key group id -> row of k_scale), sys_len, group_shift (log2 of the key group size). kmode 1: k_scale /
    k_zero [H, Nmax, KG]. v_scale / v_zero [H, Nmax, VG]. All statistics share one dtype (fp16 or fp32).
    lens int32 [H]: tokens kept per head (<= Nmax; rows past lens[h] are padding and never read).
    key_map [H, D, D + 1] fp32 or None: queries become q @ key_map (column D: additive score bias, e.g. q . mean).
    rot_v [D, D] fp32 or None: the value sum is rotated back as out @ rot_v^T.
    """

    def __init__(self, bits, kmode, k_codes, k_scale, k_zero, v_codes, v_scale, v_zero, lens, pos=None, lut=None,
                 sys_len=0, group_shift=0, key_map=None, rot_v=None):
        self.bits, self.kmode = bits, kmode
        self.k_codes, self.k_scale, self.k_zero = k_codes, k_scale, k_zero
        self.v_codes, self.v_scale, self.v_zero = v_codes, v_scale, v_zero
        self.lens, self.pos, self.lut = lens, pos, lut
        self.sys_len, self.group_shift = sys_len, group_shift
        self.key_map, self.rot_v = key_map, rot_v

    @property
    def n_max(self) -> int:
        return self.k_codes.shape[1]


def as_int32_pack(packed: torch.Tensor) -> torch.Tensor:
    """uint8 pack [..., D * bits / 8] (quant_kv.pack_codes) -> KIVI int32 pack [..., D * bits / 32], zero-copy"""
    assert packed.dtype == torch.uint8 and packed.shape[-1] % 4 == 0
    return packed.contiguous().view(torch.int32)


def kivi_token_pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Codes [..., T, D] (integers) -> KIVI's key layout: int32 [..., T * bits / 32, D], packed along tokens
    (new_pack.pack_tensor(pack_dim=2)). Only for the no-eviction KIVI baseline of the microbenchmark.
    """
    per = 32 // bits
    c = codes.to(torch.int32).reshape(*codes.shape[:-2], codes.shape[-2] // per, per, codes.shape[-1])
    out = torch.zeros_like(c[..., 0, :])
    for i in range(per):
        out |= c[..., i, :] << (bits * i)
    return out


def fused_attention(q: torch.Tensor, kv: FusedKV, scale: float, out_fp: Optional[torch.Tensor] = None,
                    lse_fp: Optional[torch.Tensor] = None, chunk: Optional[int] = None):
    """
    Attention of q [1, Hq, Sq, D] (model dtype) over the quantized tokens, merged with an FP16 part given as
    FlashAttention's (out_fp [1, Sq, Hq, D], lse_fp [1, Hq, Sq]) if any. No mask: every stored token precedes the
    queries. Returns out [1, Sq, Hq, D] in q's dtype and lse [Hq, Sq] fp32 (natural log, of everything merged).
    """
    ext = load_extension()
    _, Hq, Sq, D = q.shape
    assert D == HEAD_DIM, f"the fused kernel supports head_dim {HEAD_DIM}"
    H = kv.k_codes.shape[0]
    group = Hq // H
    R = group * Sq
    qh = q[0].reshape(H, R, D)  # row g * Sq + s = query head h * group + g, query s
    if kv.key_map is not None:
        qk = torch.bmm(qh.float(), kv.key_map)  # [H, R, D + 1]
    else:
        qk = qh.float().contiguous()
    if chunk is None:
        chunk = _pick_chunk(kv.n_max, H, R)
    empty = kv.lens  # placeholder for the unused pos / lut arguments of kmode 1
    o_part, m_part, l_part = ext.fused_decode_partial(
        qk, kv.k_codes, kv.k_scale, kv.k_zero, kv.pos if kv.kmode == 0 else empty,
        kv.lut if kv.kmode == 0 else empty, kv.v_codes, kv.v_scale, kv.v_zero, kv.lens, kv.bits, kv.kmode,
        kv.sys_len, kv.group_shift, chunk, scale)
    if out_fp is not None:
        out_fp, lse_fp = out_fp.contiguous(), lse_fp.contiguous()
    return ext.fused_decode_combine(o_part, m_part, l_part, kv.rot_v, out_fp, lse_fp, group, Sq, q.dtype)


# ---------------------------------------------------------------------------
# QuantKVLayer -> FusedKV
# ---------------------------------------------------------------------------

def layer_view(layer) -> FusedKV:
    """
    The layer's stored tokens as a FusedKV (cached until the next compression). Every head keeps the same number of
    tokens in QuantKVLayer, so lens = N for all heads; positions differ per head and do not matter here (RoPE is
    applied before caching, and all stored tokens precede the queries).
    """
    key = (layer.n_compress, layer.num_quant())
    cached = getattr(layer, "_fused_view", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    cache = layer.cache
    H, N, D = layer.k_codes.shape[1], layer.num_quant(), layer.k_codes.shape[-1] * 8 // cache.bits
    device = layer.k_codes.device
    lens = torch.full((H,), N, dtype=torch.int32, device=device)
    kc, vc = as_int32_pack(layer.k_codes[0]), as_int32_pack(layer.v_codes[0])
    vs, vz = layer.v_scale[0], layer.v_zero[0]
    if cache.quantizer == "kivi":
        groups = layer.k_groups.long()
        lut = torch.full((int(groups.max()) + 1 if groups.numel() else 1,), -1, dtype=torch.int32, device=device)
        lut[groups] = torch.arange(groups.numel(), dtype=torch.int32, device=device)
        gs = cache.group_size
        assert gs & (gs - 1) == 0, "KIVI key group size must be a power of two"
        view = FusedKV(cache.bits, 0, kc, layer.k_scale[0], layer.k_zero[0], vc, vs, vz, lens,
                       pos=layer.pos[0], lut=lut, sys_len=cache.sys_len, group_shift=gs.bit_length() - 1)
    else:
        if cache.quantizer == "oscar":
            rot_k, rot_v = layer._rotations(device)
            key_map = rot_k.float().unsqueeze(0).expand(H, D, D)
        else:  # minmax: keys quantized as (k - mean) / std
            rot_v = None
            key_map = None
            if layer.k_std is not None:
                key_map = torch.diag_embed(layer.k_std[0, :, 0].float())  # [H, D, D]
        if layer.k_mean is not None:
            mean = layer.k_mean[0, :, 0].float().unsqueeze(-1)  # [H, D, 1]
            base = key_map if key_map is not None else torch.eye(D, device=device).expand(H, D, D)
            key_map = torch.cat([base, mean], dim=-1)
        key_map = None if key_map is None else key_map.contiguous()
        view = FusedKV(cache.bits, 1, kc, layer.k_scale[0], layer.k_zero[0], vc, vs, vz, lens, key_map=key_map,
                       rot_v=None if rot_v is None else rot_v.float().contiguous())
    layer._fused_view = (key, view)
    return view


def aux_bytes(layer) -> int:
    """Bytes the fused path adds to the layer's stored tensors: the KIVI lookup table key group id -> row (int32)"""
    if layer.cache.quantizer != "kivi" or layer.k_groups is None or layer.k_groups.numel() == 0:
        return 0
    return (int(layer.k_groups.max()) + 1) * torch.iinfo(torch.int32).bits // 8


def attend(layer, query: torch.Tensor, scaling: float) -> torch.Tensor:
    """QuantKVLayer.attend with the fused kernel: query [1, Hq, Sq, D] -> [1, Sq, Hq, D]"""
    from quant_kv import attention_with_lse
    q = query.transpose(1, 2)
    k_fp, v_fp = layer.fp_k.transpose(1, 2), layer.fp_v.transpose(1, 2)
    out_fp, lse_fp = attention_with_lse(q, k_fp, v_fp, True, scaling, True)
    out, _ = fused_attention(query, layer_view(layer), scaling, out_fp, lse_fp)
    return out
