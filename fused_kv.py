"""
Fused low-bit KV decode attention for QuantizedKVCache (docs/fused_kernel.md)

QuantKVLayer.attend dequantizes the stored INT4 / INT2 tokens to the model dtype in tiles of 4096 tokens, runs
FlashAttention on each tile and merges the tiles by log-sum-exp: about 15 kernels per tile and layer, and every
dequantized tile goes through global memory. With cache.fused_attn, a call with at most cache.fused_max_q queries
(decode, the question prefill) runs instead:

    kernels/kivi/fused_decode.cu (OSCAR / minmax first transform the queries: q @ R_k or q * key std, plus q . key
        mean as an additive bias, in a small kernel), then one launch: split-K decode over the INT codes and over the FP16 part (system
        tokens, recent frames, text; causal like FlashAttention): scores, softmax and value sum in one kernel
    combine kernel: merge the splits, rotating the quantized splits' OSCAR values back (o @ R_v^T)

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
# FUSED_KV_SINGLE=1: one kernel launch per call (query transform + partials + merge); default: 3 launches.
# FUSED_KV_GRAPH=1 (with single): replay a captured CUDA graph per (call site, shapes); prototype, see FusedGraphCache
SINGLE_LAUNCH = os.environ.get("FUSED_KV_SINGLE", "0") == "1"
USE_GRAPH = os.environ.get("FUSED_KV_GRAPH", "0") == "1"
TARGET_BLOCKS = int(os.environ.get("FUSED_KV_TARGET_BLOCKS", 256))  # split-K: about this many blocks per call
_ext = None


def load_extension(verbose: bool = False):
    """Compile (first call, cached in TORCH_EXTENSIONS_DIR) and import the CUDA extension"""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        build_dir = os.environ.get("FUSED_EXT_DIR")  # per-worktree build dir (keeps other checkouts' .so intact)
        if build_dir:
            os.makedirs(build_dir, exist_ok=True)
        _ext = load(
            name="infinipot_fused_kv",
            build_directory=build_dir or None,
            sources=[os.path.join(KERNEL_DIR, f) for f in ("pybind.cpp", "fused_decode.cu", "gemv_cuda.cu")],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math", "-U__CUDA_NO_HALF_OPERATORS__",
                               "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                               "--expt-relaxed-constexpr"],
            verbose=verbose,
        )
    return _ext


def _pick_chunk(n_tokens: int, n_heads: int, n_rows: int) -> int:
    """Tokens per split: enough splits for about TARGET_BLOCKS blocks, in whole tiles"""
    row_blocks = -(-n_rows // 8)
    splits = max(1, TARGET_BLOCKS // (n_heads * row_blocks))
    chunk = -(-max(1, n_tokens) // splits)
    return -(-chunk // TILE) * TILE


class FusedKV:
    """
    Quantized tokens of one layer in the kernel's layout (views of the stored tensors where possible).

    bits: 2 / 4. kmode: 0 = keys per channel over token groups (KIVI), 1 = keys per token (OSCAR, minmax).
    k_codes, v_codes: int32 [H, Nmax, D * bits / 32]. kmode 0: k_scale / k_zero [H, G, D], pos int32 [H, Nmax], lut
    int32 (key group id -> row of k_scale), sys_len, group_shift (log2 of the key group size). kmode 1: k_scale /
    k_zero [H, Nmax, KG]. v_scale / v_zero [H, Nmax, VG]. All statistics share one dtype (fp16 or fp32).
    lens int32 [H]: tokens kept per head (<= Nmax; rows past lens[h] are padding and never read).
    key_map [H, D, D + 1] fp32 or None: the quantized tokens see q @ key_map (column D: additive score bias, e.g.
    q . mean; computed by the kernel); None = the raw query.
    rot_v [D, D] fp32 or None: the value sum is rotated back as out @ rot_v^T (rot_v_t = rot_v^T, contiguous).
    """

    def __init__(self, bits, kmode, k_codes, k_scale, k_zero, v_codes, v_scale, v_zero, lens, pos=None, lut=None,
                 sys_len=0, group_shift=0, key_map=None, rot_v=None):
        self.bits, self.kmode = bits, kmode
        self.k_codes, self.k_scale, self.k_zero = k_codes, k_scale, k_zero
        self.v_codes, self.v_scale, self.v_zero = v_codes, v_scale, v_zero
        self.lens, self.pos, self.lut = lens, pos, lut
        self.sys_len, self.group_shift = sys_len, group_shift
        self.key_map, self.rot_v = key_map, rot_v
        self.rot_v_t = None if rot_v is None else rot_v.float().T.contiguous()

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


def _default_chunk(q: torch.Tensor, kv: FusedKV, k_fp: Optional[torch.Tensor]) -> int:
    """fused_attention's split size for q [1, Hq, Sq, D] and the FP16 part k_fp [1, H, Lf, D] (or None)"""
    H = kv.k_codes.shape[0]
    return _pick_chunk(kv.n_max + (0 if k_fp is None else k_fp.shape[2]), H, q.shape[1] // H * q.shape[2])


def fused_attention(q: torch.Tensor, kv: FusedKV, scale: float, k_fp: Optional[torch.Tensor] = None,
                    v_fp: Optional[torch.Tensor] = None, chunk: Optional[int] = None, single: Optional[bool] = None,
                    counters: Optional[torch.Tensor] = None):
    """
    Attention of q [1, Hq, Sq, D] (model dtype) over the quantized tokens (no mask: every stored token precedes the
    queries) and the FP16 part k_fp / v_fp [1, H, Lf, D] if given (causal, bottom-right aligned like FlashAttention:
    query s sees FP16 tokens j <= Lf - Sq + s), in one kernel launch plus the merge.
    Returns out [1, Sq, Hq, D] in q's dtype and lse [Hq, Sq] fp32 (natural log, of everything attended).
    counters (single launch only): zeroed int32 buffer of >= H * ceil(group * Sq / 8), owned by the caller (required
    under CUDA-graph capture); default: one buffer per (device, current stream).
    """
    ext = load_extension()
    _, Hq, Sq, D = q.shape
    assert D == HEAD_DIM, f"the fused kernel supports head_dim {HEAD_DIM}"
    H = kv.k_codes.shape[0]
    group = Hq // H
    R = group * Sq
    key_map = _empty(q.device) if kv.key_map is None else kv.key_map
    if k_fp is None:
        k_fp = v_fp = _empty(q.device)
    else:
        k_fp, v_fp = k_fp[0], v_fp[0]
    if chunk is None:
        chunk = _pick_chunk(kv.n_max + (k_fp.shape[1] if k_fp.dim() == 3 else 0), H, R)
    if single if single is not None else SINGLE_LAUNCH:
        if counters is None:
            assert not torch.cuda.is_current_stream_capturing(), "pass counters owned by the graph when capturing"
            counters = _counters(q.device, H * -(-R // 8))
        args = (q, key_map, kv.k_codes, kv.k_scale, kv.k_zero, kv.pos if kv.kmode == 0 else kv.lens,
                kv.lut if kv.kmode == 0 else kv.lens, kv.v_codes, kv.v_scale, kv.v_zero, kv.lens, k_fp, v_fp, kv.bits,
                kv.kmode, kv.sys_len, kv.group_shift, chunk, scale, kv.rot_v_t, counters)
        out, lse = ext.fused_decode_single(*args)
        return out, lse
    o_part, m_part, l_part, n_qsplits = ext.fused_decode_partial(
        q, key_map, kv.k_codes, kv.k_scale, kv.k_zero, kv.pos if kv.kmode == 0 else kv.lens,
        kv.lut if kv.kmode == 0 else kv.lens, kv.v_codes, kv.v_scale, kv.v_zero, kv.lens, k_fp, v_fp, kv.bits,
        kv.kmode, kv.sys_len, kv.group_shift, chunk, scale)
    return ext.fused_decode_combine(o_part, m_part, l_part, n_qsplits, kv.rot_v_t, group, Sq, q.dtype)


_EMPTY = {}
_COUNTERS = {}


def _counters(device, n: int) -> torch.Tensor:
    """
    Zeroed int32 split counters for an eager single-launch call (the kernel leaves them zeroed; grown on demand).
    One buffer per (device, current stream): calls on one stream are ordered, so they can share it; calls on
    different streams never do. Allocated on that stream, so a grown-out buffer is freed in stream order.
    """
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    buf = _COUNTERS.get(key)
    if buf is None or buf.numel() < n:
        buf = torch.zeros(max(n, 1024), dtype=torch.int32, device=device)
        _COUNTERS[key] = buf
    return buf


def _sig(t: Optional[torch.Tensor]):
    """Everything about a captured tensor argument the graph depends on"""
    return None if t is None else (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)


class FusedGraphCache:
    """
    Prototype CUDA-graph decode: capture fused_attention once per (key, shapes) on static input buffers and replay.
    Only pays off where shapes repeat (e.g. the microbenchmark, or a decode loop with a fixed-size FP16 window);
    in the eval loop the FP16 part grows by one token per step, so every step is a new shape.
    The key covers every captured argument (KV tensor pointers / shapes / strides / dtypes, q / FP16 shapes and
    dtypes, scale, bits, kmode, sys_len, group_shift, chunk) and the current CUDA stream, so different streams never
    share an entry's static buffers or counters. Each entry owns its counters buffer (allocated before
    capture, re-zeroed by the kernel on every replay) and holds the KV tensors, so their memory is never reused while
    the graph exists. Replays and eager calls on other streams never share counters with it.
    """

    def __init__(self):
        self.graphs = {}

    def run(self, key, q, kv, scale, k_fp=None, v_fp=None, chunk=None):
        if chunk is None:
            chunk = _default_chunk(q, kv, k_fp)
        kv_tensors = (kv.k_codes, kv.k_scale, kv.k_zero, kv.v_codes, kv.v_scale, kv.v_zero, kv.lens, kv.pos, kv.lut,
                      kv.key_map, kv.rot_v_t)
        shape_key = (key, tuple(q.shape), q.dtype, q.device, torch.cuda.current_stream(q.device).cuda_stream,
                     None if k_fp is None else (tuple(k_fp.shape), k_fp.dtype),
                     None if v_fp is None else (tuple(v_fp.shape), v_fp.dtype),
                     tuple(_sig(t) for t in kv_tensors), float(scale), kv.bits, kv.kmode, kv.sys_len, kv.group_shift,
                     chunk)
        entry = self.graphs.get(shape_key)
        if entry is None:
            static_q = q.clone()
            static_kf = None if k_fp is None else k_fp.clone()
            static_vf = None if v_fp is None else v_fp.clone()
            H = kv.k_codes.shape[0]
            counters = torch.zeros(H * -(-(q.shape[1] // H * q.shape[2]) // 8), dtype=torch.int32, device=q.device)
            # warm up (allocator); the kernel leaves counters zeroed
            fused_attention(static_q, kv, scale, static_kf, static_vf, chunk=chunk, single=True, counters=counters)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out, lse = fused_attention(static_q, kv, scale, static_kf, static_vf, chunk=chunk, single=True,
                                           counters=counters)
            refs = (kv, kv_tensors, counters)  # keep the captured buffers alive (and their addresses unreused)
            entry = (graph, static_q, static_kf, static_vf, out, lse, refs)
            self.graphs[shape_key] = entry
        graph, static_q, static_kf, static_vf, out, lse, _ = entry
        static_q.copy_(q)
        if static_kf is not None:
            static_kf.copy_(k_fp)
            static_vf.copy_(v_fp)
        graph.replay()
        return out, lse


def _empty(device):
    """Empty tensor for the optional kernel arguments (one per device)"""
    if device not in _EMPTY:
        _EMPTY[device] = torch.empty(0, device=device)
    return _EMPTY[device]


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
        if layer.k_mean is not None or key_map is not None:
            # Column D: the additive score bias q . key mean (zero without key centering)
            mean = (torch.zeros(H, D, 1, device=device) if layer.k_mean is None
                    else layer.k_mean[0, :, 0].float().unsqueeze(-1))  # [H, D, 1]
            base = key_map if key_map is not None else torch.eye(D, device=device).expand(H, D, D)
            key_map = torch.cat([base, mean], dim=-1).contiguous()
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
    """QuantKVLayer.attend with the fused kernel (FP16 part included): query [1, Hq, Sq, D] -> [1, Sq, Hq, D]"""
    fp_k, fp_v = layer.fp_k, layer.fp_v
    if not (fp_k.is_contiguous() and fp_v.is_contiguous()):
        fp_k, fp_v = fp_k.contiguous(), fp_v.contiguous()
    out, _ = fused_attention(query, layer_view(layer), scaling, fp_k, fp_v)
    return out
