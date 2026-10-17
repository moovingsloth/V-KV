"""
Mixed-precision KV cache for InfiniPot-V block processing (--kv_bits 4 / 2)

Layout of each layer's cache (tokens kept in temporal order):
    [system tokens | selected past tokens (INT4/INT2) | recent frames + new block + text (FP16)]

- System tokens and the most recent `recent_frames` frames stay in FP16 (the model dtype).
- Older tokens are ranked with the InfiniPot-V TaR + VaN scores and kept, per KV head, until the byte budget is
  full. They are quantized once (asymmetric, groups of 64 values along head_dim, fp16 scale/zero) and never
  re-quantized; later compressions only keep or drop them.
- infinipot-v-coverage keeps the InfiniPot-V core (the tokens FP16 eviction keeps in the same bytes) and spends the
  rest of the byte budget on spatiotemporal cells (time bin x square of tokens) the core leaves empty, least covered
  cells first.
- Budgets are bytes. The packed codes, scales, zero points, int32 token positions and the key channel statistics are
  all counted (`nbytes()` sums the real tensor sizes).
- Attention runs over the FP16 part with FlashAttention (causal) and over the quantized part tile by tile: each tile
  is dequantized, attended without a mask (every stored past token precedes the queries) and merged with the
  log-sum-exp of the other parts. The whole quantized past is never dequantized at once.

Three quantizers:
- "minmax" (default): the format above, keys normalized per channel first.
- "oscar": OSCAR (arXiv 2605.17757, third_party/OSCAR). Each token row is rotated by a per-layer orthogonal matrix
  calibrated offline (keys: eigenbasis of the query covariance, values: of the attention-weighted value covariance,
  then Hadamard and bit-reversal permutation), clipped at a per-row quantile of |x| and quantized min-max over the
  whole head_dim (one group) with fp32 scale / zero point, as in OSCAR's SGLang kernels. Dequantization rotates back.
  The rotations are fixed model constants (like weights) and are not counted in the KV bytes.
  Key centering (default on, oscar_center_keys): the per-channel key mean of each layer and head, fixed at the first
  compression and counted in the KV bytes, is subtracted before the rotation. Qwen2's k_proj bias gives every key
  the same large offset (94-100 % of the key energy in Qwen2-VL-7B); a per-row 2-bit grid spent on that offset
  leaves almost nothing for the token-specific part (key SQNR 8 dB vs 20 dB centered, docs/oscar_int2.md).
- "kivi": KIVI (arXiv 2402.02750) with the paper's defaults, docs/kivi_int4.md. Keys per channel: asymmetric min-max
  over groups of 32 consecutive tokens (one fp16 scale / zero point per channel and group); values per token: groups of
  32 values along head_dim. The groups are formed in time over the FP16 candidates before selection, so a kept token
  has exactly the codes KIVI gives it on the full stream; eviction only drops tokens. A K group's scale / zero stay
  stored as long as any head keeps one of its tokens (k_groups lists the live groups), and the byte budget counts
  them, so the number of kept tokens is fitted to the bytes they and their live groups take (_kivi_fit).
  The group size (32 tokens per key group, 32 values per value group) is kivi_group_size (--kivi_group_size).
  Residual: KIVI's 128 most recent FP16 tokens are subsumed by the recent FP16 frames (recent_frames is raised to
  ceil(128 / tokens per frame) if it covers fewer); old tokens that do not fill a whole K group of 32 (at most 31,
  just before the recent frames) also stay FP16 until the next compression (fp_carry). No key normalization.

Adaptive pooling (adaptive_pooling=True): the VaN scores are pooled with kvcache_utils' layer-adaptive pooling before
the TaR override, as in FP16 InfiniPot-V. The scores are value norms of the dequantized stored tokens and of the FP16
candidates, placed at their positions in the video (kvcache_utils.pool_scores_at_positions, the recent FP16 frames
included as context); pooling changes which tokens are kept, never the stored codes. Kept FP16 candidates are
quantized once by the quantizer above, as without pooling.

Ablations of the InfiniPot-V ranking (tar / van, default both on; ABLATION_NOTES.md): with tar=False the whole past
budget goes to VaN (pooled with adaptive_pooling), with van=False all of it to TaR (no VaN, so adaptive pooling has
nothing to pool). The byte budget, the recent FP16 frames and the KIVI fit are unchanged. Uniform selection without
scores is method "uniform".

FakeQuantEviction applies either quantizer to the FP16 eviction path without changing what it keeps (equal-token
control: the same tokens as FP16 InfiniPot-V, but the older ones go through quantize -> dequantize once).

KeptKVCache (--kept_kv_bits with --kv_bits 16, docs/kept_kv_real.md) stores the tokens FP16 eviction keeps as real
INT codes with any quantizer: kvcache_utils.process_kv_cache selects on its dequantized FP16 view, the kept tokens are
quantized once (KIVI: key groups of consecutive kept tokens per head, kivi_quantize_keys_ragged) and attention is
QuantKVLayer.attend. KeptKVQuantizer simulates the same for minmax on a DynamicCache.
"""

import math
import types
import weakref
from typing import Optional

import torch

from kvcache_utils import layer_pooling, pool_scores_at_positions

try:
    from flash_attn import flash_attn_func
except Exception:  # CPU-only environments (unit tests)
    flash_attn_func = None


GROUP_SIZE = 64
FP16_BYTES = 2  # bytes per value of the "FP16" (model dtype: fp16 or bf16) part
POS_DTYPE = torch.int32
STAT_DTYPE = torch.float16  # scales, zero points, key channel statistics
# Selection methods that start from the InfiniPot-V core (what FP16 eviction keeps in the same bytes)
CORE_METHODS = ("infinipot-v-randextra", "infinipot-v-coverage", "infinipot-v-coverage-rand")
QUANTIZERS = ("minmax", "oscar", "kivi")


# ---------------------------------------------------------------------------
# Quantization and bit packing
# ---------------------------------------------------------------------------

def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes in [0, 2**bits) along the last dim; value i of a byte sits at bits [i*bits, (i+1)*bits)"""
    per_byte = 8 // bits
    codes = codes.to(torch.uint8).reshape(*codes.shape[:-1], -1, per_byte)
    packed = codes[..., 0].clone()
    for i in range(1, per_byte):
        packed |= codes[..., i] << (bits * i)
    return packed


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Inverse of pack_codes: [..., D * bits / 8] uint8 -> [..., D] uint8"""
    per_byte = 8 // bits
    shifts = torch.arange(0, 8, bits, device=packed.device, dtype=torch.uint8)
    codes = (packed.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], packed.shape[-1] * per_byte)


def quantize_groups(x: torch.Tensor, bits: int, group_size: int = GROUP_SIZE, stat_dtype=STAT_DTYPE):
    """
    Asymmetric min-max quantization in groups of `group_size` consecutive values along the last dim

    Returns:
        packed [..., D * bits / 8] uint8, scale [..., D / group_size], zero [..., D / group_size] (stat_dtype)
    """
    head_dim = x.shape[-1]
    assert head_dim % group_size == 0, f"head_dim {head_dim} must be a multiple of the group size {group_size}"
    qmax = (1 << bits) - 1
    groups = x.float().reshape(*x.shape[:-1], head_dim // group_size, group_size)
    stat_max = torch.finfo(stat_dtype).max
    lo = groups.amin(dim=-1, keepdim=True).clamp(-stat_max, stat_max)
    hi = groups.amax(dim=-1, keepdim=True).clamp(-stat_max, stat_max)
    # Round the stored statistics first so that quantization and dequantization use the same numbers.
    zero = lo.to(stat_dtype)
    scale = ((hi - zero.float()) / qmax).clamp(max=stat_max).to(stat_dtype)
    safe_scale = scale.float().clamp_min(1e-12)
    codes = ((groups - zero.float()) / safe_scale).round_().clamp_(0, qmax)
    codes = codes.to(torch.uint8).reshape(*x.shape)
    return pack_codes(codes, bits), scale.squeeze(-1), zero.squeeze(-1)


def dequantize_groups(packed, scale, zero, bits: int, dtype, group_size: int = GROUP_SIZE):
    """Inverse of quantize_groups -> [..., D] in `dtype`"""
    codes = unpack_codes(packed, bits).float()
    groups = codes.reshape(*codes.shape[:-1], -1, group_size)
    x = groups * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    return x.reshape(*codes.shape).to(dtype)


def quant_token_bytes(head_dim: int, bits: int, group_size: int = GROUP_SIZE, stat_dtype=STAT_DTYPE,
                      with_position: bool = True) -> int:
    """Bytes one quantized token takes in one KV head: K and V codes, scales and zero points, and its position"""
    num_groups = head_dim // group_size
    codes = head_dim * bits // 8
    stats = num_groups * 2 * torch.finfo(stat_dtype).bits // 8
    return 2 * (codes + stats) + (torch.iinfo(POS_DTYPE).bits // 8 if with_position else 0)


def key_channel_stats(k: torch.Tensor):
    """Per-channel mean / std over the tokens of k [1, H, N, D] -> two [1, H, 1, D] tensors in STAT_DTYPE"""
    kf = k.float()
    mean = kf.mean(dim=2, keepdim=True)
    std = kf.std(dim=2, keepdim=True)
    # A channel that barely varied so far must not blow up later tokens
    std = torch.maximum(std, 0.1 * std.median(dim=-1, keepdim=True).values).clamp_min(1e-4)
    return mean.to(STAT_DTYPE), std.to(STAT_DTYPE)


# ---------------------------------------------------------------------------
# OSCAR: offline rotation + per-row clipping (arXiv 2605.17757, third_party/OSCAR)
# ---------------------------------------------------------------------------

OSCAR_STAT_DTYPE = torch.float32  # SGLANG_MIXED_KV_SCALE_DTYPE=float32 in OSCAR's serving setup
OSCAR_CLIP_K, OSCAR_CLIP_V = 0.96, 0.92  # SGLANG_OSCAR_{K,V}_CLIP_RATIO defaults
OSCAR_K_ROTATION = "k_rotation_qqt_r_h_pbr.pt"  # compute_kv_rotation.py --method qqt_sst --composition r_h_pbr
OSCAR_V_ROTATION = "v_rotation_sst_r_h_pbr.pt"


def load_oscar_rotations(path, num_layers: int, head_dim: int) -> torch.Tensor:
    """Per-layer rotations [num_layers, D, D] fp32 from a compute_kv_rotation.py checkpoint"""
    layers = torch.load(path, map_location="cpu")["layers"]
    out = torch.empty(num_layers, head_dim, head_dim)
    for i in range(num_layers):
        entry = layers.get(i, layers.get(str(i)))
        if entry is None:
            raise ValueError(f"OSCAR rotation checkpoint {path} has no layer {i}")
        rot = entry["rotation"].float()
        if rot.shape != (head_dim, head_dim):
            raise ValueError(f"OSCAR rotation layer {i} in {path} has shape {tuple(rot.shape)}, expected {head_dim}")
        out[i] = rot
    err = (out @ out.transpose(1, 2) - torch.eye(head_dim)).abs().max().item()
    if err > 1e-3:
        raise ValueError(f"OSCAR rotations in {path} are not orthogonal (max |R R^T - I| = {err:.1e})")
    return out


def oscar_clip_index(clip_ratio: float, head_dim: int) -> int:
    """Sorted-|x| index of the per-row clip threshold, -1 = no clipping (OSCAR's _clip_index)"""
    if clip_ratio <= 0.0:
        return -1
    return min(head_dim - 1, max(0, int(clip_ratio * head_dim)))


def oscar_quantize(x: torch.Tensor, rotation: torch.Tensor, clip_ratio: float, bits: int):
    """
    x [..., D] -> rotate by `rotation` [D, D], clamp each row to +-(its clip_ratio quantile of |x|), quantize min-max
    over the row (one group of D values). Returns packed codes, scale and zero point like quantize_groups.
    """
    head_dim = x.shape[-1]
    rows = x.float() @ rotation.float()
    idx = oscar_clip_index(clip_ratio, head_dim)
    if idx >= 0:
        thr = rows.abs().sort(dim=-1).values[..., idx:idx + 1]
        rows = torch.minimum(torch.maximum(rows, -thr), thr)
    return quantize_groups(rows, bits, head_dim, OSCAR_STAT_DTYPE)


def oscar_dequantize(packed, scale, zero, rotation: torch.Tensor, bits: int, dtype):
    """Inverse of oscar_quantize (up to the clipping and rounding) -> [..., D] in `dtype`"""
    rows = dequantize_groups(packed, scale, zero, bits, torch.float32, packed.shape[-1] * 8 // bits)
    return (rows @ rotation.float().T).to(dtype)


# ---------------------------------------------------------------------------
# KIVI: keys per channel over groups of tokens, values per token (arXiv 2402.02750)
# ---------------------------------------------------------------------------

KIVI_GROUP = 32  # tokens per key group = values per value group
KIVI_RESIDUAL = 128  # most recent tokens KIVI keeps in FP16
KIVI_GROUP_ID_DTYPE = torch.int32
KIVI_FIT_ATTEMPTS = 4  # selections per compression to fit the kept tokens and their key groups in the budget


def kivi_quantize_keys(k: torch.Tensor, bits: int, group_size: int = KIVI_GROUP):
    """
    Asymmetric min-max quantization of each channel over groups of `group_size` consecutive tokens

    k [..., n, D] with n a multiple of group_size -> packed [..., n, D * bits / 8] uint8 (packed along D like
    quantize_groups), scale [..., n / group_size, D], zero [..., n / group_size, D] (STAT_DTYPE)
    """
    n, head_dim = k.shape[-2:]
    assert n % group_size == 0, f"{n} tokens are not whole key groups of {group_size}"
    qmax = (1 << bits) - 1
    groups = k.float().reshape(*k.shape[:-2], n // group_size, group_size, head_dim)
    stat_max = torch.finfo(STAT_DTYPE).max
    lo = groups.amin(dim=-2, keepdim=True).clamp(-stat_max, stat_max)
    hi = groups.amax(dim=-2, keepdim=True).clamp(-stat_max, stat_max)
    zero = lo.to(STAT_DTYPE)
    scale = ((hi - zero.float()) / qmax).clamp(max=stat_max).to(STAT_DTYPE)
    codes = ((groups - zero.float()) / scale.float().clamp_min(1e-12)).round_().clamp_(0, qmax)
    return pack_codes(codes.to(torch.uint8).reshape(*k.shape), bits), scale.squeeze(-2), zero.squeeze(-2)


def kivi_dequantize_keys(packed, scale, zero, bits: int, dtype):
    """packed [..., n, D * bits / 8] with the scale / zero of each token's group [..., n, D] -> [..., n, D]"""
    return (unpack_codes(packed, bits).float() * scale.float() + zero.float()).to(dtype)


def kivi_token_bytes(head_dim: int, bits: int, group_size: int = KIVI_GROUP) -> int:
    """
    Bytes of one stored KIVI token in one KV head without its key group's statistics: K and V codes, the fp16
    scale / zero point of each value group, the int32 position
    """
    stat = torch.finfo(STAT_DTYPE).bits // 8
    return 2 * head_dim * bits // 8 + 2 * (head_dim // group_size) * stat + torch.iinfo(POS_DTYPE).bits // 8


def kivi_group_bytes(num_heads: int, head_dim: int) -> int:
    """Bytes of one live key group in one layer: fp16 scale / zero per channel and head, its int32 group id"""
    return 2 * num_heads * head_dim * torch.finfo(STAT_DTYPE).bits // 8 + torch.iinfo(KIVI_GROUP_ID_DTYPE).bits // 8


# ---------------------------------------------------------------------------
# Attention with log-sum-exp (so partial results over disjoint key sets can be merged)
# ---------------------------------------------------------------------------

def _attention_math(q, k, v, causal: bool, scale: float):
    """Reference attention. q [B, Sq, Hq, D], k/v [B, Sk, Hk, D] -> out [B, Sq, Hq, D] fp32, lse [B, Hq, Sq] fp32"""
    groups = q.shape[2] // k.shape[2]
    qh = q.transpose(1, 2).float()
    kh = k.transpose(1, 2).float().repeat_interleave(groups, dim=1)
    vh = v.transpose(1, 2).float().repeat_interleave(groups, dim=1)
    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
    if causal:
        # Bottom-right aligned like FlashAttention: query i sees keys j <= i + (Sk - Sq)
        sq, sk = q.shape[1], k.shape[1]
        allowed = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(diagonal=sk - sq)
        scores = scores.masked_fill(~allowed, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.matmul(torch.softmax(scores, dim=-1), vh)
    return out.transpose(1, 2), lse


def attention_with_lse(q, k, v, causal: bool, scale: float, use_flash: Optional[bool] = None):
    """Attention returning (out [B, Sq, Hq, D], lse [B, Hq, Sq] fp32); FlashAttention on CUDA, math otherwise"""
    if use_flash is None:
        use_flash = flash_attn_func is not None and q.is_cuda
    if use_flash:
        res = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=causal, return_attn_probs=True)
        return res[0], res[1]
    return _attention_math(q, k, v, causal, scale)


def _merge(out_a, lse_a, out_b, lse_b):
    """Combine attention results over two disjoint key sets"""
    lse = torch.logaddexp(lse_a, lse_b)
    w_a = torch.exp(lse_a - lse).transpose(1, 2).unsqueeze(-1)
    w_b = torch.exp(lse_b - lse).transpose(1, 2).unsqueeze(-1)
    return out_a.float() * w_a + out_b.float() * w_b, lse


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

class QuantKVLayer:
    """One decoder layer of QuantizedKVCache. Batch size 1."""

    def __init__(self, cache: "QuantizedKVCache", layer_idx: int = 0):
        # Weak reference: a cache <-> layer cycle would keep every finished question's KV on the GPU until the
        # garbage collector happens to run
        self.cache = weakref.proxy(cache)
        self.layer_idx = layer_idx
        self._rot = None  # (R_k, R_v) of this layer on the cache's device ("oscar" only)
        self.fp_k = None  # [1, H, L_fp, D]: system tokens, then the most recent tokens (contiguous in time)
        self.fp_v = None
        self.seen = 0  # number of tokens ever appended = global position of the next token
        # Quantized past tokens, N per head, sorted by position within each head
        self.k_codes = self.k_scale = self.k_zero = None
        self.v_codes = self.v_scale = self.v_zero = None
        self.pos = None  # [1, H, N] int32 global token positions
        # "kivi": k_scale / k_zero are [1, H, G, D], one row per live key group; k_groups [G] int32 are their ids
        # (ascending; group g holds positions sys_len + 32 g .. sys_len + 32 g + 31). fp_carry: old tokens kept FP16
        # because they do not fill a key group yet (right before the recent frames)
        self.k_groups = None
        self.fp_carry = 0
        # Per-channel key statistics fixed at the first compression; keys are quantized as (k - mean) / std
        self.k_mean = self.k_std = None
        # [1, H, N] bool, with cache.track_core: stored tokens in the InfiniPot-V core (what FP16 eviction keeps in
        # the same bytes) at the last compression
        self.core_mask = None
        self.last_core = None  # set by _select for the methods built on that core

    # -- sizes --------------------------------------------------------------
    def num_fp(self) -> int:
        return 0 if self.fp_k is None else self.fp_k.shape[2]

    def num_quant(self) -> int:
        return 0 if self.pos is None else self.pos.shape[2]

    def _tensors(self):
        return [self.fp_k, self.fp_v, self.k_codes, self.k_scale, self.k_zero,
                self.v_codes, self.v_scale, self.v_zero, self.pos, self.k_mean, self.k_std, self.k_groups]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._tensors() if t is not None)

    # -- cache interface ----------------------------------------------------
    def append(self, key_states, value_states):
        assert key_states.shape[0] == 1, "QuantizedKVCache supports batch size 1"
        if self.fp_k is None:
            self.fp_k, self.fp_v = key_states, value_states
        else:
            self.fp_k = torch.cat([self.fp_k, key_states], dim=2)
            self.fp_v = torch.cat([self.fp_v, value_states], dim=2)
        self.seen += key_states.shape[2]

    def fp_positions(self) -> torch.Tensor:
        """Global positions of the FP16 tokens"""
        sys_len = min(self.cache.sys_len, self.num_fp())
        n_recent = self.num_fp() - sys_len
        device = self.fp_k.device
        return torch.cat([torch.arange(sys_len, device=device),
                          torch.arange(self.seen - n_recent, self.seen, device=device)])

    # -- quantized storage --------------------------------------------------
    def _rotations(self, device):
        if self._rot is None or self._rot[0].device != device:
            cache = self.cache
            self._rot = (cache.oscar_rot_k[self.layer_idx].to(device), cache.oscar_rot_v[self.layer_idx].to(device))
        return self._rot

    def _dequant(self, k_codes, k_scale, k_zero, v_codes, v_scale, v_zero, dtype):
        cache = self.cache
        bits, gs = cache.bits, cache.group_size
        if cache.quantizer == "oscar":
            rot_k, rot_v = self._rotations(k_codes.device)
            k = oscar_dequantize(k_codes, k_scale, k_zero, rot_k, bits, torch.float32)
            if self.k_mean is not None:
                k = k + self.k_mean.float()
            return k.to(dtype), oscar_dequantize(v_codes, v_scale, v_zero, rot_v, bits, dtype)
        k = dequantize_groups(k_codes, k_scale, k_zero, bits, torch.float32, gs)
        if self.k_mean is not None:
            k = k * self.k_std.float() + self.k_mean.float()
        return k.to(dtype), dequantize_groups(v_codes, v_scale, v_zero, bits, dtype, gs)

    def dequant_range(self, start: int, end: int, dtype):
        """Dequantize stored tokens [start, end) of every head -> k, v [1, H, end - start, D]"""
        if self.cache.quantizer == "kivi":
            return self._dequant_kivi(start, end, dtype)
        stored = (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero)
        return self._dequant(*(t[:, :, start:end] for t in stored), dtype)

    def _kivi_rows(self, pos):
        """Row of each token's key group in k_scale / k_zero; pos [1, H, n] global positions"""
        group = (pos.long() - self.cache.sys_len) // self.cache.group_size
        return torch.searchsorted(self.k_groups.long(), group)

    def _dequant_kivi(self, start: int, end: int, dtype):
        cache = self.cache
        rows = self._kivi_rows(self.pos[:, :, start:end]).unsqueeze(-1).expand(-1, -1, -1, self.k_scale.shape[-1])
        k = kivi_dequantize_keys(self.k_codes[:, :, start:end], self.k_scale.gather(2, rows),
                                 self.k_zero.gather(2, rows), cache.bits, dtype)
        v = dequantize_groups(self.v_codes[:, :, start:end], self.v_scale[:, :, start:end],
                              self.v_zero[:, :, start:end], cache.bits, dtype, cache.group_size)
        return k, v

    def _quantize(self, k, v):
        cache = self.cache
        bits, gs = cache.bits, cache.group_size
        if cache.quantizer == "kivi":
            return kivi_quantize_keys(k, bits, gs) + quantize_groups(v, bits, gs)
        if cache.quantizer == "oscar":
            rot_k, rot_v = self._rotations(k.device)
            kf = k.float() if self.k_mean is None else k.float() - self.k_mean.float()
            return oscar_quantize(kf, rot_k, cache.oscar_clip_k, bits) + oscar_quantize(v, rot_v, cache.oscar_clip_v, bits)
        kf = k.float()
        if self.k_mean is not None:
            kf = (kf - self.k_mean.float()) / self.k_std.float()
        return quantize_groups(kf, bits, gs) + quantize_groups(v, bits, gs)

    def _fix_key_stats(self, k):
        """
        Per-channel key mean (and std, "minmax" with key_channel_norm), fixed from the first tokens this layer
        quantizes
        """
        if not self.cache.key_channel_norm:  # "oscar" key centering
            self.k_mean = k.float().mean(dim=2, keepdim=True).to(STAT_DTYPE)
            return
        self.k_mean, self.k_std = key_channel_stats(k)

    def roundtrip(self, k, v):
        """quantize -> dequantize without storing (FakeQuantEviction); k, v [1, H, n, D] -> same shape and dtype"""
        if self.cache.quantizer == "kivi":
            # Key groups span tokens: a round trip of an arbitrary kept subset is not what KIVI stores
            raise NotImplementedError("roundtrip (fake quantization) supports minmax and oscar only")
        if self.cache.needs_key_stats and self.k_mean is None:
            self._fix_key_stats(k)
        return self._dequant(*self._quantize(k, v), k.dtype)

    # -- attention ----------------------------------------------------------
    def attend(self, query, scaling: float):
        """query [1, Hq, Sq, D] (the tokens just appended to the FP16 part) -> [1, Sq, Hq, D]"""
        cache = self.cache
        q = query.transpose(1, 2)
        k_fp, v_fp = self.fp_k.transpose(1, 2), self.fp_v.transpose(1, 2)
        sq, l_fp, n_q = q.shape[1], k_fp.shape[1], self.num_quant()
        if n_q == 0:
            out, _ = attention_with_lse(q, k_fp, v_fp, True, scaling, cache.use_flash)
            return out.to(query.dtype)

        outs = []
        for a in range(0, sq, cache.q_chunk):
            b = min(sq, a + cache.q_chunk)
            # Truncating the keys keeps FlashAttention's bottom-right causal alignment exact for this query chunk
            kv_end = l_fp - (sq - b)
            out, lse = attention_with_lse(q[:, a:b], k_fp[:, :kv_end], v_fp[:, :kv_end], True, scaling,
                                          cache.use_flash)
            for t0 in range(0, n_q, cache.k_tile):
                t1 = min(n_q, t0 + cache.k_tile)
                k_t, v_t = self.dequant_range(t0, t1, query.dtype)
                out_t, lse_t = attention_with_lse(q[:, a:b], k_t.transpose(1, 2), v_t.transpose(1, 2), False,
                                                  scaling, cache.use_flash)
                out, lse = _merge(out, lse, out_t, lse_t)
                del k_t, v_t, out_t, lse_t
            outs.append(out.to(query.dtype))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

    # -- compression --------------------------------------------------------
    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str,
                 tar_share: float) -> bool:
        """
        Keep the system tokens and the last `recent_frames` frames in FP16; rank all older tokens (already quantized
        ones and FP16 frames that are no longer recent) and keep the best per head within `target_bytes`.
        Returns False if there was nothing to compress.
        """
        cache = self.cache
        if cache.quantizer == "kivi":
            return self._compress_kivi(target_bytes, token_per_frame, recent_frames, method, tar_share)
        sys_len, T = cache.sys_len, token_per_frame
        n_vis = self.num_fp() - sys_len
        assert n_vis % T == 0, f"FP16 vision tokens ({n_vis}) must be whole frames of {T} tokens"
        n_frames = n_vis // T
        if n_frames <= recent_frames:
            return False

        _, H, _, D = self.fp_k.shape
        device = self.fp_k.device
        n_old = (n_frames - recent_frames) * T
        old_k = self.fp_k[:, :, sys_len:sys_len + n_old]
        old_v = self.fp_v[:, :, sys_len:sys_len + n_old]
        recent_k = self.fp_k[:, :, sys_len + n_old:]
        old_pos = torch.arange(self.seen - n_vis, self.seen - n_vis + n_old, device=device, dtype=POS_DTYPE)
        old_pos = old_pos.view(1, 1, -1).expand(1, H, -1)

        if cache.needs_key_stats and self.k_mean is None:
            self._fix_key_stats(old_k)

        # Tokens per head that fit next to the FP16 part and the key statistics
        stat_bytes = sum(t.numel() * t.element_size() for t in (self.k_mean, self.k_std) if t is not None)
        fp_bytes = 2 * H * D * self.fp_k.element_size() * (sys_len + recent_frames * T)
        budget = target_bytes - fp_bytes - stat_bytes
        keep = max(0, budget // (H * cache.quant_token_bytes))
        # Past tokens FP16 eviction would keep in the same bytes (the "core" of infinipot-v-randextra)
        self.core_keep = max(0, budget // (2 * H * D * self.fp_k.element_size()))

        n_prev = self.num_quant()
        n_cand = n_prev + n_old
        all_pos = old_pos if n_prev == 0 else torch.cat([self.pos, old_pos], dim=2)
        core = None
        if n_cand <= keep:
            sel = torch.arange(n_cand, device=device).view(1, 1, -1).expand(1, H, -1)
        else:
            sel = self._select(keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T)
            core = self.last_core
            # Restore temporal order within each head
            order = all_pos.gather(2, sel).argsort(dim=2)
            sel = sel.gather(2, order)
        if cache.track_core:
            self._mark_core(sel, core, n_cand, lambda: self._select(
                min(self.core_keep, keep), "infinipot-v", tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T))

        # Quantize the FP16 candidates once; stored tokens are only gathered, never re-quantized
        new = self._quantize(old_k, old_v)
        prev = (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero)
        merged = []
        for i, t_new in enumerate(new):
            t_all = t_new if n_prev == 0 else torch.cat([prev[i], t_new], dim=2)
            idx = sel.unsqueeze(-1).expand(-1, -1, -1, t_all.shape[-1])
            merged.append(t_all.gather(2, idx))
        (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero) = merged
        self.pos = all_pos.gather(2, sel).contiguous()

        self.fp_k = torch.cat([self.fp_k[:, :, :sys_len], recent_k], dim=2)
        self.fp_v = torch.cat([self.fp_v[:, :, :sys_len], self.fp_v[:, :, sys_len + n_old:]], dim=2)
        del old_k, old_v, recent_k, new, prev
        return True

    def _mark_core(self, sel, core, n_cand: int, select_core):
        """core_mask of the kept candidates `sel` [1, H, N]; select_core() picks the core if `core` is None"""
        if n_cand <= self.core_keep:
            self.core_mask = torch.ones(sel.shape, dtype=torch.bool, device=sel.device)
            return
        if core is None:
            core = select_core()
        mark = torch.zeros(1, sel.shape[1], n_cand, dtype=torch.bool, device=sel.device).scatter_(2, core, True)
        self.core_mask = mark.gather(2, sel)

    def kivi_plan(self, target_bytes: int, token_per_frame: int, recent_frames: int):
        """
        FP16 / INT split of the next KIVI compression to `target_bytes`, or None if there is nothing to compress:
        (R recent FP16 frames, n_old older vision tokens, n_new of them quantized (whole key groups), carry = the
        others, kept FP16, fp_bytes of the FP16 part). The FP16 part (system, carry, recent frames) cannot be
        evicted: if it alone exceeds target_bytes, raises ValueError (nothing is changed).
        """
        cache = self.cache
        sys_len, T, gs = cache.sys_len, token_per_frame, cache.group_size
        R = cache.fp16_recent_frames(T, recent_frames)
        n_vis = self.num_fp() - sys_len
        assert (n_vis - self.fp_carry) % T == 0, \
            f"FP16 vision tokens ({n_vis}, {self.fp_carry} carried) must be whole frames of {T} tokens"
        n_frames = (n_vis - self.fp_carry) // T
        if n_frames <= R:
            return None
        n_old = self.fp_carry + (n_frames - R) * T
        n_new = n_old // gs * gs  # whole key groups; the rest stays FP16
        carry = n_old - n_new
        _, H, _, D = self.fp_k.shape
        fp_bytes = 2 * H * D * self.fp_k.element_size() * (sys_len + carry + R * T)
        if fp_bytes > target_bytes:
            raise ValueError(
                f"KIVI compression of layer {self.layer_idx} cannot meet its target of {target_bytes} B: the FP16 "
                f"part it must keep takes {fp_bytes} B ({sys_len} system tokens, {carry} old tokens short of a key "
                f"group of {gs}, {R} recent frames of {T} tokens = max(recent_frames {recent_frames}, "
                f"ceil(kivi_residual {cache.kivi_residual} / {T}))). Raise the budget (compress_frame_num) or lower "
                f"kivi_residual / recent_fp16_frames")
        return R, n_old, n_new, carry, fp_bytes

    def kept_all_bytes(self, token_per_frame: int, recent_frames: int) -> int:
        """
        Bytes of this layer after a compression with `recent_frames` recent FP16 frames ("kivi": at least its
        residual) that keeps every candidate. compress() keeps every candidate iff this is <= its per-layer target.
        nbytes() if there is nothing to compress.
        """
        cache = self.cache
        sys_len, T = cache.sys_len, token_per_frame
        R = cache.fp16_recent_frames(T, recent_frames)
        n_frames = (self.num_fp() - sys_len - self.fp_carry) // T
        if n_frames <= R:
            return self.nbytes()
        _, H, _, D = self.fp_k.shape
        fp_token = 2 * H * D * self.fp_k.element_size()
        n_old = self.fp_carry + (n_frames - R) * T
        if cache.quantizer == "kivi":
            n_new = n_old // cache.group_size * cache.group_size
            n_groups = (0 if self.k_groups is None else self.k_groups.numel()) + n_new // cache.group_size
            return (fp_token * (sys_len + n_old - n_new + R * T) + (self.num_quant() + n_new) * H *
                    cache.quant_token_bytes + n_groups * cache.kivi_group_bytes)
        stat_bytes = sum(t.numel() * t.element_size() for t in (self.k_mean, self.k_std) if t is not None)
        if cache.needs_key_stats and self.k_mean is None:  # fixed by this compression (_fix_key_stats)
            stat_bytes = (2 if cache.key_channel_norm else 1) * H * D * torch.finfo(STAT_DTYPE).bits // 8
        return fp_token * (sys_len + R * T) + stat_bytes + (self.num_quant() + n_old) * H * cache.quant_token_bytes

    def _compress_kivi(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str,
                       tar_share: float) -> bool:
        """
        compress() with the KIVI format. FP16: the system tokens, the last max(recent_frames, ceil(kivi_residual /
        T)) frames (KIVI's residual) and the old tokens that do not fill a whole key group (fp_carry, < 32). The
        other old tokens are quantized in key groups of 32 consecutive positions, then ranked with the stored ones;
        the kept tokens are the best ones whose codes and live key groups fit in `target_bytes`. Raises ValueError
        if the FP16 part alone exceeds `target_bytes` (kivi_plan).
        """
        plan = self.kivi_plan(target_bytes, token_per_frame, recent_frames)
        if plan is None:
            return False
        R, n_old, n_new, carry, fp_bytes = plan
        cache = self.cache
        sys_len, T, gs = cache.sys_len, token_per_frame, cache.group_size
        n_vis = self.num_fp() - sys_len
        _, H, _, D = self.fp_k.shape
        device = self.fp_k.device
        first = self.seen - n_vis  # position of the first old token
        assert (first - sys_len) % gs == 0, "key groups must tile the vision tokens from the first one"
        old_k = self.fp_k[:, :, sys_len:sys_len + n_new]
        old_v = self.fp_v[:, :, sys_len:sys_len + n_new]
        recent_k = self.fp_k[:, :, sys_len + n_old:]
        old_pos = torch.arange(first, first + n_new, device=device, dtype=POS_DTYPE).view(1, 1, -1).expand(1, H, -1)

        budget = target_bytes - fp_bytes  # >= 0 (kivi_plan)
        self.core_keep = max(0, budget // (2 * H * D * self.fp_k.element_size()))

        n_prev = self.num_quant()
        n_cand = n_prev + n_new
        all_pos = old_pos if n_prev == 0 else torch.cat([self.pos, old_pos], dim=2)
        new_groups = torch.arange((first - sys_len) // gs, (first - sys_len + n_new) // gs, device=device,
                                  dtype=KIVI_GROUP_ID_DTYPE)
        all_groups = new_groups if n_prev == 0 else torch.cat([self.k_groups, new_groups])
        rows = torch.searchsorted(all_groups.long(), (all_pos.long() - sys_len) // gs)  # [1, H, n_cand]
        token_bytes, group_bytes = H * cache.quant_token_bytes, cache.kivi_group_bytes
        def select(keep, m=method):
            self.last_core = None
            if keep == 0:
                return all_pos.new_zeros(1, H, 0, dtype=torch.long)
            # Pooling context: the FP16 tokens after the candidates (carry and recent frames)
            return self._select(keep, m, tar_share, old_k, old_v, all_pos, recent_k, R, T, n_context=carry + R * T)

        core = None
        if n_cand * token_bytes + all_groups.numel() * group_bytes <= budget:
            sel = torch.arange(n_cand, device=device).view(1, 1, -1).expand(1, H, -1)
        else:
            # Fit the token count to the bytes of the tokens and of the key groups they keep live: select, cut the
            # ranking where it stops fitting, select again with that count (a smaller budget can change the ranking)
            keep = min(n_cand, max(0, budget // token_bytes))
            for attempt in range(KIVI_FIT_ATTEMPTS):
                sel = select(keep)
                fit = self._kivi_fit(rows.gather(2, sel), all_groups.numel(), token_bytes, group_bytes, budget)
                if fit == keep:
                    break
                keep = fit
                if attempt == KIVI_FIT_ATTEMPTS - 1:  # keep the best `fit` of the last ranking
                    sel = sel[:, :, :fit]
            core = self.last_core
            sel = sel.gather(2, all_pos.gather(2, sel).argsort(dim=2))
        if cache.track_core:
            self._mark_core(sel, core, n_cand, lambda: select(min(self.core_keep, sel.shape[2]), "infinipot-v"))

        if n_new > 0:
            new = self._quantize(old_k, old_v)  # k_codes, k_scale, k_zero (per group), v_codes, v_scale, v_zero
        else:
            codes = old_k.new_zeros(1, H, 0, D * cache.bits // 8, dtype=torch.uint8)
            k_stat, v_stat = old_k.new_zeros(1, H, 0, D, dtype=STAT_DTYPE), old_k.new_zeros(1, H, 0, D // gs,
                                                                                             dtype=STAT_DTYPE)
            new = (codes, k_stat, k_stat, codes, v_stat, v_stat)
        prev = (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero)
        merged = [t_new if n_prev == 0 else torch.cat([t_prev, t_new], dim=2) for t_prev, t_new in zip(prev, new)]
        for i in (0, 3, 4, 5):  # per token
            merged[i] = merged[i].gather(2, sel.unsqueeze(-1).expand(-1, -1, -1, merged[i].shape[-1]))
        # Key groups that any head still holds a token of
        live = torch.zeros(all_groups.numel(), dtype=torch.bool, device=device)
        live[rows.gather(2, sel).flatten()] = True
        live = live.nonzero().squeeze(1)
        merged[1], merged[2] = merged[1][:, :, live].contiguous(), merged[2][:, :, live].contiguous()
        (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero) = merged
        self.k_groups = all_groups[live].contiguous()
        self.pos = all_pos.gather(2, sel).contiguous()

        self.fp_k = torch.cat([self.fp_k[:, :, :sys_len], self.fp_k[:, :, sys_len + n_new:]], dim=2)
        self.fp_v = torch.cat([self.fp_v[:, :, :sys_len], self.fp_v[:, :, sys_len + n_new:]], dim=2)
        self.fp_carry = carry
        del old_k, old_v, recent_k, new, prev, merged
        return True

    @staticmethod
    def _kivi_fit(rows, n_groups: int, token_bytes: int, group_bytes: int, budget: int) -> int:
        """
        Largest m such that the first m tokens of every head's ranking fit in `budget`: m * token_bytes for the
        tokens plus group_bytes per key group any head holds one of. rows [1, H, keep]: key group row of each ranked
        token (rank order).
        """
        _, H, keep = rows.shape
        if keep == 0:
            return 0
        rank = torch.arange(keep, device=rows.device).expand(H, -1)
        first = torch.full((H, n_groups), keep, dtype=torch.long, device=rows.device).scatter_reduce_(
            1, rows[0], rank, "amin")
        live_from = first.min(dim=0).values.sort().values  # the prefix length after which each group is live
        m = torch.arange(keep + 1, device=rows.device)
        n_live = torch.searchsorted(live_from, m)  # groups with live_from < m
        fits = m * token_bytes + n_live * group_bytes <= budget
        return max(0, int(fits.sum()) - 1)

    def _candidate_chunks(self, old_k, old_v):
        """Yield (k, v) float32 [1, H, n, D] over stored tokens (dequantized in chunks) then the FP16 candidates"""
        chunk = self.cache.k_tile
        for t0 in range(0, self.num_quant(), chunk):
            k, v = self.dequant_range(t0, min(self.num_quant(), t0 + chunk), torch.float32)
            yield k, v
        for t0 in range(0, old_k.shape[2], chunk):
            yield old_k[:, :, t0:t0 + chunk].float(), old_v[:, :, t0:t0 + chunk].float()

    def _select(self, keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T, n_context=None):
        """
        Indices [1, H, keep] into [stored tokens, FP16 candidates] (unsorted). The methods built on the InfiniPot-V
        core (the tokens FP16 eviction would keep in the same bytes) leave it in self.last_core. n_context: FP16
        tokens after the candidates used as pooling context (default: the recent frames)
        """
        self.last_core = None
        if method in CORE_METHODS:
            n_core = min(self.core_keep, keep)
            score = self._infinipot_score(n_core, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T,
                                          n_context)
            core = score.topk(n_core, dim=2).indices
            self.last_core = core
            if method == "infinipot-v-randextra":
                # Control: the core plus random others for the rest of the byte budget. Separates "more tokens"
                # from "the extra tokens chosen by score".
                rand = torch.rand(all_pos.shape, generator=self.cache.rng).to(all_pos.device)
                rand.scatter_(2, core, float("inf"))
                return rand.topk(keep, dim=2).indices
            # The core plus extras that fill the least covered spatiotemporal cells first; within a cell by the
            # InfiniPot-V score (coverage) or at random (coverage-rand, the randextra control with coverage)
            if method == "infinipot-v-coverage-rand":
                score = torch.rand(all_pos.shape, generator=self.cache.rng).to(all_pos.device)
            return self._coverage_fill(core, score, keep, all_pos, T)
        if method == "swa":
            return all_pos.float().topk(keep, dim=2).indices
        if method == "uniform":
            n_cand = all_pos.shape[2]
            order = all_pos.argsort(dim=2)
            step = n_cand / keep
            picks = torch.tensor([int(i * step) for i in range(keep)], device=all_pos.device)
            return order[:, :, picks]
        if method != "infinipot-v":
            raise ValueError(f"Unknown compression method: {method}")
        return self._infinipot_score(keep, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T,
                                     n_context).topk(keep, dim=2).indices

    def _infinipot_score(self, keep, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T, n_context=None):
        """
        InfiniPot-V ranking of the candidates [1, H, N] for a budget of `keep` tokens: the top round(keep *
        tar_share) by TaR get +inf, everything else its VaN. Ablations: cache.tar off = VaN only (no +inf);
        cache.van off = the top `keep` by TaR get +inf, everything else 0 (tar_share ignored)
        """
        cache = self.cache
        H = all_pos.shape[1]
        # VaN: value norm. TaR: negative cosine similarity to the same patch of the recent (query) frames.
        van, tar = [], []
        q_mean = None
        if recent_frames > 0 and cache.tar:
            rk = recent_k.float()
            rk = rk / (rk.norm(dim=-1, keepdim=True) + 1e-9)
            q_mean = rk.reshape(1, H, recent_frames, T, -1).mean(dim=2)  # [1, H, T, D]
        if q_mean is None and not cache.van:
            raise ValueError("van off ranks by TaR only, which needs recent frames as TaR queries (recent_frames > 0)")
        offset = 0
        for k, v in self._candidate_chunks(old_k, old_v):
            n = k.shape[2]
            if cache.van:
                van.append(v.norm(dim=-1))
            if q_mean is not None:
                patch = ((all_pos[:, :, offset:offset + n].long() - cache.sys_len) % T)
                q_patch = q_mean.gather(2, patch.unsqueeze(-1).expand(-1, -1, -1, q_mean.shape[-1]))
                kn = k / (k.norm(dim=-1, keepdim=True) + 1e-9)
                tar.append(-(kn * q_patch).sum(dim=-1))
            offset += n
        if cache.van:
            van = torch.cat(van, dim=2)
            if cache.adaptive_pooling:
                van = self._pool_van(van, all_pos, recent_k.shape[2] if n_context is None else n_context, T)
            n_tar = min(keep, round(keep * tar_share)) if q_mean is not None else 0
        else:
            # TaR only: no VaN, so nothing for adaptive pooling to pool
            van = torch.zeros(all_pos.shape, dtype=torch.float32, device=all_pos.device)
            n_tar = keep
        if n_tar > 0:
            tar_idx = torch.cat(tar, dim=2).topk(n_tar, dim=2).indices
            van.scatter_(2, tar_idx, float("inf"))
        return van

    def _pool_van(self, van, all_pos, n_recent, T):
        """
        Layer-adaptive pooling of the candidates' VaN [1, H, N] (float32 value norms of the dequantized stored tokens
        and of the FP16 candidates) over their positions in the video, with the VaN of the `n_recent` recent FP16
        tokens as context. Like FP16 InfiniPot-V's, which pools over every vision token in the cache.
        """
        cache = self.cache
        if cache.frame_grid is None:
            raise ValueError("adaptive pooling needs cache.frame_grid = (rows, cols) of a frame's tokens")
        avg_pooling_nd, pool_size = layer_pooling(self.layer_idx, len(cache.layers))
        if avg_pooling_nd <= 0:
            return van
        recent_v = self.fp_v[:, :, self.num_fp() - n_recent:]
        recent_pos = torch.arange(self.seen - n_recent, self.seen, device=all_pos.device)
        score = torch.cat([van[0], recent_v[0].float().norm(dim=-1)], dim=1)
        pos = torch.cat([all_pos[0].long(), recent_pos.view(1, -1).expand(all_pos.shape[1], -1)], dim=1)
        pooled = pool_scores_at_positions(score, pos - cache.sys_len, T, cache.frame_grid[0], avg_pooling_nd,
                                          pool_size)
        return pooled[:, :van.shape[2]].unsqueeze(0)

    def _cells(self, all_pos, T):
        """
        Spatiotemporal cell of each candidate [1, H, N] and the number of cells: time bins of
        cache.coverage_time_bin frames x squares of cache.coverage_space_block x coverage_space_block tokens
        """
        cache = self.cache
        if cache.frame_grid is None:
            raise ValueError("coverage selection needs cache.frame_grid = (rows, cols) of a frame's tokens")
        rows, cols = cache.frame_grid
        assert rows * cols == T, f"frame grid {rows} x {cols} does not match {T} tokens per frame"
        tb, sb = cache.coverage_time_bin, cache.coverage_space_block
        rel = all_pos.long() - cache.sys_len
        frame, patch = rel // T, rel % T
        cell_rows, cell_cols = -(-rows // sb), -(-cols // sb)
        cell = ((frame // tb) * cell_rows + patch // cols // sb) * cell_cols + patch % cols // sb
        return cell, int(cell.max()) + 1

    def _coverage_fill(self, core, order, keep, all_pos, T):
        """
        `core` [1, H, C] plus keep - C extras that fill the least covered cells first (water filling). An extra's
        priority is the number of core tokens in its cell plus its rank among the cell's other candidates by
        `order` (higher first): every cell gets one more token before any cell gets two more. Ties go to the higher
        `order`.
        """
        _, H, N = all_pos.shape
        device = all_pos.device
        if core.shape[2] >= keep:
            return core
        cell, n_cells = self._cells(all_pos, T)
        is_core = torch.zeros(1, H, N, dtype=torch.bool, device=device).scatter_(2, core, True)
        core_count = torch.zeros(1, H, n_cells, dtype=torch.long, device=device).scatter_add_(
            2, cell.gather(2, core), torch.ones_like(core))
        # Core tokens go to their own group n_cells, so they never take a rank in a real cell
        group = cell.masked_fill(is_core, n_cells)
        # Group the candidates by cell, best `order` first within a cell
        by_order = order.argsort(dim=2, descending=True, stable=True)
        perm = by_order.gather(2, group.gather(2, by_order).argsort(dim=2, stable=True))
        group_sorted = group.gather(2, perm)
        size = torch.zeros(1, H, n_cells + 1, dtype=torch.long, device=device).scatter_add_(
            2, group, torch.ones_like(group))
        first = size.cumsum(dim=2) - size
        arange = torch.arange(N, device=device).view(1, 1, -1).expand(1, H, -1)
        rank = torch.empty(1, H, N, dtype=torch.long, device=device).scatter_(
            2, perm, arange - first.gather(2, group_sorted))
        order_rank = torch.empty(1, H, N, dtype=torch.long, device=device).scatter_(2, by_order, arange)
        level = core_count.gather(2, cell) + rank
        priority = level.double() + order_rank.double() / N
        priority.masked_fill_(is_core, -1.0)
        return priority.topk(keep, dim=2, largest=False).indices


class QuantizedKVCache:
    """
    Drop-in replacement for DynamicCache in the block-processing path. `update` returns the layer object itself;
    the attention wrapper installed by `install_quant_attention` recognizes it and calls `QuantKVLayer.attend`.
    """

    is_compileable = False

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, bits: int, sys_len: int,
                 group_size: int = GROUP_SIZE, key_channel_norm: bool = True, q_chunk: int = 1024,
                 k_tile: int = 4096, use_flash: Optional[bool] = None, fp_elem_bytes: int = FP16_BYTES,
                 seed: int = 0, coverage_time_bin: int = 1, coverage_space_block: int = 2, track_core: bool = False,
                 quantizer: str = "minmax", oscar_rot_k: Optional[torch.Tensor] = None,
                 oscar_rot_v: Optional[torch.Tensor] = None, oscar_clip_k: float = OSCAR_CLIP_K,
                 oscar_clip_v: float = OSCAR_CLIP_V, oscar_center_keys: bool = True, adaptive_pooling: bool = False,
                 kivi_residual: int = KIVI_RESIDUAL, tar: bool = True, van: bool = True,
                 kivi_group_size: int = KIVI_GROUP):
        """
        quantizer: "minmax" (groups of `group_size`, optional key channel normalization), "oscar" (rotations
            oscar_rot_k / oscar_rot_v [num_layers, D, D], per-row clip ratios, one group per row, keys centered
            per channel if oscar_center_keys; group_size and key_channel_norm are ignored) or "kivi" (keys per
            channel over groups of kivi_group_size tokens, values per token in groups of kivi_group_size;
            group_size and key_channel_norm are ignored)
        kivi_residual: "kivi" only: the most recent tokens kept FP16, rounded up to whole recent frames
        kivi_group_size: "kivi" only: tokens per key group = values per value group (KIVI's default 32)
        adaptive_pooling: pool the VaN scores layer-adaptively like FP16 InfiniPot-V (needs frame_grid)
        tar, van: InfiniPot-V ranking components (ablations). tar=False: no TaR, the whole past budget by VaN;
            van=False: no VaN, the whole past budget by TaR (needs recent frames as TaR queries)
        """
        assert bits in (2, 4), f"kv bits must be 2 or 4, got {bits}"
        if not (tar or van):
            raise ValueError("tar and van cannot both be off; use method 'uniform' for selection without scores")
        if quantizer == "oscar":
            if oscar_rot_k is None or oscar_rot_v is None:
                raise ValueError("quantizer 'oscar' needs oscar_rot_k and oscar_rot_v")
            for rot in (oscar_rot_k, oscar_rot_v):
                if tuple(rot.shape) != (num_layers, head_dim, head_dim):
                    raise ValueError(f"OSCAR rotations must be [{num_layers}, {head_dim}, {head_dim}], "
                                     f"got {tuple(rot.shape)}")
            group_size, key_channel_norm, stat_dtype = head_dim, False, OSCAR_STAT_DTYPE
        elif quantizer == "kivi":
            if kivi_group_size < 1:
                raise ValueError(f"kivi_group_size must be positive, got {kivi_group_size}")
            group_size, key_channel_norm, stat_dtype = kivi_group_size, False, STAT_DTYPE
        elif quantizer == "minmax":
            stat_dtype = STAT_DTYPE
        else:
            raise ValueError(f"Unknown quantizer: {quantizer}")
        assert head_dim % group_size == 0, f"head_dim {head_dim} must be a multiple of {group_size}"
        self.bits, self.group_size = bits, group_size
        self.quantizer = quantizer
        self.oscar_rot_k, self.oscar_rot_v = oscar_rot_k, oscar_rot_v
        self.oscar_clip_k, self.oscar_clip_v = oscar_clip_k, oscar_clip_v
        self.oscar_center_keys = quantizer == "oscar" and oscar_center_keys
        self.needs_key_stats = key_channel_norm or self.oscar_center_keys
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.sys_len = sys_len
        self.key_channel_norm = key_channel_norm
        self.q_chunk, self.k_tile = q_chunk, k_tile
        self.use_flash = use_flash
        self.fp_elem_bytes = fp_elem_bytes
        if quantizer == "kivi":
            # Per stored token and head, without the key groups (kivi_group_bytes per live group and layer)
            self.quant_token_bytes = kivi_token_bytes(head_dim, bits, group_size)
            self.kivi_group_bytes = kivi_group_bytes(num_kv_heads, head_dim)
        else:
            self.quant_token_bytes = quant_token_bytes(head_dim, bits, group_size, stat_dtype)
        self.kivi_residual = kivi_residual
        self.rng = torch.Generator().manual_seed(seed)  # infinipot-v-randextra / -coverage-rand only
        # Cells of the coverage methods: (rows, cols) of a frame's tokens, set by the caller per video
        self.frame_grid = None
        self.coverage_time_bin, self.coverage_space_block = coverage_time_bin, coverage_space_block
        self.track_core = track_core  # record QuantKVLayer.core_mask (for positions())
        self.adaptive_pooling = adaptive_pooling
        self.tar, self.van = tar, van
        self.layers = [QuantKVLayer(self, i) for i in range(num_layers)]

    # FP16 bytes of one token over all layers and KV heads (K and V)
    @property
    def fp16_token_bytes(self) -> int:
        return len(self.layers) * 2 * self.num_kv_heads * self.head_dim * self.fp_elem_bytes

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.append(key_states, value_states)
        return layer, layer

    def fp16_recent_frames(self, token_per_frame: int, recent_frames: int) -> int:
        """
        Recent frames a compression keeps FP16 (and scores TaR queries from): recent_frames, for "kivi" raised to
        ceil(kivi_residual / token_per_frame) if it covers fewer tokens
        """
        if self.quantizer != "kivi":
            return recent_frames
        return max(recent_frames, -(-self.kivi_residual // token_per_frame))

    def get_seq_length(self, layer_idx: int = 0) -> int:
        layer = self.layers[layer_idx]
        return layer.num_fp() + layer.num_quant()

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        # Only consulted when a mask is built; the quantized attention path ignores it
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str = "infinipot-v",
                 tar_share: float = 0.25) -> bool:
        per_layer = target_bytes // len(self.layers)
        if self.quantizer == "kivi":
            # Every layer's FP16 part must fit before any layer compresses: an infeasible target raises ValueError
            # with the cache unchanged
            for layer in self.layers:
                layer.kivi_plan(per_layer, token_per_frame, recent_frames)
        done = [layer.compress(per_layer, token_per_frame, recent_frames, method, tar_share)
                for layer in self.layers]
        return any(done)

    def fill_recent_frames(self, fill_bytes: int, token_per_frame: int, recent_frames: int) -> int:
        """
        Equal bytes: recent frames for compress() to keep FP16 so that the cache fills up to `fill_bytes` (split over
        the layers like compress) without evicting a token. If keeping every candidate with the usual recent frames
        fits, the frames right before them stay FP16 instead of being quantized, as many as fit in every layer;
        otherwise (the compression evicts and fills its target with INT tokens) `recent_frames` unchanged.
        """
        T, per_layer = token_per_frame, fill_bytes // len(self.layers)

        def fits(r):
            return all(layer.kept_all_bytes(T, r) <= per_layer for layer in self.layers)

        r = self.fp16_recent_frames(T, recent_frames)
        if not fits(r):
            return recent_frames
        layer = self.layers[0]
        n_frames = (layer.num_fp() - self.sys_len - layer.fp_carry) // T
        extra = 0
        while r + extra < n_frames and fits(r + extra + 1):
            extra += 1
        return r + extra if extra else recent_frames

    def positions(self) -> dict:
        """Global positions of the kept tokens per layer, on the CPU (for scripts/kv_coverage.py)"""
        return {
            "kv_bits": self.bits,
            "sys_len": self.sys_len,
            "seen": self.layers[0].seen,
            "fp_len": self.layers[0].num_fp(),  # system tokens + the most recent tokens, contiguous in time
            "frame_grid": self.frame_grid,
            "pos": [None if l.pos is None else l.pos[0].cpu() for l in self.layers],  # [H, N] int32
            "core_mask": [None if l.core_mask is None else l.core_mask[0].cpu() for l in self.layers],
        }

    def num_fp_vision_frames(self, token_per_frame: int) -> int:
        return (self.layers[0].num_fp() - self.sys_len) // token_per_frame

    def stats(self) -> dict:
        layer = self.layers[0]
        n_fp, n_q = layer.num_fp(), layer.num_quant()
        stats = {
            "kv_bits": self.bits,
            "kv_quantizer": self.quantizer,
            "oscar_center_keys": self.oscar_center_keys,
            "system_tokens": min(self.sys_len, n_fp),
            "fp16_tokens": n_fp,
            "quant_tokens_per_head": n_q,
            "retained_tokens_per_head": n_fp + n_q,
            "retained_vision_tokens_per_head": n_fp - min(self.sys_len, n_fp) + n_q,
            "kv_bytes": self.nbytes(),
        }
        if self.quantizer == "kivi":
            stats.update(kivi_key_groups=0 if layer.k_groups is None else layer.k_groups.numel(),
                         kivi_fp16_carry_tokens=layer.fp_carry,
                         kivi_key_groups_per_layer=[0 if l.k_groups is None else l.k_groups.numel() for l in self.layers],
                         quant_tokens_per_head_per_layer=[l.num_quant() for l in self.layers])
        return stats


class FakeQuantEviction:
    """
    Equal-token control for the FP16 eviction path (kv_bits 16, kvcache_utils.process_kv_cache unchanged).

    After every compression, each kept vision token older than the last `recent_frames` frames is replaced by its
    quantize -> dequantize image (with `codec`'s quantizer), once: tokens already replaced are only kept or dropped
    by later compressions. System tokens, the recent frames and everything appended after the last compression
    (the last block, question, generated tokens) stay FP16, as in the INT path. Storage stays FP16 (a simulation);
    stats() also reports the bytes the same tokens would take in the quantized format.
    """

    def __init__(self, codec: QuantizedKVCache, recent_frames: int):
        if codec.quantizer == "kivi":
            raise NotImplementedError("FakeQuantEviction supports minmax and oscar only")
        self.codec = codec
        self.recent_frames = recent_frames
        self.done = [None] * len(codec.layers)  # bool [H, n_vis]: vision token already quantized

    def apply(self, past_key_values, kept_indices, n_vis_before: int, token_per_frame: int):
        """
        kept_indices: per layer [H, keep] sorted indices into the n_vis_before vision tokens that were in the cache
        before the compression (what process_kv_cache returns)
        """
        sys_len = self.codec.sys_len
        old_end = n_vis_before - self.recent_frames * token_per_frame
        for l, (layer, idx) in enumerate(zip(past_key_values.layers, kept_indices)):
            H = idx.shape[0]
            prev = torch.zeros(H, n_vis_before, dtype=torch.bool, device=idx.device)
            if self.done[l] is not None:
                prev[:, :self.done[l].shape[1]] = self.done[l]
            done = prev.gather(1, idx)
            todo = (idx < old_end) & ~done
            if todo.any():
                k, v = layer.keys[:, :, sys_len:], layer.values[:, :, sys_len:]
                kq, vq = self.codec.layers[l].roundtrip(k, v)
                sel = todo.view(1, H, -1, 1)
                layer.keys = torch.cat([layer.keys[:, :, :sys_len], torch.where(sel, kq, k)], dim=2)
                layer.values = torch.cat([layer.values[:, :, :sys_len], torch.where(sel, vq, v)], dim=2)
                del k, v, kq, vq
            self.done[l] = done | todo

    def stats(self, past_key_values) -> dict:
        codec = self.codec
        n_quant = [0 if d is None else int(d.sum()) for d in self.done]  # summed over heads
        quant_bytes = sum(n_quant) * codec.quant_token_bytes
        fp_bytes = sum((l.keys.shape[1] * l.keys.shape[2] - n) * 2 * l.keys.shape[3] * l.keys.element_size()
                       for l, n in zip(past_key_values.layers, n_quant))
        stat_bytes = sum(t.numel() * t.element_size() for layer in codec.layers
                         for t in (layer.k_mean, layer.k_std) if t is not None)
        H = past_key_values.layers[0].keys.shape[1]
        return {
            "fake_quant_bits": codec.bits,
            "kv_quantizer": codec.quantizer,
            "quant_tokens_per_head": n_quant[0] / H,
            "kv_bytes_if_quantized": quant_bytes + fp_bytes + stat_bytes,
        }


class KeptKVQuantizer:
    """
    INT4 / INT2 storage of the tokens that FP16 eviction keeps (--kept_kv_bits): which tokens are kept does not
    change (same blocks, budget, TaR + VaN and adaptive pooling of kvcache_utils.process_kv_cache), only their
    precision.

    Simulated on the DynamicCache: kept tokens are replaced by their dequantized values in the model dtype, which is
    what the attention over a real INT cache computes on (QuantKVLayer.attend dequantizes to the query dtype). The
    quantizer is QuantizedKVCache's: groups of 64 values, fp16 scale / zero point, keys normalized per channel with
    statistics fixed at the first quantization. A token is quantized once, at the first compression that keeps it;
    later compressions score its dequantized values and only keep or drop it. `finalize` quantizes the vision tokens
    of the last block, which no compression sees, so the whole video is INT at decode. System and text tokens
    stay FP16.

    After every compression all kept vision tokens are quantized and new blocks are appended behind them, so the
    quantized tokens are always the first `n_quant[layer]` vision tokens of every head.
    """

    def __init__(self, num_layers: int, bits: int, group_size: int = GROUP_SIZE, key_channel_norm: bool = True):
        assert bits in (2, 4), f"kept kv bits must be 2 or 4, got {bits}"
        self.bits, self.group_size, self.key_channel_norm = bits, group_size, key_channel_norm
        self.n_quant = [0] * num_layers
        self.k_mean = [None] * num_layers
        self.k_std = [None] * num_layers

    def _roundtrip(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        """Quantize and dequantize k, v [1, H, N, D] exactly like QuantKVLayer._quantize / dequant_range"""
        bits, gs = self.bits, self.group_size
        mean, std = self.k_mean[layer_idx], self.k_std[layer_idx]
        kf = k.float()
        if mean is not None:
            kf = (kf - mean.float()) / std.float()
        k_hat = dequantize_groups(*quantize_groups(kf, bits, gs), bits, torch.float32, gs)
        if mean is not None:
            k_hat = k_hat * std.float() + mean.float()
        v_hat = dequantize_groups(*quantize_groups(v, bits, gs), bits, v.dtype, gs)
        return k_hat.to(k.dtype), v_hat

    def _new_tokens(self, layer_idx: int, new_k: torch.Tensor):
        """Fix the key statistics from the first tokens this layer quantizes"""
        if self.key_channel_norm and self.k_mean[layer_idx] is None and new_k.shape[2] > 1:
            self.k_mean[layer_idx], self.k_std[layer_idx] = key_channel_stats(new_k)

    def apply(self, layer_idx: int, cand_k: torch.Tensor, sel_k: torch.Tensor, sel_v: torch.Tensor,
              indices: torch.Tensor):
        """
        cand_k [1, H, N, D]: vision keys before the compression (the first n_quant already quantized);
        sel_k, sel_v [1, H, n, D]: the tokens kept, at `indices` [H, n] of the candidates.
        Returns sel_k, sel_v with every token that was not yet quantized replaced by its INT round trip.
        """
        n_prev = self.n_quant[layer_idx]
        self._new_tokens(layer_idx, cand_k[:, :, n_prev:])
        k_hat, v_hat = self._roundtrip(layer_idx, sel_k, sel_v)
        already = (indices < n_prev).view(1, *indices.shape, 1)
        self.n_quant[layer_idx] = sel_k.shape[2]
        return torch.where(already, sel_k, k_hat), torch.where(already, sel_v, v_hat)

    def finalize(self, past_key_values, sys_len: int):
        """Quantize the vision tokens not quantized yet (the last block) in place"""
        for layer_idx, layer in enumerate(past_key_values.layers):
            start = sys_len + self.n_quant[layer_idx]
            k, v = layer.keys[:, :, start:], layer.values[:, :, start:]
            if k.shape[2] == 0:
                continue
            self._new_tokens(layer_idx, k)
            k_hat, v_hat = self._roundtrip(layer_idx, k, v)
            layer.keys = torch.cat([layer.keys[:, :, :start], k_hat], dim=2)
            layer.values = torch.cat([layer.values[:, :, :start], v_hat], dim=2)
            self.n_quant[layer_idx] += k.shape[2]

    def stats(self, past_key_values, sys_len: int) -> dict:
        """dynamic_cache_stats with kv_bytes counted as INT storage of the quantized tokens"""
        stats = dynamic_cache_stats(past_key_values, sys_len)
        layers = past_key_values.layers
        _, H, n, D = layers[0].keys.shape
        n_quant = self.n_quant[0]
        fp_bytes = sum(2 * H * (l.keys.shape[2] - q) * D * l.keys.element_size()
                       for l, q in zip(layers, self.n_quant))
        # A head keeps its tokens in temporal order like the FP16 cache, so no positions are stored
        q_bytes = sum(H * q * quant_token_bytes(D, self.bits, self.group_size, with_position=False)
                      for q in self.n_quant)
        stat_bytes = sum(t.numel() * t.element_size() for t in self.k_mean + self.k_std if t is not None)
        stats.update(
            kept_kv_bits=self.bits,
            fp16_tokens=n - n_quant,
            quant_tokens_per_head=n_quant,
            kv_bytes=fp_bytes + q_bytes + stat_bytes,
            kv_bytes_if_fp16=stats["kv_bytes"],
        )
        return stats


def kivi_quantize_keys_ragged(k: torch.Tensor, start: torch.Tensor, end: torch.Tensor, bits: int, group_size: int):
    """
    kivi_quantize_keys over a different range of slots in every head: head h quantizes slots start[h] .. end[h] - 1
    of k [1, H, n, D] in groups of `group_size` consecutive slots from start[h]; its last group may be shorter, and
    every group's statistics cover only its own slots. Full groups get exactly kivi_quantize_keys' codes and stats.

    Returns packed [1, H, n, D * bits / 8] (0 outside the ranges), scale / zero [1, H, n_groups, D] (STAT_DTYPE),
    lengths [H, n_groups] (tokens of each group; 0 = the head has no such group) and the group of each slot
    [1, H, n] (n_groups outside the ranges).
    """
    _, H, n, D = k.shape
    qmax = (1 << bits) - 1
    slot = torch.arange(n, device=k.device).view(1, -1)
    rel = slot - start.view(-1, 1)
    valid = (rel >= 0) & (slot < end.view(-1, 1))
    span = (end - start).clamp_min(0)
    n_groups = -(-int(span.max()) // group_size) if H else 0
    group = torch.where(valid, rel.div(group_size, rounding_mode="floor"), n_groups).unsqueeze(0)  # [1, H, n]
    idx = group.unsqueeze(-1).expand(-1, -1, -1, D)
    kf = k.float()
    stat_max = torch.finfo(STAT_DTYPE).max
    # One extra row collects the slots outside the ranges
    lo = kf.new_full((1, H, n_groups + 1, D), float("inf")).scatter_reduce_(2, idx, kf, "amin")
    hi = kf.new_full((1, H, n_groups + 1, D), float("-inf")).scatter_reduce_(2, idx, kf, "amax")
    lo, hi = lo.clamp(-stat_max, stat_max), hi.clamp(-stat_max, stat_max)
    zero = lo.to(STAT_DTYPE)
    scale = ((hi - zero.float()) / qmax).clamp(max=stat_max).to(STAT_DTYPE)
    codes = ((kf - zero.float().gather(2, idx)) / scale.float().gather(2, idx).clamp_min(1e-12)).round_().clamp_(0, qmax)
    codes = codes.masked_fill_(~valid.view(1, H, n, 1), 0).to(torch.uint8)
    g = torch.arange(n_groups, device=k.device).view(1, -1)
    lengths = (span.view(-1, 1) - g * group_size).clamp(0, group_size)
    return pack_codes(codes, bits), scale[:, :, :n_groups], zero[:, :, :n_groups], lengths, group


class _KeptFP16ViewLayer:
    """
    One layer of KeptKVCache.fp16_view(): keys / values are the FP16 cache of InfiniPot-V's eviction path, dequantized
    on first access; the compressed tensors process_kv_cache assigns back are dropped (KeptKVCache.keep applies its
    kept indices to the real storage), so only one layer's view is alive at a time.
    """

    def __init__(self, layer: "KeptKVLayer"):
        self._layer, self._kv = layer, None

    def _get(self, i):
        if self._kv is None:
            self._kv = self._layer.fp16_kv()
        return self._kv[i]

    def _drop(self, _):
        self._kv = None

    keys = property(lambda self: self._get(0), _drop)
    values = property(lambda self: self._get(1), _drop)


class KeptKVLayer(QuantKVLayer):
    """
    One layer of KeptKVCache. Per head, in temporal order like the FP16 eviction cache (no positions are stored):
        fp_k / fp_v [1, H, L_fp, D]: system tokens, then the vision tokens not quantized yet (the FP16 residual of
            the last compression and the block appended since; after finalize the residual's recent frames and the
            KIVI leftover of < kivi_group_size tokens), then text
        k_codes / v_codes [1, H, N, D * bits / 8] uint8: the N quantized vision tokens kept, before the FP16 ones
    "minmax" / "oscar": per-token scale / zero point [1, H, N, groups] as in QuantKVLayer (k_mean / k_std: the key
    channel statistics, fixed at the first compression). "kivi": v_scale / v_zero per token [1, H, N, D / G]; the key
    groups are flat over the heads, head 0's first, each head's in temporal order: k_scale / k_zero [n_groups, D]
    (STAT_DTYPE) and k_glen [n_groups] int32, the live tokens of each group (a group's tokens are consecutive in its
    head's sequence and its statistics stay while one of them is live).
    """

    def __init__(self, cache: "KeptKVCache", layer_idx: int = 0):
        super().__init__(cache, layer_idx)
        self.k_glen = None
        self.head_layers = None  # rare ragged residual: independent storage, equal total tokens per head

    def num_fp(self) -> int:
        return self.head_layers[0].num_fp() if self.head_layers else super().num_fp()

    def num_quant(self) -> int:
        if self.head_layers:
            return self.head_layers[0].num_quant()
        return 0 if self.k_codes is None else self.k_codes.shape[2]

    def _tensors(self):
        if self.head_layers:
            return [t for head in self.head_layers for t in head._tensors()]
        return super()._tensors() + [self.k_glen]

    def append(self, key_states, value_states):
        if self.head_layers:
            for h, head in enumerate(self.head_layers):
                head.append(key_states[:, h:h+1], value_states[:, h:h+1])
            self.seen += key_states.shape[2]
        else:
            super().append(key_states, value_states)

    def attend(self, query, scaling: float):
        if not self.head_layers:
            return super().attend(query, scaling)
        group = query.shape[1] // len(self.head_layers)
        return torch.cat([head.attend(query[:, h*group:(h+1)*group], scaling)
                          for h, head in enumerate(self.head_layers)], dim=2)

    def _split_heads(self):
        """Preserve codes/statistics while allowing different FP16 residual lengths in each head."""
        # Keep the actual cache weak reference (constructing a weak proxy of a proxy is invalid).
        heads = []
        tensors = ("fp_k", "fp_v", "k_codes", "v_codes", "v_scale", "v_zero", "k_mean", "k_std")
        if self.cache.quantizer != "kivi":
            tensors += ("k_scale", "k_zero")
        if self.k_glen is not None:
            ends = self.k_glen.long().cumsum(0)
            group_head = (ends - self.k_glen.long()) // self.num_quant()
        for h in range(self.fp_k.shape[1]):
            head = object.__new__(KeptKVLayer)
            head.__dict__ = self.__dict__.copy()
            for name in tensors:
                tensor = getattr(self, name)
                setattr(head, name, None if tensor is None else tensor[:, h:h+1].clone())
            if self.cache.quantizer == "kivi" and self.k_glen is not None:
                live = group_head == h
                head.k_glen = self.k_glen[live].clone()
                head.k_scale = self.k_scale[live].clone()
                head.k_zero = self.k_zero[live].clone()
            heads.append(head)
        for name in tensors + ("k_scale", "k_zero", "k_glen"):
            setattr(self, name, None)
        self.head_layers = heads

    def keep_recent(self, idx, recent_tokens):
        if not self.head_layers and recent_tokens > 0:
            N = self.num_quant()
            n_cand = N + self.num_fp() - self.cache.sys_len
            recent = (idx >= max(N, n_cand - recent_tokens)).sum(dim=1)
            if int(recent.max()) > int((idx >= N).sum(dim=1).min()):
                self._split_heads()
        if self.head_layers:
            for h, head in enumerate(self.head_layers):
                row = idx[h:h+1]
                head.keep(row, head.fp16_residual(row, recent_tokens))
        else:
            self.keep(idx, self.fp16_residual(idx, recent_tokens))

    def dequant_range(self, start: int, end: int, dtype):
        if self.cache.quantizer != "kivi":
            return super().dequant_range(start, end, dtype)
        cache = self.cache
        rows = self._kivi_group_rows(start, end)
        k = kivi_dequantize_keys(self.k_codes[:, :, start:end], self.k_scale[rows], self.k_zero[rows], cache.bits,
                                 dtype)
        v = dequantize_groups(self.v_codes[:, :, start:end], self.v_scale[:, :, start:end],
                              self.v_zero[:, :, start:end], cache.bits, dtype, cache.group_size)
        return k, v

    def _kivi_group_rows(self, start: int, end: int):
        """Row in k_scale / k_zero of stored tokens [start, end) of every head -> [1, H, end - start] long"""
        H, N = self.k_codes.shape[1], self.num_quant()
        flat = (torch.arange(H, device=self.k_codes.device).view(1, -1, 1) * N
                + torch.arange(start, end, device=self.k_codes.device).view(1, 1, -1))
        return torch.searchsorted(self.k_glen.long().cumsum(0), flat, right=True)

    def fp16_kv(self, dtype=None):
        """[system | stored tokens dequantized | FP16 tokens] keys, values [1, H, L, D] in the model dtype"""
        if self.head_layers:
            kv = [head.fp16_kv(dtype) for head in self.head_layers]
            return tuple(torch.cat([pair[i] for pair in kv], dim=1) for i in range(2))
        dtype = self.fp_k.dtype if dtype is None else dtype
        s = min(self.cache.sys_len, self.num_fp())
        if self.num_quant() == 0:
            return self.fp_k.to(dtype), self.fp_v.to(dtype)
        k, v = self.dequant_range(0, self.num_quant(), dtype)
        return (torch.cat([self.fp_k[:, :, :s].to(dtype), k, self.fp_k[:, :, s:].to(dtype)], dim=2),
                torch.cat([self.fp_v[:, :, :s].to(dtype), v, self.fp_v[:, :, s:].to(dtype)], dim=2))

    def fp16_residual(self, idx: torch.Tensor, recent_tokens: int) -> int:
        """
        Kept tokens of every head that keep() leaves FP16 at a compression: the kept FP16 candidates among the last
        `recent_tokens` candidate slots (the recent frames), as many in every head so that the FP16 part is not
        ragged: the largest such count over the heads, capped by the fewest kept FP16 candidates of a head. When the
        selection keeps the whole recent frames in every head (InfiniPot-V with TaR: its query frames), exactly
        those. keep_recent() splits the heads if this cap would exclude a selected recent token.
        idx [H, K] as in keep().
        """
        if recent_tokens <= 0:
            return 0
        N = self.num_quant()
        n_cand = N + self.num_fp() - self.cache.sys_len
        recent = (idx >= max(N, n_cand - recent_tokens)).sum(dim=1)
        return min(int(recent.max()), int((idx >= N).sum(dim=1).min()))

    def keep(self, idx: torch.Tensor, n_fp16: int = 0):
        """
        Apply FP16 eviction's selection. idx [H, K] (sorted per head): kept slots of the vision sequence [stored
        tokens | FP16 vision tokens]. Stored tokens are only gathered; kept FP16 tokens are quantized (once) and
        appended in order, except the last n_fp16 kept tokens of every head (FP16 candidates, fp16_residual), which
        stay FP16; the others are dropped.
        """
        cache = self.cache
        s, N = cache.sys_len, self.num_quant()
        fp_k, fp_v = self.fp_k[:, :, s:], self.fp_v[:, :, s:]
        D = self.fp_k.shape[3]
        idx = idx.unsqueeze(0).long()
        K = idx.shape[2] - n_fp16
        res_idx, idx = idx[:, :, K:], idx[:, :, :K]
        assert bool((res_idx >= N).all()), "the FP16 residual must be FP16 candidates"
        stored = idx < N  # a prefix of every head's row
        n_stored = stored.sum(dim=2)[0]
        if cache.needs_key_stats and self.k_mean is None and fp_k.shape[2] > 1:
            # From every FP16 candidate of the first compression (KeptKVQuantizer._new_tokens, QuantKVLayer.compress)
            self._fix_key_stats(fp_k)

        names = ("k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero")
        per_token = (0, 3, 4, 5) if cache.quantizer == "kivi" else range(6)
        if K == 0:  # every kept token stays FP16
            for name in names + ("k_glen",):
                setattr(self, name, None)
        elif bool(stored.all()):  # no FP16 candidates to quantize (or gather placeholders from)
            out = {}
            for i in per_token:
                tensor = getattr(self, names[i])
                out[names[i]] = tensor.gather(
                    2, idx.unsqueeze(-1).expand(-1, -1, -1, tensor.shape[-1])).contiguous()
            if cache.quantizer == "kivi":
                self._keep_kivi_groups(idx, stored)
            for name, tensor in out.items():
                setattr(self, name, tensor)
        else:
            new_idx = (idx - N).clamp_min(0).unsqueeze(-1).expand(-1, -1, -1, D)
            new_k, new_v = fp_k.gather(2, new_idx), fp_v.gather(2, new_idx)
            if cache.quantizer == "kivi":
                k_codes, k_scale, k_zero, lengths, _ = kivi_quantize_keys_ragged(
                    new_k, n_stored, torch.full_like(n_stored, K), cache.bits, cache.group_size)
                new = (k_codes, None, None) + quantize_groups(new_v, cache.bits, cache.group_size)
            else:
                new = self._quantize(new_k, new_v)
            keep_idx = idx.clamp(max=max(N - 1, 0))
            out = {}
            for i in per_token:
                t_new = new[i]
                if N > 0:
                    t_old = getattr(self, names[i]).gather(
                        2, keep_idx.unsqueeze(-1).expand(-1, -1, -1, t_new.shape[-1]))
                    t_new = torch.where(stored.unsqueeze(-1), t_old, t_new)
                out[names[i]] = t_new.contiguous()
            if cache.quantizer == "kivi":
                self._keep_kivi_groups(idx, stored, k_scale, k_zero, lengths)
            for name, t in out.items():
                setattr(self, name, t)

        res_idx = (res_idx - N).unsqueeze(-1).expand(-1, -1, -1, D)
        self.fp_k = torch.cat([self.fp_k[:, :, :s], fp_k.gather(2, res_idx)], dim=2)
        self.fp_v = torch.cat([self.fp_v[:, :, :s], fp_v.gather(2, res_idx)], dim=2)

    def _keep_kivi_groups(self, idx, stored, new_scale=None, new_zero=None, new_len=None):
        """
        Key groups after keep(): every old group that a kept stored token belongs to (its live count updated), then
        the new groups of each head; flat over the heads in head order
        """
        H, N = idx.shape[1], self.num_quant()
        device = idx.device
        heads, lens, scales, zeros = [], [], [], []
        if N > 0:
            rows = self._kivi_group_rows(0, N).gather(2, idx.clamp(max=N - 1))[stored]
            count = torch.zeros(self.k_glen.numel(), dtype=torch.long, device=device).scatter_add_(
                0, rows, torch.ones_like(rows))
            live = count > 0
            first = self.k_glen.long().cumsum(0) - self.k_glen.long()  # flat index of each group's first token
            heads.append((first // N)[live])
            lens.append(count[live])
            scales.append(self.k_scale[live])
            zeros.append(self.k_zero[live])
        if new_len is not None:
            valid = new_len > 0  # [H, n_groups]
            heads.append(torch.arange(H, device=device).view(-1, 1).expand_as(new_len)[valid])
            lens.append(new_len[valid])
            scales.append(new_scale[0][valid])
            zeros.append(new_zero[0][valid])
        order = torch.cat(heads).argsort(stable=True)
        self.k_glen = torch.cat(lens)[order].to(KIVI_GROUP_ID_DTYPE).contiguous()
        self.k_scale = torch.cat(scales)[order].contiguous()
        self.k_zero = torch.cat(zeros)[order].contiguous()

    def finalize(self, recent_tokens: int = 0):
        """
        Quantize the FP16 vision tokens before the question (the last block, which no compression saw, and the
        residual of the last compression) except the last `recent_tokens` (the recent frames): "minmax" / "oscar" all
        of them, "kivi" the whole key groups of kivi_group_size; the leftover (< group size, the same in every head)
        stays FP16
        """
        if self.head_layers:
            for head in self.head_layers:
                head.finalize(recent_tokens)
            return
        cache = self.cache
        s = cache.sys_len
        n_fp = self.num_fp() - s
        n_q = max(0, n_fp - recent_tokens)
        n_new = n_q // cache.group_size * cache.group_size if cache.quantizer == "kivi" else n_q
        if n_new == 0:
            return
        H = self.fp_k.shape[1]
        idx = torch.arange(self.num_quant() + n_fp, device=self.fp_k.device).view(1, -1).expand(H, -1)
        self.keep(idx, n_fp - n_new)


class KeptKVCache(QuantizedKVCache):
    """
    Real INT4 / INT2 storage of the tokens InfiniPot-V's FP16 eviction keeps (--kept_kv_bits with --kv_bits 16):
    the eviction (block sizes, budget, kvcache_utils.process_kv_cache's TaR + VaN + pooling) is the FP16 run's,
    only the precision of the kept vision tokens changes. KeptKVQuantizer simulates the same on a DynamicCache.

    The model writes and attends through QuantizedKVCache's interface (update / QuantKVLayer.attend: the FP16 part
    with causal attention, the quantized part dequantized tile by tile). At each compression process_kv_cache runs
    unchanged on fp16_view() = [system | stored tokens dequantized | FP16 vision tokens], per layer; keep() then
    gathers the kept stored tokens (never re-quantized), quantizes the kept FP16 ones once and drops the others.
    FP16 residual (the INT path's rule, QuantizedKVCache.fp16_recent_frames): the kept tokens of the last R =
    max(recent_frames, "kivi": ceil(kivi_residual / tokens per frame)) frames stay FP16 at a compression
    (fp16_residual) and are quantized at a later one if still kept; finalize() quantizes the FP16 vision tokens
    before the question except the last R frames (KIVI: whole groups; the leftover stays FP16). After a compression
    every other kept vision token is quantized. System and text tokens stay FP16. The residual changes the
    precision of kept tokens only, never which tokens are kept.

    Differences from the FP16 run: stored tokens are scored on their dequantized values at later compressions (the
    FP16 originals are gone), and blocks after the first are computed attending to the quantized cache, so their keys
    and values (and hence the scores) differ by the quantization error. The kept token count per head is the same.

    KIVI groups G = kivi_group_size consecutive tokens of each head's kept sequence (heads keep different stored
    tokens, so the groups differ per head). The tokens a compression quantizes in a head form groups from its first
    one; its last group may be shorter than G (heads keep different numbers of stored tokens, so they cannot all
    end on whole groups while keeping equal token counts). Group statistics cover only the kept tokens of the group.
    """

    def __init__(self, *args, recent_frames: int = 0, kivi_residual: int = 0, **kwargs):
        """
        QuantizedKVCache's arguments. recent_frames, kivi_residual: the FP16 residual, R recent frames as in
        fp16_recent_frames (0, 0: none, every kept vision token quantized)
        """
        super().__init__(*args, kivi_residual=kivi_residual, **kwargs)
        self.recent_frames = recent_frames
        self.token_per_frame = None  # set by compress_fp16 / finalize
        self.layers = [KeptKVLayer(self, i) for i in range(len(self.layers))]

    def compress(self, *args, **kwargs):
        raise NotImplementedError("KeptKVCache follows FP16 eviction: use compress_fp16(process_kv_cache, ...)")

    def fp16_view(self):
        """A DynamicCache stand-in for kvcache_utils.process_kv_cache (layers[i].keys / .values, get_seq_length)"""
        layers = [_KeptFP16ViewLayer(layer) for layer in self.layers]
        seq_len = self.get_seq_length()
        return types.SimpleNamespace(layers=layers, get_seq_length=lambda layer_idx=0: seq_len)

    def compress_fp16(self, select_fn, **kwargs):
        """
        select_fn(past_key_values=fp16_view(), **kwargs) -> (_, kept_indices) like process_kv_cache; applies the
        kept indices (keep) and returns them (None: nothing compressed)
        """
        self.token_per_frame = kwargs["token_per_frame"]
        _, kept_indices = select_fn(past_key_values=self.fp16_view(), **kwargs)
        if kept_indices is not None:
            self.keep(kept_indices, self.recent_tokens())
        return kept_indices

    def recent_tokens(self) -> int:
        """Tokens of the R recent frames the FP16 residual covers"""
        if self.token_per_frame is None:
            if self.fp16_recent_frames(1, self.recent_frames):
                raise ValueError("the FP16 residual needs token_per_frame (compress_fp16 or finalize)")
            return 0
        return self.fp16_recent_frames(self.token_per_frame, self.recent_frames) * self.token_per_frame

    def keep(self, kept_indices, recent_tokens: int = 0):
        """
        kept_indices: per layer [H, K] sorted indices into the vision tokens (what process_kv_cache returns); the
        kept ones among the last recent_tokens candidates stay FP16 (KeptKVLayer.fp16_residual)
        """
        for layer, idx in zip(self.layers, kept_indices):
            layer.keep_recent(idx, recent_tokens)

    def finalize(self, token_per_frame: Optional[int] = None):
        if token_per_frame is not None:
            self.token_per_frame = token_per_frame
        recent_tokens = self.recent_tokens()
        for layer in self.layers:
            layer.finalize(recent_tokens)

    def fp16_bytes(self) -> int:
        """Bytes the same tokens take in the model dtype (the FP16 run's kv_bytes)"""
        return sum(2 * self.num_kv_heads * self.head_dim * self.fp_elem_bytes * (l.num_fp() + l.num_quant())
                   for l in self.layers)

    def stats(self) -> dict:
        layer = self.layers[0]
        heads = layer.head_layers or [layer]
        n_fp = sum(h.num_fp() for h in heads) / len(heads) if layer.head_layers else layer.num_fp()
        n_q = sum(h.num_quant() for h in heads) / len(heads) if layer.head_layers else layer.num_quant()
        sys_tokens = min(self.sys_len, n_fp)
        stats = {
            "kv_bits": 16,
            "kept_kv_bits": self.bits,
            "kept_kv_storage": "real",
            "kv_quantizer": self.quantizer,
            "system_tokens": sys_tokens,
            "fp16_tokens": n_fp,
            "quant_tokens_per_head": n_q,
            "retained_tokens_per_head": n_fp + n_q,
            "retained_vision_tokens_per_head": n_fp - sys_tokens + n_q,
            "kv_bytes": self.nbytes(),
            "kv_bytes_if_fp16": self.fp16_bytes(),
        }
        # FP16 residual: the recent frames' tokens kept FP16 (after finalize: those of the last R frames)
        T = self.token_per_frame
        residual = min(self.recent_tokens(), n_fp - sys_tokens)
        stats.update(fp16_recent_frames=0 if T is None else self.fp16_recent_frames(T, self.recent_frames),
                     fp16_residual_tokens=residual)
        if self.quantizer == "oscar":
            stats["oscar_center_keys"] = self.oscar_center_keys
        if self.quantizer == "kivi":
            stats.update(kivi_group_size=self.group_size,
                         kivi_key_groups_per_layer=[sum(0 if h.k_glen is None else h.k_glen.numel()
                                                       for h in (l.head_layers or [l])) for l in self.layers],
                         kivi_fp16_leftover_tokens=n_fp - sys_tokens - residual)
        return stats


def tar_share_of_past(tar_ratio: float, compress_frames: float, recent_frames: int) -> float:
    """
    Fraction of the past (non-recent) budget that InfiniPot-V gives to TaR. The original keeps
    round(tar_ratio * C) frames' worth by TaR, the recent query frames included, and the rest by VaN.
    """
    past = compress_frames - recent_frames
    if past <= 0:
        return 0.0
    return min(1.0, max(0.0, (tar_ratio * compress_frames - recent_frames) / past))


# ---------------------------------------------------------------------------
# Hook into transformers' attention dispatch
# ---------------------------------------------------------------------------

def _wrap(original):
    def forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if isinstance(key, QuantKVLayer):
            return key.attend(query, module.scaling if scaling is None else scaling), None
        return original(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    forward._quant_kv_original = original
    return forward


def install_quant_attention(names=("flash_attention_2", "sdpa")):
    """
    Wrap the registered attention functions so that layers backed by QuantizedKVCache use the tiled
    mixed-precision attention. Any other call (the vision tower, DynamicCache) goes to the original function.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    for name in names:
        fn = ALL_ATTENTION_FUNCTIONS[name]
        if getattr(fn, "_quant_kv_original", None) is None:
            AttentionInterface.register(name, _wrap(fn))


def kv_cache_nbytes(past_key_values) -> int:
    """Bytes of a QuantizedKVCache / KeptKVCache (nbytes) or of a DynamicCache's keys and values"""
    if isinstance(past_key_values, QuantizedKVCache):
        return past_key_values.nbytes()
    return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
               for l in past_key_values.layers)


def dynamic_cache_stats(past_key_values, sys_len: int) -> dict:
    """Same stats as QuantizedKVCache.stats for a DynamicCache (FP16 eviction)"""
    layers = past_key_values.layers
    n = layers[0].keys.shape[2]
    kv_bytes = kv_cache_nbytes(past_key_values)
    return {
        "kv_bits": 16,
        "system_tokens": min(sys_len, n),
        "fp16_tokens": n,
        "quant_tokens_per_head": 0,
        "retained_tokens_per_head": n,
        "retained_vision_tokens_per_head": n - min(sys_len, n),
        "kv_bytes": kv_bytes,
    }
