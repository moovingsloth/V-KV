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

Quantization-only ablations (docs/quantonly_ab.md, uniform "oscar" INT2 caches with --force_keep_indices_from only):
- sys_fp16_tokens=n: only the first n system tokens stay FP16; the other system tokens are quantized like old vision
  tokens (OSCAR INT2, the layer's rotation and key mean) at the layer's first compression, when its key mean is
  fixed, and kept in place as their dequantized FP16 values (simulated storage: nbytes() counts them as INT tokens).
  None (default) keeps every system token FP16 as before.
- value_bits_per_layer=[...]: per-layer bit width of the stored values. A layer at 4 while the cache is 2-bit stores
  its values in KIVI INT4 format (per token, groups of kivi_group_size values along head_dim, fp16 scale / zero, as
  the "kivi" quantizer's values) and its keys in OSCAR INT2. Real storage: nbytes() counts the real tensors.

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

Ablations of the InfiniPot-V ranking (tar / van, default both on; docs/ablation_notes.md): with tar=False the whole past
budget goes to VaN (pooled with adaptive_pooling), with van=False all of it to TaR (no VaN, so adaptive pooling has
nothing to pool). The byte budget, the recent FP16 frames and the KIVI fit are unchanged. Uniform selection without
scores is method "uniform".

FakeQuantEviction applies either quantizer to the FP16 eviction path without changing what it keeps (equal-token
control: the same tokens as FP16 InfiniPot-V, but the older ones go through quantize -> dequantize once).

HeadMixKVCache (--kv_bits mixed --head_bits, docs/headmix.md) gives every KV head its own bit width: 4-bit heads in
KIVI format, 2-bit heads in OSCAR format, both real packed storage. A layer with both widths keeps one QuantKVLayer
per width (MixedKVLayer) with the width's share of the layer's bytes and its own selection; attention runs per
group with the group's query heads. EvictionRecorder records the InfiniPot-V score and fate of every vision token.
compress_forced (--force_keep_indices_from) works the same way: each head group replays the reference's tokens with
its own format's QuantKVLayer.compress_forced (docs/quantonly.md).
"""

import json
import math
import re
import weakref
from typing import Optional, Sequence

import torch

from vkv.kvcache_utils import layer_pooling, pool_scores_at_positions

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


class ForceKeepMismatch(RuntimeError):
    """--force_keep_indices_from: the run cannot hold exactly the reference's kept tokens"""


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


def kivi_key_codes(k: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Packed codes of keys k [..., n, D] given the scale / zero of each token's key group [..., n, D] (STAT_DTYPE):
    the codes kivi_quantize_keys gives them when their whole group is quantized at once
    """
    qmax = (1 << bits) - 1
    codes = ((k.float() - zero.float()) / scale.float().clamp_min(1e-12)).round_().clamp_(0, qmax)
    return pack_codes(codes.to(torch.uint8), bits)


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
        # "kivi" compress_forced only: key group straddling the INT / FP16 boundary, its scale / zero [1, H, 1, D]
        # taken over the whole group while it was FP16; its newer tokens are quantized with them later
        self.kivi_pending = None
        self.kivi_pending_scale = self.kivi_pending_zero = None
        # cache.sys_fp16_tokens: system tokens [sys_fp16_tokens, sys_quantized + sys_fp16_tokens) hold their INT
        # round trip (simulated INT storage, counted as INT in nbytes)
        self.sys_quantized = 0
        # Per-channel key statistics fixed at the first compression; keys are quantized as (k - mean) / std
        self.k_mean = self.k_std = None
        # [1, H, N] bool, with cache.track_core: stored tokens in the InfiniPot-V core (what FP16 eviction keeps in
        # the same bytes) at the last compression
        self.core_mask = None
        self.last_core = None  # set by _select for the methods built on that core
        # Global KV head of each stored head (HeadMixKVCache groups); None = all heads of the layer in order
        self.head_ids = None
        # With cache.evict_recorder: (pooled VaN, TaR score, TaR picks) of the last InfiniPot-V ranking
        self.last_score_parts = None
        # adaptive_bits.QueryTap (--layer_bits_adaptive): called with (layer_idx, query, scaling) by attend
        self.query_tap = None

    # -- sizes --------------------------------------------------------------
    def num_fp(self) -> int:
        return 0 if self.fp_k is None else self.fp_k.shape[2]

    def num_quant(self) -> int:
        return 0 if self.pos is None else self.pos.shape[2]

    def global_heads(self) -> torch.Tensor:
        """KV head index in the model of each head stored here"""
        if self.head_ids is not None:
            return self.head_ids
        return torch.arange(self.cache.num_kv_heads)

    def _tensors(self):
        return [self.fp_k, self.fp_v, self.k_codes, self.k_scale, self.k_zero,
                self.v_codes, self.v_scale, self.v_zero, self.pos, self.k_mean, self.k_std, self.k_groups,
                self.kivi_pending_scale, self.kivi_pending_zero]

    def nbytes(self) -> int:
        real = sum(t.numel() * t.element_size() for t in self._tensors() if t is not None)
        if self.sys_quantized and self.fp_k is not None:
            # Simulated INT system tokens: their FP16 rows out, their INT bytes in
            H, D = self.fp_k.shape[1], self.fp_k.shape[3]
            real += self.sys_quantized * H * (self.cache.layer_quant_token_bytes(self.layer_idx)
                                              - 2 * D * self.fp_k.element_size())
        return real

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
            vb = cache.value_bits(self.layer_idx)
            if vb != bits:  # value_bits_per_layer: KIVI-format values
                return k.to(dtype), dequantize_groups(v_codes, v_scale, v_zero, vb, dtype, cache.value_group_size)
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
            vb = cache.value_bits(self.layer_idx)
            keys = oscar_quantize(kf, rot_k, cache.oscar_clip_k, bits)
            if vb != bits:  # value_bits_per_layer: KIVI-format values (per token, groups along head_dim)
                return keys + quantize_groups(v, vb, cache.value_group_size)
            return keys + oscar_quantize(v, rot_v, cache.oscar_clip_v, bits)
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

    def _quantize_system(self):
        """
        cache.sys_fp16_tokens: replace system tokens [sys_fp16_tokens, sys_len) by their INT round trip, once, at the
        layer's first compression (after its key mean is fixed, so they are quantized like the old vision tokens)
        """
        cache = self.cache
        if cache.sys_fp16_tokens is None or self.sys_quantized:
            return
        lo, hi = cache.sys_fp16_tokens, min(cache.sys_len, self.num_fp())
        if hi <= lo:
            return
        kq, vq = self._dequant(*self._quantize(self.fp_k[:, :, lo:hi], self.fp_v[:, :, lo:hi]), self.fp_k.dtype)
        self.fp_k = torch.cat([self.fp_k[:, :, :lo], kq, self.fp_k[:, :, hi:]], dim=2)
        self.fp_v = torch.cat([self.fp_v[:, :, :lo], vq, self.fp_v[:, :, hi:]], dim=2)
        self.sys_quantized = hi - lo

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
        if self.query_tap is not None:
            self.query_tap(self.layer_idx, query, scaling)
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

    def last_query_logits(self, query, scaling: float):
        """
        --attn_sparsity_dir side computation: the attention logits [Hq, N] (fp32) of the last query position over
        every key it attends (all FP16 tokens, the just appended ones included, and every stored INT token,
        dequantized tile by tile as attend() does). softmax of a row gives the probabilities attend() uses; the
        key order (FP16 part, then INT part) is not the time order
        """
        q = query[0, :, -1]
        parts = [gqa_last_query_logits(q, self.fp_k[0], scaling)]
        for t0 in range(0, self.num_quant(), self.cache.k_tile):
            k_t, _ = self.dequant_range(t0, min(self.num_quant(), t0 + self.cache.k_tile), query.dtype)
            parts.append(gqa_last_query_logits(q, k_t[0], scaling))
            del k_t
        return torch.cat(parts, dim=1)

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
        self._quantize_system()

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
        self.last_score_parts = None
        if n_cand <= keep:
            sel = torch.arange(n_cand, device=device).view(1, 1, -1).expand(1, H, -1)
        else:
            sel = self._select(keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T)
            core = self.last_core
            # Restore temporal order within each head
            order = all_pos.gather(2, sel).argsort(dim=2)
            sel = sel.gather(2, order)
        if cache.evict_recorder is not None:
            cache.evict_recorder.record(self.layer_idx, self.global_heads(), all_pos, sel, self.last_score_parts)
        if cache.track_core:
            self._mark_core(sel, core, n_cand, lambda old_k=old_k, old_v=old_v, recent_k=recent_k: self._select(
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

    def kept_positions(self) -> torch.Tensor:
        """Global positions [H, n] of the kept vision tokens (stored and FP16), sorted per head"""
        sys_len = min(self.cache.sys_len, self.num_fp())
        fp = self.fp_positions()[sys_len:].long()
        H = self.fp_k.shape[1]
        fp = fp.view(1, -1).expand(H, -1)
        if self.pos is None:
            return fp.contiguous()
        return torch.cat([self.pos[0].long(), fp], dim=1).sort(dim=1).values

    def compress_forced(self, keep_pos: torch.Tensor, token_per_frame: int, recent_frames: int) -> bool:
        """
        --force_keep_indices_from: keep exactly the vision tokens at global positions keep_pos [H, n] (strictly
        increasing per head, the same count for every head) instead of ranking them; nothing else is evicted.
        As compress(): the system tokens and the last recent_frames frames ("kivi": at least its residual) stay
        FP16, every other kept token is stored INT, quantized once, the first time it is older than the recent
        frames. The recent frames are shared by the heads, so every head must keep all of them.

        "kivi": the old tokens are quantized in key groups of group_size positions like _compress_kivi, but none
        stays FP16 (no fp_carry, which a head could not evict on its own): the key group straddling the end of the
        old tokens takes its scale / zero over all of its tokens, the newer ones still FP16 in the recent frames
        (kivi_pending), and those are quantized with the same scale / zero at the next compression. So every key
        has the codes KIVI gives it on the full stream; the straddling group's tokens are only quantized earlier.

        Raises ForceKeepMismatch if a kept position is not in the cache or a recent FP16 token is not kept.
        Returns False if the cache was left unchanged.
        """
        cache = self.cache
        sys_len, T = cache.sys_len, token_per_frame
        if self.fp_carry:
            raise RuntimeError("compress_forced cannot follow compress() with a KIVI FP16 carry")
        R = cache.fp16_recent_frames(T, recent_frames)
        n_vis = self.num_fp() - sys_len
        assert n_vis % T == 0, f"FP16 vision tokens ({n_vis}) must be whole frames of {T} tokens"
        H = self.fp_k.shape[1]
        device = self.fp_k.device
        keep_pos = keep_pos.to(device).long()
        if keep_pos.dim() != 2 or keep_pos.shape[0] != H:
            raise ForceKeepMismatch(f"layer {self.layer_idx}: kept positions {tuple(keep_pos.shape)} for {H} heads")
        n_recent = min(n_vis, R * T)
        n_old = n_vis - n_recent
        n_keep_old = keep_pos.shape[1] - n_recent
        recent = torch.arange(self.seen - n_recent, self.seen, device=device)
        if n_keep_old < 0 or not torch.equal(keep_pos[:, n_keep_old:], recent.expand(H, -1)):
            raise ForceKeepMismatch(
                f"layer {self.layer_idx}: the reference does not keep every token of the last {R} frames in every "
                f"head, which stay FP16 here (recent_fp16_frames / kivi_residual)")
        keep_old = keep_pos[:, :n_keep_old].unsqueeze(0)
        first = self.seen - n_vis  # position of the first FP16 vision token
        old_pos = torch.arange(first, first + n_old, device=device, dtype=POS_DTYPE).view(1, 1, -1).expand(1, H, -1)
        n_prev = self.num_quant()
        all_pos = old_pos if n_prev == 0 else torch.cat([self.pos, old_pos], dim=2)  # sorted per head
        n_cand = all_pos.shape[2]
        if n_cand == 0:
            if n_keep_old:
                raise ForceKeepMismatch(f"layer {self.layer_idx}: kept positions that are not in the cache")
            return False
        sel = torch.searchsorted(all_pos.long().contiguous(), keep_old.contiguous()).clamp_(max=n_cand - 1)
        if not torch.equal(all_pos.gather(2, sel).long(), keep_old):
            raise ForceKeepMismatch(f"layer {self.layer_idx}: kept positions that are not in the cache "
                                    f"(evicted before or not seen yet)")
        if n_old == 0 and n_keep_old == n_prev:
            return False

        if n_old > 0:
            old_k = self.fp_k[:, :, sys_len:sys_len + n_old]
            old_v = self.fp_v[:, :, sys_len:sys_len + n_old]
            if cache.quantizer == "kivi":
                new, new_groups, new_scale, new_zero = self._forced_kivi_quantize(first, n_old, old_k, old_v)
            else:
                if cache.needs_key_stats and self.k_mean is None:
                    self._fix_key_stats(old_k)
                new = self._quantize(old_k, old_v)
                self._quantize_system()
        prev = (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero)
        per_token = (0, 3, 4, 5) if cache.quantizer == "kivi" else range(6)
        merged = list(prev)
        for i in per_token:
            if n_old > 0:
                merged[i] = new[i] if n_prev == 0 else torch.cat([prev[i], new[i]], dim=2)
            merged[i] = merged[i].gather(2, sel.unsqueeze(-1).expand(-1, -1, -1, merged[i].shape[-1]))
        if cache.quantizer == "kivi":
            gs = cache.group_size
            all_groups, k_scale, k_zero = self.k_groups, self.k_scale, self.k_zero
            if n_old > 0:
                if all_groups is not None and all_groups.numel() and int(all_groups[-1]) == int(new_groups[0]):
                    # The straddling group already has stored tokens: its row is already there
                    new_groups, new_scale, new_zero = new_groups[1:], new_scale[:, :, 1:], new_zero[:, :, 1:]
                if all_groups is None:
                    all_groups, k_scale, k_zero = new_groups, new_scale, new_zero
                else:
                    all_groups = torch.cat([all_groups, new_groups])
                    k_scale, k_zero = torch.cat([k_scale, new_scale], dim=2), torch.cat([k_zero, new_zero], dim=2)
            rows = torch.searchsorted(all_groups.long(), (all_pos.gather(2, sel).long() - sys_len) // gs)
            live = torch.zeros(all_groups.numel(), dtype=torch.bool, device=device)
            live[rows.flatten()] = True
            live = live.nonzero().squeeze(1)
            merged[1], merged[2] = k_scale[:, :, live].contiguous(), k_zero[:, :, live].contiguous()
            self.k_groups = all_groups[live].contiguous()
        (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero) = merged
        self.pos = all_pos.gather(2, sel).contiguous()
        self.core_mask = None

        self.fp_k = torch.cat([self.fp_k[:, :, :sys_len], self.fp_k[:, :, sys_len + n_old:]], dim=2)
        self.fp_v = torch.cat([self.fp_v[:, :, :sys_len], self.fp_v[:, :, sys_len + n_old:]], dim=2)
        return True

    def _forced_kivi_quantize(self, first: int, n_old: int, old_k, old_v):
        """
        compress_forced, "kivi": codes of the old tokens at positions [first, first + n_old) (k_codes, None, None,
        v_codes, v_scale, v_zero) and the key groups they touch: ids [G] and scale / zero [1, H, G, D]. Updates
        kivi_pending (the group straddling first + n_old, if any).
        """
        cache = self.cache
        sys_len, gs, bits = cache.sys_len, cache.group_size, cache.bits
        g_lo = (first - sys_len) // gs
        g_hi = (first + n_old - 1 - sys_len) // gs
        scales, zeros = [], []
        g_new = g_lo
        if (first - sys_len) % gs:
            if self.kivi_pending != g_lo:
                raise RuntimeError(f"layer {self.layer_idx}: key group {g_lo} starts before the FP16 tokens but has "
                                   f"no pending scale / zero")
            scales.append(self.kivi_pending_scale)
            zeros.append(self.kivi_pending_zero)
            g_new = g_lo + 1
        if g_new <= g_hi:
            start, end = sys_len + g_new * gs, sys_len + (g_hi + 1) * gs
            if end > self.seen:
                raise ForceKeepMismatch(
                    f"layer {self.layer_idx}: key group {g_hi} ends at position {end}, past the {self.seen} tokens "
                    f"seen: the recent FP16 frames must cover a key group (kivi_residual >= kivi_group_size)")
            off = sys_len + start - first  # index of position `start` in fp_k
            _, s, z = kivi_quantize_keys(self.fp_k[:, :, off:off + end - start], bits, gs)
            scales.append(s)
            zeros.append(z)
        scale, zero = torch.cat(scales, dim=2), torch.cat(zeros, dim=2)  # groups g_lo .. g_hi
        rel = torch.arange(first, first + n_old, device=old_k.device) - sys_len
        row = (rel // gs - g_lo).view(1, 1, -1, 1).expand(1, scale.shape[1], -1, scale.shape[3])
        k_codes = kivi_key_codes(old_k, scale.gather(2, row), zero.gather(2, row), bits)
        v_codes, v_scale, v_zero = quantize_groups(old_v, bits, gs)
        if (first + n_old - sys_len) % gs:
            self.kivi_pending = g_hi
            self.kivi_pending_scale, self.kivi_pending_zero = scale[:, :, -1:].clone(), zero[:, :, -1:].clone()
        else:
            self.kivi_pending = None
            self.kivi_pending_scale = self.kivi_pending_zero = None
        groups = torch.arange(g_lo, g_hi + 1, device=old_k.device, dtype=KIVI_GROUP_ID_DTYPE)
        return (k_codes, None, None, v_codes, v_scale, v_zero), groups, scale, zero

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
        def select(keep, m=method, old_k=old_k, old_v=old_v, recent_k=recent_k):
            self.last_core = None
            if keep == 0:
                return all_pos.new_zeros(1, H, 0, dtype=torch.long)
            # Pooling context: the FP16 tokens after the candidates (carry and recent frames)
            return self._select(keep, m, tar_share, old_k, old_v, all_pos, recent_k, R, T, n_context=carry + R * T)

        core = None
        self.last_score_parts = None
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
        if cache.evict_recorder is not None:
            cache.evict_recorder.record(self.layer_idx, self.global_heads(), all_pos, sel, self.last_score_parts)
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
        self.last_score_parts = None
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
        record = cache.evict_recorder is not None
        tar = torch.cat(tar, dim=2) if tar and (n_tar > 0 or record) else None
        tar_idx = tar.topk(n_tar, dim=2).indices if n_tar > 0 else None
        if record:
            self.last_score_parts = (van.clone(), tar, tar_idx)
        if n_tar > 0:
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


def parse_layer_ranges(text) -> list:
    """'14-27' / '1,3,5-7' -> sorted unique layer indices; ValueError on a bad item or a duplicate"""
    out: list = []
    for item in [t.strip() for t in str(text).split(",") if t.strip()]:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", item)
        if not m:
            raise ValueError(f"layer list items must be N or N-M, got {item!r}")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if b < a:
            raise ValueError(f"empty layer range {item!r}")
        out.extend(range(a, b + 1))
    if not out:
        raise ValueError(f"empty layer list {text!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"layer list has duplicates: {text!r}")
    return sorted(out)


def value_bits_from_layers(layers, num_layers: int, high_bits: int = 4, low_bits: int = 2) -> list:
    """value bit width per layer: high_bits on `layers`, low_bits elsewhere"""
    bad = [l for l in layers if not 0 <= l < num_layers]
    if bad:
        raise ValueError(f"layers {bad} out of range for {num_layers} layers")
    return [high_bits if l in set(layers) else low_bits for l in range(num_layers)]


def validate_quantonly_ab(sys_fp16_tokens, value_bits_per_layer, num_layers: int, bits: int, quantizer: str):
    """(sys_fp16_tokens, value_bits_per_layer as a tuple) checked for QuantizedKVCache; both None = off"""
    if sys_fp16_tokens is None and value_bits_per_layer is None:
        return None, None
    if quantizer != "oscar" or bits != 2:
        raise ValueError("sys_fp16_tokens / value_bits_per_layer need a 2-bit OSCAR cache")
    if sys_fp16_tokens is not None and (not isinstance(sys_fp16_tokens, int) or sys_fp16_tokens < 0):
        raise ValueError(f"sys_fp16_tokens must be a non-negative integer, got {sys_fp16_tokens!r}")
    if value_bits_per_layer is not None:
        value_bits_per_layer = tuple(int(b) for b in value_bits_per_layer)
        if len(value_bits_per_layer) != num_layers:
            raise ValueError(f"value_bits_per_layer needs {num_layers} entries, got {len(value_bits_per_layer)}")
        if set(value_bits_per_layer) - {2, 4}:
            raise ValueError(f"value_bits_per_layer values must be 2 or 4, got {sorted(set(value_bits_per_layer))}")
    return sys_fp16_tokens, value_bits_per_layer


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
                 kivi_group_size: int = KIVI_GROUP, sys_fp16_tokens: Optional[int] = None,
                 value_bits_per_layer: Optional[Sequence[int]] = None):
        """
        sys_fp16_tokens, value_bits_per_layer: the quantization-only ablations of the module docstring ("oscar",
            bits 2 only); None keeps the behavior unchanged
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
        assert bits in (2, 4, 8), f"kv bits must be 2, 4 or 8, got {bits}"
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
        self.evict_recorder = None  # EvictionRecorder (scripts/calibration/headmix_sensitivity.py --dump_evict_scores)
        self.sys_fp16_tokens, self.value_bits_per_layer = validate_quantonly_ab(
            sys_fp16_tokens, value_bits_per_layer, num_layers, bits, quantizer)
        self.value_group_size = kivi_group_size  # KIVI INT4 values of value_bits_per_layer
        if self.value_bits_per_layer is not None:
            assert head_dim % kivi_group_size == 0, f"head_dim {head_dim} must be a multiple of {kivi_group_size}"
        self.layers = [QuantKVLayer(self, i) for i in range(num_layers)]

    def set_evict_recorder(self, recorder: Optional["EvictionRecorder"]):
        self.evict_recorder = recorder

    def value_bits(self, layer_idx: int) -> int:
        """Bit width of layer layer_idx's stored values (self.bits unless value_bits_per_layer says otherwise)"""
        return self.bits if self.value_bits_per_layer is None else self.value_bits_per_layer[layer_idx]

    def layer_quant_token_bytes(self, layer_idx: int) -> int:
        """Bytes one INT token takes in one KV head of layer layer_idx (K and V codes, stats, position)"""
        vb = self.value_bits(layer_idx)
        if vb == self.bits:
            return self.quant_token_bytes
        D = self.head_dim
        k_bytes = D * self.bits // 8 + 2 * torch.finfo(OSCAR_STAT_DTYPE).bits // 8
        v_bytes = D * vb // 8 + (D // self.value_group_size) * 2 * torch.finfo(STAT_DTYPE).bits // 8
        return k_bytes + v_bytes + torch.iinfo(POS_DTYPE).bits // 8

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
        if self.evict_recorder is not None:
            self.evict_recorder.begin_step()
        if self.quantizer == "kivi":
            # Every layer's FP16 part must fit before any layer compresses: an infeasible target raises ValueError
            # with the cache unchanged
            for layer in self.layers:
                layer.kivi_plan(per_layer, token_per_frame, recent_frames)
        done = [layer.compress(per_layer, token_per_frame, recent_frames, method, tar_share)
                for layer in self.layers]
        return any(done)

    def compress_forced(self, keep_pos, token_per_frame: int, recent_frames: int) -> bool:
        """QuantKVLayer.compress_forced of every layer; keep_pos: per layer [H, n] global positions to keep"""
        if len(keep_pos) != len(self.layers):
            raise ForceKeepMismatch(f"kept positions for {len(keep_pos)} layers, the cache has {len(self.layers)}")
        done = [layer.compress_forced(pos, token_per_frame, recent_frames) for layer, pos in zip(self.layers, keep_pos)]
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
        """Global positions of the kept tokens per layer, on the CPU (for scripts/analysis/kv_coverage.py)"""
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
        if self.sys_fp16_tokens is not None:
            stats.update(sys_fp16_tokens=self.sys_fp16_tokens,
                         sys_quant_tokens=max(l.sys_quantized for l in self.layers))
        if self.value_bits_per_layer is not None:
            stats.update(value_bits_per_layer=list(self.value_bits_per_layer))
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
# Head-wise mixed precision (--kv_bits mixed --head_bits): KIVI INT4 and OSCAR INT2 KV heads in one cache
# ---------------------------------------------------------------------------

HEAD_BITS_QUANTIZER = {4: "kivi", 2: "oscar"}  # bit width of a KV head -> its INT format
HEADMIX_QUANTIZER = "kivi+oscar"  # kv_quantizer label of a head-wise mixed cache
# --mixed_2bit_quantizer kivi (layer-wise mixed precision, docs/layermix.md): 2-bit heads in KIVI format too
MIXED_KIVI_QUANTIZER = "kivi-mixed"  # kv_quantizer label of a mixed cache whose 4- and 2-bit heads are all KIVI
MIXED_2BIT_QUANTIZERS = ("oscar", "kivi")


def mixed_bit_quantizer(two_bit: str = "oscar") -> dict:
    """bit width -> INT format of a mixed cache: 4-bit heads KIVI, 2-bit heads `two_bit` (oscar or kivi)"""
    if two_bit not in MIXED_2BIT_QUANTIZERS:
        raise ValueError(f"mixed_2bit_quantizer must be one of {', '.join(MIXED_2BIT_QUANTIZERS)}, got {two_bit}")
    return {4: "kivi", 2: two_bit}


def mixed_quantizer_label(two_bit: str = "oscar") -> str:
    """kv_quantizer label of a mixed cache: kivi+oscar (head-wise default) or kivi-mixed (all KIVI)"""
    mixed_bit_quantizer(two_bit)
    return HEADMIX_QUANTIZER if two_bit == "oscar" else MIXED_KIVI_QUANTIZER


def validate_head_bits(raw, num_layers: int, num_kv_heads: int, source: str = "head_bits") -> torch.Tensor:
    """[num_layers][num_kv_heads] bits in {4, 2} (nested list, array or tensor) -> int64 tensor; ValueError otherwise"""
    expect = f"a [{num_layers}][{num_kv_heads}] matrix of 4 / 2 bits per KV head"
    try:
        bits = torch.as_tensor(raw)
    except (TypeError, ValueError, RuntimeError) as e:
        raise ValueError(f"{source}: head_bits must be {expect} ({e})") from None
    if bits.dtype == torch.bool or bits.is_complex():
        raise ValueError(f"{source}: head_bits must be {expect}, got dtype {bits.dtype}")
    if tuple(bits.shape) != (num_layers, num_kv_heads):
        raise ValueError(f"{source}: head_bits must be {expect}, got shape {list(bits.shape)}")
    if bits.is_floating_point() and not bool((bits == bits.round()).all()):
        raise ValueError(f"{source}: head_bits must be integers, got {bits.unique().tolist()}")
    bits = bits.to(torch.int64)
    bad = sorted(set(bits.unique().tolist()) - set(HEAD_BITS_QUANTIZER))
    if bad:
        raise ValueError(f"{source}: head_bits values must be 4 (KIVI) or 2 (OSCAR), got {bad}")
    return bits


def load_head_bits(path: str, num_layers: int, num_kv_heads: int) -> torch.Tensor:
    """
    head_bits from a .json file (a nested list, or an object with a "head_bits" nested list and any metadata, as
    written by scripts/calibration/headmix_assign.py) or a .npy file -> validated [num_layers, num_kv_heads] int64 tensor
    """
    if path.endswith(".npy"):
        import numpy as np
        raw = np.load(path, allow_pickle=False)
    elif path.endswith(".json"):
        with open(path) as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if "head_bits" not in raw:
                raise ValueError(f"{path}: a JSON object needs a 'head_bits' key")
            raw = raw["head_bits"]
    else:
        raise ValueError(f"head_bits file must be .json or .npy, got {path}")
    return validate_head_bits(raw, num_layers, num_kv_heads, source=path)


def validate_layer_bits(raw, num_layers: int, source: str = "layer_bits") -> torch.Tensor:
    """[num_layers] bits in {4, 2} (list, array or tensor) -> int64 tensor; ValueError otherwise"""
    expect = f"a list of {num_layers} bit widths (4 / 2), one per decoder layer"
    try:
        bits = torch.as_tensor(raw)
    except (TypeError, ValueError, RuntimeError) as e:
        raise ValueError(f"{source}: layer_bits must be {expect} ({e})") from None
    if bits.dtype == torch.bool or bits.is_complex() or tuple(bits.shape) != (num_layers,):
        raise ValueError(f"{source}: layer_bits must be {expect}, got shape {list(bits.shape)} dtype {bits.dtype}")
    if bits.is_floating_point() and not bool((bits == bits.round()).all()):
        raise ValueError(f"{source}: layer_bits must be integers, got {bits.unique().tolist()}")
    bits = bits.to(torch.int64)
    bad = sorted(set(bits.unique().tolist()) - set(HEAD_BITS_QUANTIZER))
    if bad:
        raise ValueError(f"{source}: layer_bits values must be 4 or 2, got {bad}")
    return bits


def parse_layer_list(text) -> list:
    """'1,2,3' / [1, 2, 3] -> sorted unique layer indices; ValueError on a non-integer or a duplicate"""
    items = [t.strip() for t in text.split(",") if t.strip()] if isinstance(text, str) else list(text)
    try:
        layers = [int(t) for t in items]
    except (TypeError, ValueError):
        raise ValueError(f"layer list must be integers, got {text!r}") from None
    if len(set(layers)) != len(layers):
        raise ValueError(f"layer list has duplicates: {text!r}")
    return sorted(layers)


def layer_bits_from_high_layers(high_layers, num_layers: int, high_bits: int = 4, low_bits: int = 2,
                                source: str = "high_bit_layers") -> torch.Tensor:
    """high_bits on the listed layers, low_bits on every other layer -> validated [num_layers] tensor"""
    layers = parse_layer_list(high_layers)
    out = [i for i in layers if not 0 <= i < num_layers]
    if out:
        raise ValueError(f"{source}: layers {out} out of range 0..{num_layers - 1}")
    raw = [high_bits if i in set(layers) else low_bits for i in range(num_layers)]
    return validate_layer_bits(raw, num_layers, source=source)


def layer_bits_spec_to_tensor(raw, num_layers: int, source: str = "layer_bits") -> torch.Tensor:
    """
    A layer-bit spec -> validated [num_layers] tensor. Spec: a list of num_layers bits, {"layer_bits": [...]} or
    {"high_bit_layers": [...] or "1,2,..", "high_bits": 4, "low_bits": 2}, or both (they must agree); other keys
    are metadata and ignored
    """
    if isinstance(raw, dict):
        if "layer_bits" in raw:
            bits = validate_layer_bits(raw["layer_bits"], num_layers, source=source)
            if "high_bit_layers" in raw:  # both (configs/layermix/*.json): they must agree
                other = layer_bits_from_high_layers(raw["high_bit_layers"], num_layers, int(raw.get("high_bits", 4)),
                                                    int(raw.get("low_bits", 2)), source=source)
                if not torch.equal(bits, other):
                    raise ValueError(f"{source}: layer_bits and high_bit_layers disagree")
            return bits
        if "high_bit_layers" in raw:
            return layer_bits_from_high_layers(raw["high_bit_layers"], num_layers, int(raw.get("high_bits", 4)),
                                               int(raw.get("low_bits", 2)), source=source)
        raise ValueError(f"{source}: a layer-bit object needs a 'layer_bits' or 'high_bit_layers' key")
    return validate_layer_bits(raw, num_layers, source=source)


def load_layer_bits(path: str, num_layers: int) -> torch.Tensor:
    """layer_bits from a .json file (see layer_bits_spec_to_tensor) -> validated [num_layers] int64 tensor"""
    if not path.endswith(".json"):
        raise ValueError(f"layer_bits file must be .json, got {path}")
    with open(path) as f:
        raw = json.load(f)
    return layer_bits_spec_to_tensor(raw, num_layers, source=path)


def layer_bits_to_head_bits(layer_bits: torch.Tensor, num_kv_heads: int) -> torch.Tensor:
    """[num_layers] -> [num_layers, num_kv_heads]: every KV head of a layer gets the layer's bit width"""
    return layer_bits.view(-1, 1).expand(-1, num_kv_heads).clone()


def effective_kv_bits(kv_bytes: int, stored_tokens: int, head_dim: int) -> Optional[float]:
    """
    Byte-weighted bits per stored K or V element: every stored byte (codes, scales, zeros, key means / stds, KIVI key
    group ids, positions, the FP16 system and recent tokens) over the K and V elements of the stored tokens
    (stored_tokens = tokens summed over layers and KV heads). FP16 storage gives 16
    """
    return 8 * kv_bytes / (2 * head_dim * stored_tokens) if stored_tokens else None


def head_bits_summary(bits: torch.Tensor) -> dict:
    """avg_kv_bits (mean over all KV heads) and the number of 4-bit / 2-bit heads"""
    return {"avg_kv_bits": float(bits.double().mean()), "n_heads_4bit": int((bits == 4).sum()),
            "n_heads_2bit": int((bits == 2).sum())}


class MixedKVLayer:
    """
    A decoder layer of HeadMixKVCache whose KV heads have different bit widths. Each bit width is a group: a
    QuantKVLayer holding the group's heads (in head order) in its own INT format, with its own share of the layer's
    byte budget (target x heads in the group / KV heads) and its own token selection, exactly as a uniform cache of
    that format with fewer heads. Attention runs per group with the query heads of the group's KV heads (GQA) and
    the outputs are put back in head order.
    """

    def __init__(self, layer_idx: int, num_kv_heads: int, groups):
        """groups: [(bits, head ids [h] long, QuantKVLayer)], disjoint head ids covering 0 .. num_kv_heads - 1"""
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.groups = groups
        for _, heads, layer in groups:
            layer.head_ids = heads
        self._index = {}  # (device, n_rep) -> per group (KV head ids, query head ids) on that device

    def _indices(self, device, n_rep: int):
        """KV and query head indices of each group on `device`, uploaded once (not per decode step)"""
        key = (device, n_rep)
        if key not in self._index:
            self._index[key] = [(heads.to(device), (heads.view(-1, 1) * n_rep + torch.arange(n_rep)).flatten().to(
                device)) for _, heads, _ in self.groups]
        return self._index[key]

    @property
    def seen(self) -> int:
        return self.groups[0][2].seen

    def seq_length(self) -> int:
        return max(layer.num_fp() + layer.num_quant() for _, _, layer in self.groups)

    def nbytes(self) -> int:
        return sum(layer.nbytes() for _, _, layer in self.groups)

    def append(self, key_states, value_states):
        for (_, _, layer), (idx, _) in zip(self.groups, self._indices(key_states.device, 1)):
            layer.append(key_states.index_select(1, idx), value_states.index_select(1, idx))

    def attend(self, query, scaling: float):
        """query [1, Hq, Sq, D] -> [1, Sq, Hq, D]; query head i belongs to KV head i // (Hq / num_kv_heads)"""
        n_rep = query.shape[1] // self.num_kv_heads
        out = query.new_empty(query.shape[0], query.shape[2], query.shape[1], query.shape[3])
        for (_, _, layer), (_, q_idx) in zip(self.groups, self._indices(query.device, n_rep)):
            out[:, :, q_idx] = layer.attend(query.index_select(1, q_idx), scaling)
        return out

    def last_query_logits(self, query, scaling: float):
        """QuantKVLayer.last_query_logits per head group: [(query head ids, logits [group query heads, N_g])]; the
        groups may hold different numbers of keys"""
        n_rep = query.shape[1] // self.num_kv_heads
        return [(q_idx, layer.last_query_logits(query.index_select(1, q_idx), scaling))
                for (_, _, layer), (_, q_idx) in zip(self.groups, self._indices(query.device, n_rep))]

    def group_targets(self, target_bytes: int):
        """Byte target of each group: its heads' share of the layer's target"""
        return [target_bytes * len(heads) // self.num_kv_heads for _, heads, _ in self.groups]

    def kivi_plan(self, target_bytes: int, token_per_frame: int, recent_frames: int):
        """Raises ValueError (like QuantKVLayer.kivi_plan) if a KIVI group's FP16 part exceeds its share"""
        for (_, _, layer), target in zip(self.groups, self.group_targets(target_bytes)):
            if layer.cache.quantizer == "kivi":
                layer.kivi_plan(target, token_per_frame, recent_frames)

    def kept_positions(self) -> torch.Tensor:
        """
        Global positions [num_kv_heads, n] of the kept vision tokens (stored and FP16), sorted per head, in head
        order (QuantKVLayer.kept_positions of each group). ForceKeepMismatch if the groups keep different counts
        """
        parts = [(heads, layer.kept_positions()) for _, heads, layer in self.groups]
        counts = sorted({p.shape[1] for _, p in parts})
        if len(counts) != 1:
            raise ForceKeepMismatch(f"layer {self.layer_idx}: the head groups keep {counts} vision tokens")
        out = parts[0][1].new_empty(self.num_kv_heads, counts[0])
        for heads, pos in parts:
            out[heads.to(out.device)] = pos
        return out

    def compress_forced(self, keep_pos: torch.Tensor, token_per_frame: int, recent_frames: int) -> bool:
        """
        --force_keep_indices_from: QuantKVLayer.compress_forced of each group with its heads' rows of keep_pos
        [num_kv_heads, n]. Every group keeps its own format's recent FP16 frames (KIVI: raised to cover its
        residual), exactly as a uniform cache of that format would
        """
        keep_pos = keep_pos.long()
        if keep_pos.dim() != 2 or keep_pos.shape[0] != self.num_kv_heads:
            raise ForceKeepMismatch(f"layer {self.layer_idx}: kept positions {tuple(keep_pos.shape)} for "
                                    f"{self.num_kv_heads} heads")
        done = [layer.compress_forced(keep_pos[heads.to(keep_pos.device)], token_per_frame, recent_frames)
                for _, heads, layer in self.groups]
        return any(done)

    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str, tar_share) -> bool:
        """QuantKVLayer.compress per group with its byte share; tar_share: float or f(recent FP16 frames)"""
        done = []
        for (_, _, layer), target in zip(self.groups, self.group_targets(target_bytes)):
            share = tar_share(layer.cache.fp16_recent_frames(token_per_frame, recent_frames)) if callable(
                tar_share) else tar_share
            done.append(layer.compress(target, token_per_frame, recent_frames, method, share))
        return any(done)


class HeadMixKVCache:
    """
    INT KV cache with a bit width per KV head (--kv_bits mixed --head_bits): 4-bit heads in KIVI format (keys per
    channel over groups of kivi_group_size tokens, values per token), 2-bit heads in OSCAR format (rotation + clip,
    keys centered). Everything else (recent FP16 frames, byte budgets, InfiniPot-V TaR + VaN selection, adaptive
    pooling, tiled attention) is QuantizedKVCache's.

    Storage is real: one QuantizedKVCache per (bit width, heads per group) holds the packed codes. A layer whose heads
    all have one bit width is that format's QuantKVLayer, unchanged (all-4 / all-2 head_bits give exactly the
    uniform caches); a layer with both is a MixedKVLayer of two groups. The cache's byte target is split evenly
    over the layers as in QuantizedKVCache, and within a mixed layer over the groups by head count, so a 2-bit
    head keeps about as many tokens as in a uniform 2-bit cache.
    """

    is_compileable = False

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, head_bits, sys_len: int,
                 oscar_rot_k: Optional[torch.Tensor] = None, oscar_rot_v: Optional[torch.Tensor] = None,
                 two_bit_quantizer: str = "oscar", **kwargs):
        """
        head_bits: [num_layers, num_kv_heads] in {4, 2}. oscar_rot_k / oscar_rot_v: OSCAR rotations, needed if any
        head is 2-bit. kwargs: the other QuantizedKVCache options (kivi_group_size, kivi_residual for the KIVI heads;
        oscar_clip_k / _v, oscar_center_keys for the OSCAR heads; the rest for both). quantizer / bits are fixed by
        head_bits. two_bit_quantizer: INT format of the 2-bit heads, "oscar" (default) or "kivi" (then every head is
        KIVI and no rotations are needed; layer-wise mixed precision, docs/layermix.md).
        """
        for name in ("quantizer", "bits"):
            if name in kwargs:
                raise ValueError(f"HeadMixKVCache: {name} is fixed per head by head_bits")
        bits = validate_head_bits(head_bits, num_layers, num_kv_heads)
        self.bit_quantizer = mixed_bit_quantizer(two_bit_quantizer)
        self.quantizer_label = mixed_quantizer_label(two_bit_quantizer)
        if (two_bit_quantizer == "oscar" and bool((bits == 2).any())
                and (oscar_rot_k is None or oscar_rot_v is None)):
            raise ValueError("2-bit heads use OSCAR: HeadMixKVCache needs oscar_rot_k and oscar_rot_v")
        self.head_bits = bits
        self.num_kv_heads, self.head_dim, self.sys_len = num_kv_heads, head_dim, sys_len
        self.evict_recorder = None
        self.group_caches = {}  # (bits, heads per group) -> QuantizedKVCache; holds the layers' storage

        def group_cache(b: int, n_heads: int) -> QuantizedKVCache:
            if (b, n_heads) not in self.group_caches:
                quantizer = self.bit_quantizer[b]
                rot = {"oscar_rot_k": oscar_rot_k, "oscar_rot_v": oscar_rot_v} if quantizer == "oscar" else {}
                self.group_caches[(b, n_heads)] = QuantizedKVCache(num_layers, n_heads, head_dim, b, sys_len,
                                                                   quantizer=quantizer, **rot, **kwargs)
            return self.group_caches[(b, n_heads)]

        self.layers = []
        for l in range(num_layers):
            row = bits[l]
            present = sorted(set(row.tolist()), reverse=True)  # 4-bit group first
            if len(present) == 1:
                self.layers.append(group_cache(present[0], num_kv_heads).layers[l])
                continue
            groups = []
            for b in present:
                heads = (row == b).nonzero().flatten()
                groups.append((b, heads, group_cache(b, heads.numel()).layers[l]))
            self.layers.append(MixedKVLayer(l, num_kv_heads, groups))

    # -- QuantizedKVCache interface ------------------------------------------------------------------------------
    @property
    def frame_grid(self):
        return next(iter(self.group_caches.values())).frame_grid

    @frame_grid.setter
    def frame_grid(self, grid):
        for cache in self.group_caches.values():
            cache.frame_grid = grid

    @property
    def fp16_token_bytes(self) -> int:
        fp_elem_bytes = next(iter(self.group_caches.values())).fp_elem_bytes
        return len(self.layers) * 2 * self.num_kv_heads * self.head_dim * fp_elem_bytes

    def fp16_recent_frames(self, token_per_frame: int, recent_frames: int) -> int:
        """Most recent frames any head keeps FP16 (KIVI heads: at least their residual)"""
        return max(c.fp16_recent_frames(token_per_frame, recent_frames) for c in self.group_caches.values())

    def set_evict_recorder(self, recorder: Optional["EvictionRecorder"]):
        self.evict_recorder = recorder
        for cache in self.group_caches.values():
            cache.set_evict_recorder(recorder)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.append(key_states, value_states)
        return layer, layer

    def get_seq_length(self, layer_idx: int = 0) -> int:
        layer = self.layers[layer_idx]
        if isinstance(layer, MixedKVLayer):
            return layer.seq_length()
        return layer.num_fp() + layer.num_quant()

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str = "infinipot-v",
                 tar_share=0.25) -> bool:
        """
        QuantizedKVCache.compress with a bit width per head. tar_share: a float, or f(recent FP16 frames) -> float
        so that KIVI and OSCAR groups get the share of their own recent FP16 frames (they differ only if KIVI's
        residual raises KIVI's)
        """
        per_layer = target_bytes // len(self.layers)
        if self.evict_recorder is not None:
            self.evict_recorder.begin_step()
        # Every KIVI part's FP16 tokens must fit before any layer compresses (ValueError, cache unchanged)
        for layer in self.layers:
            if isinstance(layer, MixedKVLayer) or layer.cache.quantizer == "kivi":
                layer.kivi_plan(per_layer, token_per_frame, recent_frames)
        done = []
        for layer in self.layers:
            if isinstance(layer, MixedKVLayer):
                done.append(layer.compress(per_layer, token_per_frame, recent_frames, method, tar_share))
                continue
            share = tar_share(layer.cache.fp16_recent_frames(token_per_frame, recent_frames)) if callable(
                tar_share) else tar_share
            done.append(layer.compress(per_layer, token_per_frame, recent_frames, method, share))
        return any(done)

    def compress_forced(self, keep_pos, token_per_frame: int, recent_frames: int) -> bool:
        """
        --force_keep_indices_from with a bit width per head: keep_pos per layer [num_kv_heads, n] global positions.
        A layer whose heads all have one bit width is that format's QuantKVLayer.compress_forced, unchanged (so
        all-4 / all-2 give exactly the uniform KIVI / OSCAR replay); a mixed layer runs it per head group
        (MixedKVLayer.compress_forced). Same ForceKeepMismatch checks as QuantizedKVCache.compress_forced
        """
        if len(keep_pos) != len(self.layers):
            raise ForceKeepMismatch(f"kept positions for {len(keep_pos)} layers, the cache has {len(self.layers)}")
        done = [layer.compress_forced(pos, token_per_frame, recent_frames) for layer, pos in zip(self.layers, keep_pos)]
        return any(done)

    def fill_recent_frames(self, *args, **kwargs):
        raise NotImplementedError("equal_bytes is not supported with head-wise mixed precision")

    def positions(self):
        raise NotImplementedError("dump_positions is not supported with head-wise mixed precision")

    def head_groups(self, layer_idx: int):
        """[(bits, head ids, QuantKVLayer)] of a layer; one entry if all its heads have one bit width"""
        layer = self.layers[layer_idx]
        if isinstance(layer, MixedKVLayer):
            return layer.groups
        return [(layer.cache.bits, torch.arange(self.num_kv_heads), layer)]

    def stats(self) -> dict:
        """
        QuantizedKVCache.stats fields as means over all KV heads of all layers (heads keep different token counts),
        the same per bit width, and the retained vision tokens of every KV head [layers][kv heads]
        """
        L, H = len(self.layers), self.num_kv_heads
        n_fp, n_quant = torch.zeros(L, H, dtype=torch.long), torch.zeros(L, H, dtype=torch.long)
        group_bytes = {b: 0 for b in HEAD_BITS_QUANTIZER}
        key_groups = 0
        for l in range(L):
            for b, heads, layer in self.head_groups(l):
                n_fp[l, heads], n_quant[l, heads] = layer.num_fp(), layer.num_quant()
                group_bytes[b] += layer.nbytes()
                if layer.k_groups is not None:
                    key_groups += layer.k_groups.numel()
        n_sys = n_fp.clamp(max=self.sys_len)
        vis = n_fp - n_sys + n_quant
        stored = n_fp + n_quant
        stats = {
            "kv_bits": "mixed",
            "kv_quantizer": self.quantizer_label,
            **head_bits_summary(self.head_bits),
            "system_tokens": int(n_sys[0, 0]),
            "fp16_tokens": float(n_fp.double().mean()),
            "quant_tokens_per_head": float(n_quant.double().mean()),
            "retained_tokens_per_head": float((n_fp + n_quant).double().mean()),
            "retained_vision_tokens_per_head": float(vis.double().mean()),
            "kv_bytes": self.nbytes(),
            "effective_kv_bits": effective_kv_bits(self.nbytes(), int(stored.sum()), self.head_dim),
            "kivi_key_groups_total": key_groups,
            "retained_vision_tokens_per_kv_head": vis.tolist(),
        }
        for b in sorted(HEAD_BITS_QUANTIZER, reverse=True):
            mask = self.head_bits == b
            stats[f"retained_vision_tokens_per_head_{b}bit"] = float(vis[mask].double().mean()) if mask.any() else None
            stats[f"quant_tokens_per_head_{b}bit"] = float(n_quant[mask].double().mean()) if mask.any() else None
            stats[f"kv_bytes_{b}bit"] = group_bytes[b]
            stats[f"effective_kv_bits_{b}bit"] = effective_kv_bits(group_bytes[b], int(stored[mask].sum()),
                                                                    self.head_dim)
        return stats


class EvictionRecorder:
    """
    Per-token record of the InfiniPot-V eviction decisions of an INT KV cache (QuantizedKVCache or HeadMixKVCache)
    over one video's prefill, for every layer and KV head (scripts/calibration/headmix_sensitivity.py --dump_evict_scores):

    - score / van / tar / tar_pick / score_step: at the last compression step that ranked the token (the one that
      evicted it, or the last one before the end if it is kept): its ranking score (pooled VaN, +inf if TaR picked
      it), the pooled VaN, the TaR score (-cos to the recent frames' mean key at its patch), whether TaR picked it,
      and that step. NaN / -1 if no step ranked it (every candidate fit, or it was never a candidate).
    - evict_step: the step that evicted it, -1 if it is in the cache at the end (kept).
    - cand_count / kept_count [steps, layers, kv heads]: candidates and kept candidates of each step.
    Steps count the cache's compress() calls from 0. Vision token i is global position sys_len + i.
    """

    def __init__(self, num_layers: int, num_kv_heads: int, n_vision: int, sys_len: int, token_per_frame: int,
                 frame_grid):
        L, H, N = num_layers, num_kv_heads, n_vision
        self.L, self.H, self.N = L, H, N
        self.sys_len, self.T, self.frame_grid = sys_len, token_per_frame, tuple(frame_grid)
        nan = float("nan")
        self.score = torch.full((L, H, N), nan, dtype=torch.float16)
        self.van = torch.full((L, H, N), nan, dtype=torch.float16)
        self.tar = torch.full((L, H, N), nan, dtype=torch.float16)
        self.tar_pick = torch.zeros(L, H, N, dtype=torch.bool)
        self.score_step = torch.full((L, H, N), -1, dtype=torch.int16)
        self.evict_step = torch.full((L, H, N), -1, dtype=torch.int16)
        self.step = -1
        self.cand_count, self.kept_count = [], []

    def begin_step(self):
        self.step += 1
        self.cand_count.append(torch.zeros(self.L, self.H, dtype=torch.int32))
        self.kept_count.append(torch.zeros(self.L, self.H, dtype=torch.int32))

    def record(self, layer_idx: int, heads: torch.Tensor, all_pos: torch.Tensor, sel: torch.Tensor, parts=None):
        """
        One layer (group) of a compression: all_pos [1, h, n] global positions of the candidates, sel [1, h, keep]
        the kept ones (indices into all_pos), parts: QuantKVLayer.last_score_parts if this step ranked them
        """
        step = self.step
        heads = heads.cpu().long()
        idx = all_pos[0].cpu().long() - self.sys_len  # [h, n]
        rows = heads.view(-1, 1).expand_as(idx)
        n = idx.shape[1]
        self.cand_count[step][layer_idx, heads] = n
        self.kept_count[step][layer_idx, heads] = sel.shape[2]
        kept = torch.zeros(idx.shape, dtype=torch.bool).scatter_(1, sel[0].cpu(), True)
        self.evict_step[layer_idx][rows[~kept], idx[~kept]] = step
        if parts is None:
            return
        van, tar, tar_idx = parts
        van = van[0].float().cpu()
        pick = torch.zeros(idx.shape, dtype=torch.bool)
        if tar_idx is not None:
            pick.scatter_(1, tar_idx[0].cpu(), True)
        self.van[layer_idx][rows, idx] = van.to(torch.float16)
        self.score[layer_idx][rows, idx] = van.masked_fill(pick, float("inf")).to(torch.float16)
        if tar is not None:
            self.tar[layer_idx][rows, idx] = tar[0].float().cpu().to(torch.float16)
        self.tar_pick[layer_idx][rows, idx] = pick
        self.score_step[layer_idx][rows, idx] = step

    def finalize(self, cache) -> dict:
        """numpy arrays for np.savez_compressed, checked against the tokens the cache holds at the end"""
        import numpy as np
        kept = self.evict_step < 0
        in_cache = cache_vision_mask(cache, self.N)
        i = torch.arange(self.N)
        rows, cols = self.frame_grid
        out = {
            "score": self.score, "van": self.van, "tar": self.tar, "tar_pick": self.tar_pick,
            "score_step": self.score_step, "evict_step": self.evict_step, "kept": kept,
            "frame": (i // self.T).to(torch.int16), "row": (i % self.T // cols).to(torch.int16),
            "col": (i % cols).to(torch.int16), "global_pos": (i + self.sys_len).to(torch.int32),
            "cand_count": torch.stack(self.cand_count) if self.cand_count else torch.zeros(0, self.L, self.H,
                                                                                            dtype=torch.int32),
            "kept_count": torch.stack(self.kept_count) if self.kept_count else torch.zeros(0, self.L, self.H,
                                                                                            dtype=torch.int32),
        }
        out = {k: v.numpy() for k, v in out.items()}
        out["kept_matches_cache"] = np.array(bool(torch.equal(kept, in_cache)))
        out["meta"] = np.array(json.dumps({"sys_len": self.sys_len, "token_per_frame": self.T,
                                           "frame_grid": [rows, cols], "n_vision": self.N, "num_steps": self.step + 1,
                                           "num_layers": self.L, "num_kv_heads": self.H}))
        return out


def cache_vision_mask(cache, n_vision: int) -> torch.Tensor:
    """[layers, kv heads, n_vision] bool: vision token i (global position sys_len + i) is in the cache (stored INT
    or FP16), for QuantizedKVCache or HeadMixKVCache"""
    L = len(cache.layers)
    H = cache.num_kv_heads
    mask = torch.zeros(L, H, n_vision, dtype=torch.bool)
    for l in range(L):
        groups = cache.head_groups(l) if isinstance(cache, HeadMixKVCache) else [
            (cache.bits, torch.arange(H), cache.layers[l])]
        for _, heads, layer in groups:
            fp = layer.fp_positions().cpu().long() - cache.sys_len
            fp = fp[(fp >= 0) & (fp < n_vision)]
            for j, h in enumerate(heads.tolist()):
                mask[l, h, fp] = True
                if layer.pos is not None:
                    q = layer.pos[0, j].cpu().long() - cache.sys_len
                    mask[l, h, q[(q >= 0) & (q < n_vision)]] = True
    return mask


# ---------------------------------------------------------------------------
# Hook into transformers' attention dispatch
# ---------------------------------------------------------------------------

# --attn_sparsity_dir: object with observe(layer_idx, fn, *args) (attn_sparsity.AttnSparsityRecorder) while the
# generation stage runs, else None. The attention wrapper hands it fn(*args) -> the last query position's logits
ATTN_OBSERVER = None


def set_attn_observer(observer):
    """Install (or with None remove) the ATTN_OBSERVER the attention wrapper calls for every decoder layer"""
    global ATTN_OBSERVER
    ATTN_OBSERVER = observer


def gqa_last_query_logits(q, k, scaling: float):
    """q [Hq, D] (one query position), k [H, n, D] with query head i on KV head i // (Hq / H) -> logits [Hq, n] fp32,
    without materializing the repeated keys"""
    hq, d = q.shape
    h = k.shape[0]
    out = torch.matmul(q.float().view(h, hq // h, d), k.float().transpose(1, 2)) * scaling
    return out.reshape(hq, -1)


def dense_last_query_logits(query, key, scaling: float):
    """gqa_last_query_logits of a plain (DynamicCache) attention call: query [1, Hq, Sq, D], key [1, H, Sk, D];
    the last query position sees every key (causal, no padding)"""
    return gqa_last_query_logits(query[0, :, -1], key[0], scaling)


def _wrap(original):
    def forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if isinstance(key, (QuantKVLayer, MixedKVLayer)):
            scale = module.scaling if scaling is None else scaling
            if ATTN_OBSERVER is not None:
                layer_idx = getattr(module, "layer_idx", None)
                ATTN_OBSERVER.observe(key.layer_idx if layer_idx is None else layer_idx, key.last_query_logits,
                                      query, scale)
            return key.attend(query, scale), None
        if ATTN_OBSERVER is not None and getattr(module, "layer_idx", None) is not None:
            if kwargs.get("sliding_window") is not None:
                raise NotImplementedError("attention sparsity with sliding window attention")
            ATTN_OBSERVER.observe(module.layer_idx, dense_last_query_logits, query, key,
                                  module.scaling if scaling is None else scaling)
        return original(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    forward._quant_kv_original = original
    return forward


def install_quant_attention(names=("flash_attention_2", "sdpa")):
    """
    Wrap the registered attention functions so that layers backed by QuantizedKVCache use the tiled
    mixed-precision attention. Any other call (the vision tower, DynamicCache) goes to the original function.
    While ATTN_OBSERVER is set, every decoder layer's call also reports its last query position's logits.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    for name in names:
        fn = ALL_ATTENTION_FUNCTIONS[name]
        if getattr(fn, "_quant_kv_original", None) is None:
            AttentionInterface.register(name, _wrap(fn))


def dynamic_cache_stats(past_key_values, sys_len: int) -> dict:
    """Same stats as QuantizedKVCache.stats for a DynamicCache (FP16 eviction)"""
    layers = past_key_values.layers
    n = layers[0].keys.shape[2]
    kv_bytes = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                   for l in layers)
    return {
        "kv_bits": 16,
        "system_tokens": min(sys_len, n),
        "fp16_tokens": n,
        "quant_tokens_per_head": 0,
        "retained_tokens_per_head": n,
        "retained_vision_tokens_per_head": n - min(sys_len, n),
        "kv_bytes": kv_bytes,
    }
