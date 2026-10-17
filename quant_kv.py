"""
Mixed-precision KV cache for InfiniPot-V block processing (--kv_bits 4 / 2)

Layout of each layer's cache (tokens kept in temporal order):
    [system tokens | selected past tokens (INT4/INT2) | recent frames + new block + text (FP16)]

- System tokens and the most recent `recent_frames` frames stay in FP16 (the model dtype).
- Older tokens are ranked with the InfiniPot-V TaR + VaN scores and kept, per KV head, until the byte budget is
  full. They are quantized once (asymmetric, groups of 64 values along head_dim, fp16 scale/zero) and never
  re-quantized; later compressions only keep or drop them.
- Budgets are bytes. The packed codes, scales, zero points, int32 token positions and the key channel statistics are
  all counted (`nbytes()` sums the real tensor sizes).
- Attention runs over the FP16 part with FlashAttention (causal) and over the quantized part tile by tile: each tile
  is dequantized, attended without a mask (every stored past token precedes the queries) and merged with the
  log-sum-exp of the other parts. The whole quantized past is never dequantized at once.

Two quantizers:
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

FakeQuantEviction applies either quantizer to the FP16 eviction path without changing what it keeps (equal-token
control: the same tokens as FP16 InfiniPot-V, but the older ones go through quantize -> dequantize once).
"""

import math
import weakref
from typing import Optional

import torch

try:
    from flash_attn import flash_attn_func
except Exception:  # CPU-only environments (unit tests)
    flash_attn_func = None


GROUP_SIZE = 64
FP16_BYTES = 2  # bytes per value of the "FP16" (model dtype: fp16 or bf16) part
POS_DTYPE = torch.int32
KV_BYTE_GROUPS = ("fp_residual", "codes", "scale_zero", "pos", "stats")
STAT_DTYPE = torch.float16  # scales, zero points, key channel statistics

# Efficiency profiling (qwen_inference_ovu.py --profile_eff, profile_eff.EffProfiler). While PROFILER is None the
# hooks below do nothing: no synchronization, no profiler ranges.
PROFILER = None
# Set while FlopCounterMode counts a forward: it cannot see inside FlashAttention, so the math path runs instead
FORCE_MATH_ATTENTION = False
# Query chunk of the math path (set with FORCE_MATH_ATTENTION, --profile_flops_q_chunk); None = all queries at once
MATH_Q_CHUNK = None


def profile_begin(name: str, timed: bool = True):
    """Open a profiled region (torch.profiler range, plus a synced timer if `timed`); None when profiling is off"""
    return None if PROFILER is None else PROFILER.region_begin(name, timed)


def profile_end(region):
    if region is not None:
        PROFILER.region_end(region)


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


def quant_token_bytes(head_dim: int, bits: int, group_size: int = GROUP_SIZE, stat_dtype=STAT_DTYPE) -> int:
    """Bytes one quantized token takes in one KV head: K and V codes, scales and zero points, and its position"""
    num_groups = head_dim // group_size
    codes = head_dim * bits // 8
    stats = num_groups * 2 * torch.finfo(stat_dtype).bits // 8
    return 2 * (codes + stats) + torch.iinfo(POS_DTYPE).bits // 8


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
# Attention with log-sum-exp (so partial results over disjoint key sets can be merged)
# ---------------------------------------------------------------------------

def _attention_math(q, k, v, causal: bool, scale: float, q_chunk: Optional[int] = None):
    """
    Reference attention. q [B, Sq, Hq, D], k/v [B, Sk, Hk, D] -> out [B, Sq, Hq, D] fp32, lse [B, Hq, Sq] fp32

    q_chunk: queries per step (None: all at once). Every chunk sees all Sk keys (masked when causal), so the matmuls,
    and the FLOPs FlopCounterMode counts, do not depend on it; only the fp32 [B, Hq, q_chunk, Sk] scores shrink.
    """
    groups = q.shape[2] // k.shape[2]
    sq, sk = q.shape[1], k.shape[1]
    kh = k.transpose(1, 2).float().repeat_interleave(groups, dim=1)
    vh = v.transpose(1, 2).float().repeat_interleave(groups, dim=1)
    step = q_chunk or max(sq, 1)
    outs, lses = [], []
    for a in range(0, sq, step):
        b = min(sq, a + step)
        scores = torch.matmul(q[:, a:b].transpose(1, 2).float(), kh.transpose(-1, -2)).mul_(scale)
        if causal:
            # Bottom-right aligned like FlashAttention: query i sees keys j <= i + (Sk - Sq)
            rows = torch.arange(a, b, device=q.device).unsqueeze(1)
            scores.masked_fill_(torch.arange(sk, device=q.device) > rows + (sk - sq), float("-inf"))
        lses.append(torch.logsumexp(scores, dim=-1))
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), vh).transpose(1, 2))
        del scores
    if len(outs) == 1:
        return outs[0], lses[0]
    return torch.cat(outs, dim=1), torch.cat(lses, dim=-1)


def attention_with_lse(q, k, v, causal: bool, scale: float, use_flash: Optional[bool] = None):
    """Attention returning (out [B, Sq, Hq, D], lse [B, Hq, Sq] fp32); FlashAttention on CUDA, math otherwise"""
    if use_flash is None:
        use_flash = flash_attn_func is not None and q.is_cuda
    if use_flash and not FORCE_MATH_ATTENTION:
        res = flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=causal, return_attn_probs=True)
        return res[0], res[1]
    return _attention_math(q, k, v, causal, scale, MATH_Q_CHUNK)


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
        # Per-channel key statistics fixed at the first compression; keys are quantized as (k - mean) / std
        self.k_mean = self.k_std = None

    # -- sizes --------------------------------------------------------------
    def num_fp(self) -> int:
        return 0 if self.fp_k is None else self.fp_k.shape[2]

    def num_quant(self) -> int:
        return 0 if self.pos is None else self.pos.shape[2]

    def _named_tensors(self):
        """(byte group, tensor) for everything the layer stores"""
        return [("fp_residual", self.fp_k), ("fp_residual", self.fp_v),
                ("codes", self.k_codes), ("scale_zero", self.k_scale), ("scale_zero", self.k_zero),
                ("codes", self.v_codes), ("scale_zero", self.v_scale), ("scale_zero", self.v_zero),
                ("pos", self.pos), ("stats", self.k_mean), ("stats", self.k_std)]

    def _tensors(self):
        return [t for _, t in self._named_tensors()]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._tensors() if t is not None)

    def nbytes_breakdown(self) -> dict:
        """nbytes() split into fp_residual / codes / scale_zero / pos / stats"""
        out = dict.fromkeys(KV_BYTE_GROUPS, 0)
        for group, t in self._named_tensors():
            if t is not None:
                out[group] += t.numel() * t.element_size()
        return out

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
        region = profile_begin("dequant", timed=False)
        stored = (self.k_codes, self.k_scale, self.k_zero, self.v_codes, self.v_scale, self.v_zero)
        k, v = self._dequant(*(t[:, :, start:end] for t in stored), dtype)
        profile_end(region)
        return k, v

    def _quantize(self, k, v):
        cache = self.cache
        bits, gs = cache.bits, cache.group_size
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
        kf = k.float()
        mean = kf.mean(dim=2, keepdim=True)
        if not self.cache.key_channel_norm:  # "oscar" key centering
            self.k_mean = mean.to(STAT_DTYPE)
            return
        std = kf.std(dim=2, keepdim=True)
        # A channel that barely varied so far must not blow up later tokens
        std = torch.maximum(std, 0.1 * std.median(dim=-1, keepdim=True).values).clamp_min(1e-4)
        self.k_mean, self.k_std = mean.to(STAT_DTYPE), std.to(STAT_DTYPE)

    def roundtrip(self, k, v):
        """quantize -> dequantize without storing (FakeQuantEviction); k, v [1, H, n, D] -> same shape and dtype"""
        if self.cache.needs_key_stats and self.k_mean is None:
            self._fix_key_stats(k)
        return self._dequant(*self._quantize(k, v), k.dtype)

    # -- attention ----------------------------------------------------------
    def attend(self, query, scaling: float):
        """query [1, Hq, Sq, D] (the tokens just appended to the FP16 part) -> [1, Sq, Hq, D]"""
        if PROFILER is not None:
            # Per-layer transient memory of the attention (peak above what was allocated when it started)
            with PROFILER.attend_scope(self.cache.layers.index(self)):
                return self._attend(query, scaling)
        return self._attend(query, scaling)

    def _attend(self, query, scaling: float):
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
            region = profile_begin("quantize")
            self._fix_key_stats(old_k)
            profile_end(region)

        # Tokens per head that fit next to the FP16 part and the key statistics
        stat_bytes = sum(t.numel() * t.element_size() for t in (self.k_mean, self.k_std) if t is not None)
        fp_bytes = 2 * H * D * self.fp_k.element_size() * (sys_len + recent_frames * T)
        budget = target_bytes - fp_bytes - stat_bytes
        keep = max(0, budget // (H * cache.quant_token_bytes))
        # Past tokens FP16 eviction would keep in the same bytes (the "core" of infinipot-v-randextra)
        self.core_keep = max(0, budget // (2 * H * D * self.fp_k.element_size()))

        region = profile_begin("score")
        n_prev = self.num_quant()
        n_cand = n_prev + n_old
        all_pos = old_pos if n_prev == 0 else torch.cat([self.pos, old_pos], dim=2)
        if n_cand <= keep:
            sel = torch.arange(n_cand, device=device).view(1, 1, -1).expand(1, H, -1)
        else:
            sel = self._select(keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T)
            # Restore temporal order within each head
            order = all_pos.gather(2, sel).argsort(dim=2)
            sel = sel.gather(2, order)
        profile_end(region)

        # Quantize the FP16 candidates once; stored tokens are only gathered, never re-quantized
        region = profile_begin("quantize")
        new = self._quantize(old_k, old_v)
        profile_end(region)
        region = profile_begin("gather")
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
        profile_end(region)
        del old_k, old_v, recent_k, new, prev
        return True

    def _candidate_chunks(self, old_k, old_v):
        """Yield (k, v) float32 [1, H, n, D] over stored tokens (dequantized in chunks) then the FP16 candidates"""
        chunk = self.cache.k_tile
        for t0 in range(0, self.num_quant(), chunk):
            k, v = self.dequant_range(t0, min(self.num_quant(), t0 + chunk), torch.float32)
            yield k, v
        for t0 in range(0, old_k.shape[2], chunk):
            yield old_k[:, :, t0:t0 + chunk].float(), old_v[:, :, t0:t0 + chunk].float()

    def _select(self, keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T):
        """Indices [1, H, keep] into [stored tokens, FP16 candidates] (unsorted)"""
        H = all_pos.shape[1]
        if method == "infinipot-v-randextra":
            # Control: the tokens FP16 eviction would keep (InfiniPot-V top core_keep), plus random others for the
            # rest of the byte budget. Separates "more tokens" from "the extra tokens chosen by score".
            core = self._select(min(self.core_keep, keep), "infinipot-v", tar_share, old_k, old_v, all_pos,
                                recent_k, recent_frames, T)
            score = torch.rand(all_pos.shape, generator=self.cache.rng).to(all_pos.device)
            score.scatter_(2, core, float("inf"))
            return score.topk(keep, dim=2).indices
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

        # VaN: value norm. TaR: negative cosine similarity to the same patch of the recent (query) frames.
        van, tar = [], []
        q_mean = None
        if recent_frames > 0:
            rk = recent_k.float()
            rk = rk / (rk.norm(dim=-1, keepdim=True) + 1e-9)
            q_mean = rk.reshape(1, H, recent_frames, T, -1).mean(dim=2)  # [1, H, T, D]
        offset = 0
        for k, v in self._candidate_chunks(old_k, old_v):
            n = k.shape[2]
            van.append(v.norm(dim=-1))
            if q_mean is not None:
                patch = ((all_pos[:, :, offset:offset + n].long() - self.cache.sys_len) % T)
                q_patch = q_mean.gather(2, patch.unsqueeze(-1).expand(-1, -1, -1, q_mean.shape[-1]))
                kn = k / (k.norm(dim=-1, keepdim=True) + 1e-9)
                tar.append(-(kn * q_patch).sum(dim=-1))
            offset += n
        van = torch.cat(van, dim=2)
        n_tar = min(keep, round(keep * tar_share)) if q_mean is not None else 0
        if n_tar > 0:
            tar_idx = torch.cat(tar, dim=2).topk(n_tar, dim=2).indices
            van.scatter_(2, tar_idx, float("inf"))
        return van.topk(keep, dim=2).indices


class QuantizedKVCache:
    """
    Drop-in replacement for DynamicCache in the block-processing path. `update` returns the layer object itself;
    the attention wrapper installed by `install_quant_attention` recognizes it and calls `QuantKVLayer.attend`.
    """

    is_compileable = False

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, bits: int, sys_len: int,
                 group_size: int = GROUP_SIZE, key_channel_norm: bool = True, q_chunk: int = 1024,
                 k_tile: int = 4096, use_flash: Optional[bool] = None, fp_elem_bytes: int = FP16_BYTES,
                 seed: int = 0, quantizer: str = "minmax", oscar_rot_k: Optional[torch.Tensor] = None,
                 oscar_rot_v: Optional[torch.Tensor] = None, oscar_clip_k: float = OSCAR_CLIP_K,
                 oscar_clip_v: float = OSCAR_CLIP_V, oscar_center_keys: bool = True):
        """
        quantizer: "minmax" (groups of `group_size`, optional key channel normalization) or "oscar" (rotations
            oscar_rot_k / oscar_rot_v [num_layers, D, D], per-row clip ratios, one group per row, keys centered
            per channel if oscar_center_keys; group_size and key_channel_norm are ignored)
        """
        assert bits in (2, 4), f"kv bits must be 2 or 4, got {bits}"
        if quantizer == "oscar":
            if oscar_rot_k is None or oscar_rot_v is None:
                raise ValueError("quantizer 'oscar' needs oscar_rot_k and oscar_rot_v")
            for rot in (oscar_rot_k, oscar_rot_v):
                if tuple(rot.shape) != (num_layers, head_dim, head_dim):
                    raise ValueError(f"OSCAR rotations must be [{num_layers}, {head_dim}, {head_dim}], "
                                     f"got {tuple(rot.shape)}")
            group_size, key_channel_norm, stat_dtype = head_dim, False, OSCAR_STAT_DTYPE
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
        self.quant_token_bytes = quant_token_bytes(head_dim, bits, group_size, stat_dtype)
        self.rng = torch.Generator().manual_seed(seed)  # infinipot-v-randextra only
        self.layers = [QuantKVLayer(self, i) for i in range(num_layers)]

    # FP16 bytes of one token over all layers and KV heads (K and V)
    @property
    def fp16_token_bytes(self) -> int:
        return len(self.layers) * 2 * self.num_kv_heads * self.head_dim * self.fp_elem_bytes

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = self.layers[layer_idx]
        layer.append(key_states, value_states)
        return layer, layer

    def get_seq_length(self, layer_idx: int = 0) -> int:
        layer = self.layers[layer_idx]
        return layer.num_fp() + layer.num_quant()

    def get_mask_sizes(self, cache_position, layer_idx: int = 0):
        # Only consulted when a mask is built; the quantized attention path ignores it
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def nbytes_breakdown(self) -> dict:
        out = dict.fromkeys(KV_BYTE_GROUPS, 0)
        for layer in self.layers:
            for group, n in layer.nbytes_breakdown().items():
                out[group] += n
        return out

    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str = "infinipot-v",
                 tar_share: float = 0.25) -> bool:
        per_layer = target_bytes // len(self.layers)
        done = [layer.compress(per_layer, token_per_frame, recent_frames, method, tar_share)
                for layer in self.layers]
        return any(done)

    def num_fp_vision_frames(self, token_per_frame: int) -> int:
        return (self.layers[0].num_fp() - self.sys_len) // token_per_frame

    def stats(self) -> dict:
        layer = self.layers[0]
        n_fp, n_q = layer.num_fp(), layer.num_quant()
        return {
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
                region = profile_begin("quantize")  # the whole fake quantization: roundtrip and replacement
                k, v = layer.keys[:, :, sys_len:], layer.values[:, :, sys_len:]
                kq, vq = self.codec.layers[l].roundtrip(k, v)
                sel = todo.view(1, H, -1, 1)
                layer.keys = torch.cat([layer.keys[:, :, :sys_len], torch.where(sel, kq, k)], dim=2)
                layer.values = torch.cat([layer.values[:, :, :sys_len], torch.where(sel, vq, v)], dim=2)
                del k, v, kq, vq
                profile_end(region)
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
