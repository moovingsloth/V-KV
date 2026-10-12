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
STAT_DTYPE = torch.float16  # scales, zero points, key channel statistics
# Selection methods that start from the InfiniPot-V core (what FP16 eviction keeps in the same bytes)
CORE_METHODS = ("infinipot-v-randextra", "infinipot-v-coverage", "infinipot-v-coverage-rand")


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


def quantize_groups(x: torch.Tensor, bits: int, group_size: int = GROUP_SIZE):
    """
    Asymmetric min-max quantization in groups of `group_size` consecutive values along the last dim

    Returns:
        packed [..., D * bits / 8] uint8, scale [..., D / group_size] fp16, zero [..., D / group_size] fp16
    """
    head_dim = x.shape[-1]
    assert head_dim % group_size == 0, f"head_dim {head_dim} must be a multiple of the group size {group_size}"
    qmax = (1 << bits) - 1
    groups = x.float().reshape(*x.shape[:-1], head_dim // group_size, group_size)
    fp16_max = torch.finfo(STAT_DTYPE).max
    lo = groups.amin(dim=-1, keepdim=True).clamp(-fp16_max, fp16_max)
    hi = groups.amax(dim=-1, keepdim=True).clamp(-fp16_max, fp16_max)
    # Round the stored statistics first so that quantization and dequantization use the same numbers.
    zero = lo.to(STAT_DTYPE)
    scale = ((hi - zero.float()) / qmax).clamp(max=fp16_max).to(STAT_DTYPE)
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


def quant_token_bytes(head_dim: int, bits: int, group_size: int = GROUP_SIZE) -> int:
    """Bytes one quantized token takes in one KV head: K and V codes, scales and zero points, and its position"""
    num_groups = head_dim // group_size
    codes = head_dim * bits // 8
    stats = num_groups * 2 * torch.finfo(STAT_DTYPE).bits // 8
    return 2 * (codes + stats) + torch.iinfo(POS_DTYPE).bits // 8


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

    def __init__(self, cache: "QuantizedKVCache"):
        # Weak reference: a cache <-> layer cycle would keep every finished question's KV on the GPU until the
        # garbage collector happens to run
        self.cache = weakref.proxy(cache)
        self.fp_k = None  # [1, H, L_fp, D]: system tokens, then the most recent tokens (contiguous in time)
        self.fp_v = None
        self.seen = 0  # number of tokens ever appended = global position of the next token
        # Quantized past tokens, N per head, sorted by position within each head
        self.k_codes = self.k_scale = self.k_zero = None
        self.v_codes = self.v_scale = self.v_zero = None
        self.pos = None  # [1, H, N] int32 global token positions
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
                self.v_codes, self.v_scale, self.v_zero, self.pos, self.k_mean, self.k_std]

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
    def _dequant_keys(self, codes, scale, zero, dtype):
        k = dequantize_groups(codes, scale, zero, self.cache.bits, torch.float32, self.cache.group_size)
        if self.k_mean is not None:
            k = k * self.k_std.float() + self.k_mean.float()
        return k.to(dtype)

    def dequant_range(self, start: int, end: int, dtype):
        """Dequantize stored tokens [start, end) of every head -> k, v [1, H, end - start, D]"""
        bits, gs = self.cache.bits, self.cache.group_size
        k = self._dequant_keys(self.k_codes[:, :, start:end], self.k_scale[:, :, start:end],
                               self.k_zero[:, :, start:end], dtype)
        v = dequantize_groups(self.v_codes[:, :, start:end], self.v_scale[:, :, start:end],
                              self.v_zero[:, :, start:end], bits, dtype, gs)
        return k, v

    def _quantize(self, k, v):
        bits, gs = self.cache.bits, self.cache.group_size
        kf = k.float()
        if self.k_mean is not None:
            kf = (kf - self.k_mean.float()) / self.k_std.float()
        return quantize_groups(kf, bits, gs) + quantize_groups(v, bits, gs)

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

        if cache.key_channel_norm and self.k_mean is None:
            kf = old_k.float()
            mean = kf.mean(dim=2, keepdim=True)
            std = kf.std(dim=2, keepdim=True)
            # A channel that barely varied so far must not blow up later tokens
            std = torch.maximum(std, 0.1 * std.median(dim=-1, keepdim=True).values).clamp_min(1e-4)
            self.k_mean, self.k_std = mean.to(STAT_DTYPE), std.to(STAT_DTYPE)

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
            if n_cand <= self.core_keep:
                self.core_mask = torch.ones(sel.shape, dtype=torch.bool, device=device)
            else:
                if core is None:
                    core = self._select(min(self.core_keep, keep), "infinipot-v", tar_share, old_k, old_v, all_pos,
                                        recent_k, recent_frames, T)
                mark = torch.zeros(1, H, n_cand, dtype=torch.bool, device=device).scatter_(2, core, True)
                self.core_mask = mark.gather(2, sel)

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

    def _candidate_chunks(self, old_k, old_v):
        """Yield (k, v) float32 [1, H, n, D] over stored tokens (dequantized in chunks) then the FP16 candidates"""
        chunk = self.cache.k_tile
        for t0 in range(0, self.num_quant(), chunk):
            k, v = self.dequant_range(t0, min(self.num_quant(), t0 + chunk), torch.float32)
            yield k, v
        for t0 in range(0, old_k.shape[2], chunk):
            yield old_k[:, :, t0:t0 + chunk].float(), old_v[:, :, t0:t0 + chunk].float()

    def _select(self, keep, method, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T):
        """
        Indices [1, H, keep] into [stored tokens, FP16 candidates] (unsorted). The methods built on the InfiniPot-V
        core (the tokens FP16 eviction would keep in the same bytes) leave it in self.last_core.
        """
        self.last_core = None
        if method in CORE_METHODS:
            n_core = min(self.core_keep, keep)
            score = self._infinipot_score(n_core, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T)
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
        return self._infinipot_score(keep, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T).topk(
            keep, dim=2).indices

    def _infinipot_score(self, keep, tar_share, old_k, old_v, all_pos, recent_k, recent_frames, T):
        """
        InfiniPot-V ranking of the candidates [1, H, N] for a budget of `keep` tokens: the top round(keep *
        tar_share) by TaR get +inf, everything else its VaN
        """
        H = all_pos.shape[1]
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
        return van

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
                 seed: int = 0, coverage_time_bin: int = 1, coverage_space_block: int = 2, track_core: bool = False):
        assert bits in (2, 4), f"kv bits must be 2 or 4, got {bits}"
        assert head_dim % group_size == 0, f"head_dim {head_dim} must be a multiple of {group_size}"
        self.bits, self.group_size = bits, group_size
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.sys_len = sys_len
        self.key_channel_norm = key_channel_norm
        self.q_chunk, self.k_tile = q_chunk, k_tile
        self.use_flash = use_flash
        self.fp_elem_bytes = fp_elem_bytes
        self.quant_token_bytes = quant_token_bytes(head_dim, bits, group_size)
        self.rng = torch.Generator().manual_seed(seed)  # infinipot-v-randextra / -coverage-rand only
        # Cells of the coverage methods: (rows, cols) of a frame's tokens, set by the caller per video
        self.frame_grid = None
        self.coverage_time_bin, self.coverage_space_block = coverage_time_bin, coverage_space_block
        self.track_core = track_core  # record QuantKVLayer.core_mask (for positions())
        self.layers = [QuantKVLayer(self) for _ in range(num_layers)]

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

    def compress(self, target_bytes: int, token_per_frame: int, recent_frames: int, method: str = "infinipot-v",
                 tar_share: float = 0.25) -> bool:
        per_layer = target_bytes // len(self.layers)
        done = [layer.compress(per_layer, token_per_frame, recent_frames, method, tar_share)
                for layer in self.layers]
        return any(done)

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
        return {
            "kv_bits": self.bits,
            "system_tokens": min(self.sys_len, n_fp),
            "fp16_tokens": n_fp,
            "quant_tokens_per_head": n_q,
            "retained_tokens_per_head": n_fp + n_q,
            "retained_vision_tokens_per_head": n_fp - min(self.sys_len, n_fp) + n_q,
            "kv_bytes": self.nbytes(),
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
