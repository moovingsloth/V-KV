"""CPU-safe helpers for layer/head attention maps and KV distributions.

All functions run on whatever device the tensors are on. Unit tests use small
CPU tensors and compare the chunked softmax against a full-matrix reference.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F

TOKEN_SYSTEM, TOKEN_VISION, TOKEN_TEXT = 0, 1, 2
QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0)


def kv_group_repeat(k: torch.Tensor, n_q_heads: int) -> torch.Tensor:
    """Repeat KV heads so K/V align with query heads (GQA). k: [Hkv, L, D] -> [Hq, L, D]."""
    n_kv = k.shape[0]
    if n_kv == n_q_heads:
        return k
    if n_q_heads % n_kv != 0:
        raise ValueError(f"query heads {n_q_heads} must be a multiple of KV heads {n_kv}")
    return k.repeat_interleave(n_q_heads // n_kv, dim=0)


def chunked_attn_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float | None = None,
    q_chunk: int = 128,
    k_tile: int = 4096,
    causal: bool = False,
    q_offset: int = 0,
) -> torch.Tensor:
    """softmax(Q K^T / sqrt(d)) in tiles so a long L does not allocate an N×N matrix at once.

    q: [Hq, Q, D], k: [Hkv, L, D] (Hkv may be smaller than Hq; GQA is expanded here).
    Returns float32 weights [Hq, Q, L]. If causal, key positions > q_offset + i are masked.
    """
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError(f"expected q [Hq,Q,D] and k [Hkv,L,D], got {tuple(q.shape)} {tuple(k.shape)}")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"head dim mismatch: q {tuple(q.shape)} k {tuple(k.shape)}")
    if q_chunk < 1 or k_tile < 1:
        raise ValueError("q_chunk and k_tile must be >= 1")

    hq, n_q, head_dim = q.shape
    length = k.shape[1]
    k_aligned = kv_group_repeat(k, hq)
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty(hq, n_q, length, dtype=torch.float32, device=q.device)
    qf = q.float()
    kf = k_aligned.float()
    for qs in range(0, n_q, q_chunk):
        qe = min(n_q, qs + q_chunk)
        qc = qf[:, qs:qe]
        logits = torch.empty(hq, qe - qs, length, dtype=torch.float32, device=q.device)
        for ks in range(0, length, k_tile):
            ke = min(length, ks + k_tile)
            logits[:, :, ks:ke] = torch.matmul(qc, kf[:, ks:ke].transpose(-1, -2)) * scale
        if causal:
            q_pos = torch.arange(qs, qe, device=q.device) + q_offset
            k_pos = torch.arange(length, device=q.device)
            logits = logits.masked_fill(k_pos[None, None, :] > q_pos[None, :, None], float("-inf"))
        out[:, qs:qe] = F.softmax(logits, dim=-1)
    return out


def block_average_map(attn: torch.Tensor, n_bins: int = 256, q_offset: int = 0, total_len: int | None = None) -> torch.Tensor:
    """Downsample attention [Hq, Q, L] to a [Hq, n_bins, n_bins] mean over position bins.

    q_offset / total_len place this query slice into a global [0, total_len) axis
    (for accumulating prefill chunks). Empty bins are 0.
    """
    if attn.ndim != 3:
        raise ValueError(f"expected [Hq,Q,L], got {tuple(attn.shape)}")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    hq, n_q, length = attn.shape
    total = length if total_len is None else total_len
    if total < 1:
        raise ValueError("total_len must be >= 1")
    q_pos = torch.arange(n_q, device=attn.device) + q_offset
    k_pos = torch.arange(length, device=attn.device)
    q_bin = torch.div(q_pos * n_bins, total, rounding_mode="floor").clamp(0, n_bins - 1)
    k_bin = torch.div(k_pos * n_bins, total, rounding_mode="floor").clamp(0, n_bins - 1)
    flat_idx = q_bin[:, None] * n_bins + k_bin[None, :]  # [Q, L]
    sums = torch.zeros(hq, n_bins * n_bins, dtype=torch.float64, device=attn.device)
    counts = torch.zeros(n_bins * n_bins, dtype=torch.float64, device=attn.device)
    idx = flat_idx.reshape(-1)
    ones = torch.ones(n_q * length, dtype=torch.float64, device=attn.device)
    counts.scatter_add_(0, idx, ones)
    for h in range(hq):
        sums[h].scatter_add_(0, idx, attn[h].reshape(-1).double())
    safe = counts.clamp_min(1.0)
    out = (sums / safe).float().view(hq, n_bins, n_bins)
    out = torch.where(counts.view(1, n_bins, n_bins) > 0, out, torch.zeros_like(out))
    return out


def accumulate_block_map(
    acc_sum: torch.Tensor,
    acc_count: torch.Tensor,
    attn: torch.Tensor,
    n_bins: int,
    q_offset: int,
    total_len: int,
) -> None:
    """Add a [Hq, Q, L] chunk into running [Hq, n_bins, n_bins] sums and [n_bins, n_bins] counts."""
    hq, n_q, length = attn.shape
    q_pos = torch.arange(n_q, device=attn.device) + q_offset
    k_pos = torch.arange(length, device=attn.device)
    q_bin = torch.div(q_pos * n_bins, total_len, rounding_mode="floor").clamp(0, n_bins - 1)
    k_bin = torch.div(k_pos * n_bins, total_len, rounding_mode="floor").clamp(0, n_bins - 1)
    flat_idx = (q_bin[:, None] * n_bins + k_bin[None, :]).reshape(-1)
    ones = torch.ones(n_q * length, dtype=acc_count.dtype, device=attn.device)
    acc_count.view(-1).scatter_add_(0, flat_idx, ones)
    for h in range(hq):
        acc_sum[h].view(-1).scatter_add_(0, flat_idx, attn[h].reshape(-1).to(acc_sum.dtype))


def finalize_block_map(acc_sum: torch.Tensor, acc_count: torch.Tensor) -> torch.Tensor:
    """Mean map [Hq, B, B] from running sums; empty bins stay 0."""
    safe = acc_count.clamp_min(1)
    out = (acc_sum / safe.unsqueeze(0)).to(torch.float32)
    return torch.where(acc_count.unsqueeze(0) > 0, out, torch.zeros_like(out))


def token_metadata(
    input_ids: torch.Tensor,
    video_token_id: int,
    system_size: int,
    grid_rows: int,
    grid_cols: int,
    rope_pos: torch.Tensor | None,
    cache_len: int,
) -> dict[str, torch.Tensor]:
    """Per cache position: type, frame, row, col, optional M-RoPE ids (same convention as dump_kv_analysis)."""
    ids = input_ids[0, :cache_len].cpu()
    is_vis = ids == video_token_id
    ttype = torch.full((cache_len,), TOKEN_TEXT, dtype=torch.int8)
    ttype[:system_size] = TOKEN_SYSTEM
    ttype[is_vis] = TOKEN_VISION
    frame = torch.full((cache_len,), -1, dtype=torch.int32)
    row, col = frame.clone(), frame.clone()
    vis_idx = torch.arange(int(is_vis.sum()), dtype=torch.int32)
    tokens_per_frame = grid_rows * grid_cols
    if tokens_per_frame <= 0:
        raise ValueError(f"grid_rows * grid_cols must be > 0, got {grid_rows} x {grid_cols}")
    if int(is_vis.sum()) % tokens_per_frame != 0:
        raise ValueError(f"vision token count {int(is_vis.sum())} is not divisible by {tokens_per_frame}")
    frame[is_vis] = vis_idx // tokens_per_frame
    row[is_vis] = (vis_idx % tokens_per_frame) // grid_cols
    col[is_vis] = vis_idx % grid_cols
    out = {"type": ttype, "frame": frame, "row": row, "col": col}
    if rope_pos is not None:
        out["rope_pos"] = rope_pos[:, 0, :cache_len].cpu() if rope_pos.ndim == 3 else rope_pos[:, :cache_len].cpu()
    return out


def compressed_token_metadata(
    system_size: int,
    cache_after_prefill: int,
    cache_len: int,
    rope_pos: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Token types for a cache shortened by eviction (InfiniPot-V).

    The compressed cache keeps the layout [system | kept vision | question]: the
    compressor concatenates the untouched system prefix with the kept vision KV,
    and the question is appended after prefill. Types are recoverable from those
    bounds; frame/row/col are not (kept indices are not returned), so they stay -1.
    """
    if not 0 < system_size <= cache_after_prefill <= cache_len:
        raise ValueError(
            f"bad compressed layout: system {system_size}, after prefill {cache_after_prefill}, cache {cache_len}"
        )
    ttype = torch.full((cache_len,), TOKEN_TEXT, dtype=torch.int8)
    ttype[:system_size] = TOKEN_SYSTEM
    ttype[system_size:cache_after_prefill] = TOKEN_VISION
    minus = torch.full((cache_len,), -1, dtype=torch.int32)
    out = {"type": ttype, "frame": minus.clone(), "row": minus.clone(), "col": minus.clone()}
    if rope_pos is not None:
        out["rope_pos"] = rope_pos[:, 0, :cache_len].cpu() if rope_pos.ndim == 3 else rope_pos[:, :cache_len].cpu()
    return out


def segment_mass_and_entropy(attn_row: torch.Tensor, token_type: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-head mass on system / vision / text tokens and Shannon entropy (nats) of a [Hq, L] attention row."""
    if attn_row.ndim != 2 or token_type.ndim != 1 or attn_row.shape[1] != token_type.shape[0]:
        raise ValueError(f"shape mismatch: attn {tuple(attn_row.shape)} type {tuple(token_type.shape)}")
    typ = token_type.to(attn_row.device)
    masses = torch.stack(
        [
            attn_row[:, typ == TOKEN_SYSTEM].sum(dim=-1) if (typ == TOKEN_SYSTEM).any() else torch.zeros(attn_row.shape[0], device=attn_row.device),
            attn_row[:, typ == TOKEN_VISION].sum(dim=-1) if (typ == TOKEN_VISION).any() else torch.zeros(attn_row.shape[0], device=attn_row.device),
            attn_row[:, typ == TOKEN_TEXT].sum(dim=-1) if (typ == TOKEN_TEXT).any() else torch.zeros(attn_row.shape[0], device=attn_row.device),
        ],
        dim=-1,
    )
    p = attn_row.clamp_min(1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    return {"mass_system_vision_text": masses, "entropy": entropy}


def kv_distribution(x: torch.Tensor, n_samples: int = 20000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Channel abs mean/max, token L2, quantiles, and a random value sample. x: [H, L, D]."""
    if x.ndim != 3:
        raise ValueError(f"expected [H, L, D], got {tuple(x.shape)}")
    xf = x.float()
    absx = xf.abs()
    tok_l2 = torch.linalg.vector_norm(xf, dim=-1)
    q = torch.tensor(QUANTILES, dtype=torch.float32)
    chan_abs_q = torch.quantile(absx.reshape(absx.shape[0], absx.shape[1], -1), q, dim=1).permute(1, 0, 2)
    # quantile over tokens -> [n_q, H, D] then permute to [H, n_q, D]
    tok_l2_q = torch.quantile(tok_l2, q.to(tok_l2.device), dim=-1).permute(1, 0)  # [H, n_q]
    h, length, dim = xf.shape
    flat = xf.reshape(h, -1)
    n = min(int(n_samples), flat.shape[1])
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    idx = torch.randint(0, flat.shape[1], (h, n), generator=g)
    samples = flat.cpu().gather(1, idx)
    return {
        "chan_absmean": absx.mean(dim=1).cpu(),
        "chan_absmax": absx.amax(dim=1).cpu(),
        "token_l2": tok_l2.cpu(),
        "token_l2_quantiles": tok_l2_q.cpu(),
        "quantile_levels": q,
        "chan_abs_quantiles": chan_abs_q.cpu(),
        "samples": samples,
    }


def segment_bounds(system_size: int, vision_tokens: int, question_tokens: int) -> dict[str, int]:
    return {
        "system_start": 0,
        "system_end": system_size,
        "vision_start": system_size,
        "vision_end": system_size + vision_tokens,
        "question_start": system_size + vision_tokens,
        "question_end": system_size + vision_tokens + question_tokens,
    }


# --- Quantizable Transformers Figure 2 style dump (attention probs / V / P·V) ---

QT_KIND_SYSTEM, QT_KIND_FRAME_CENTER, QT_KIND_QUESTION, QT_KIND_EXTRA = 1, 2, 4, 8


def parse_index_ranges(spec: str | None) -> list[tuple[int, int]]:
    """'5274-5860,100-120' -> [(5274, 5860), (100, 120)] (inclusive ends). Empty or None -> []."""
    out: list[tuple[int, int]] = []
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
        else:
            lo = hi = int(part)
        if lo < 0 or hi < lo:
            raise ValueError(f"bad index range {part!r}")
        out.append((lo, hi))
    return out


def qtfig2_query_positions(
    system_size: int,
    n_frames: int,
    grid_rows: int,
    grid_cols: int,
    n_question: int,
    extra_ranges: Iterable[tuple[int, int]] = (),
) -> dict[str, torch.Tensor]:
    """Query rows for the Figure-2 style dump, in the uncompressed [system | vision | question] layout.

    Rows: every system token, every question token, the spatial centre token
    (row grid_rows//2, col grid_cols//2) of each frame group, and every position in
    extra_ranges (inclusive). Returns sorted unique positions plus a kind bitmask
    (QT_KIND_*; a row can carry several kinds) and the frame-group index (-1 if not vision).
    """
    if system_size < 1 or n_frames < 1 or grid_rows < 1 or grid_cols < 1 or n_question < 1:
        raise ValueError(f"bad layout system={system_size} frames={n_frames} grid={grid_rows}x{grid_cols} q={n_question}")
    tpf = grid_rows * grid_cols
    vis_start = system_size
    q_start = system_size + n_frames * tpf
    total = q_start + n_question
    kinds: dict[int, int] = {}

    def add(pos: int, kind: int) -> None:
        kinds[pos] = kinds.get(pos, 0) | kind

    for p in range(system_size):
        add(p, QT_KIND_SYSTEM)
    centre = (grid_rows // 2) * grid_cols + grid_cols // 2
    for g in range(n_frames):
        add(vis_start + g * tpf + centre, QT_KIND_FRAME_CENTER)
    for p in range(q_start, total):
        add(p, QT_KIND_QUESTION)
    for lo, hi in extra_ranges:
        if hi >= total:
            raise ValueError(f"extra range {lo}-{hi} outside sequence of length {total}")
        for p in range(lo, hi + 1):
            add(p, QT_KIND_EXTRA)
    pos = torch.tensor(sorted(kinds), dtype=torch.int64)
    kind = torch.tensor([kinds[int(p)] for p in pos], dtype=torch.uint8)
    is_vis = (pos >= vis_start) & (pos < q_start)
    frame = torch.where(is_vis, torch.div(pos - vis_start, tpf, rounding_mode="floor"), torch.full_like(pos, -1))
    return {"query_pos": pos, "query_kind": kind, "query_frame": frame.to(torch.int32), "total_len": torch.tensor(total)}


def selected_attn_rows(
    q: torch.Tensor,
    k: torch.Tensor,
    q_pos: torch.Tensor,
    scale: float | None = None,
    row_chunk: int = 16,
    k_tile: int = 8192,
) -> torch.Tensor:
    """Causal softmax(q K^T * scale) for queries at arbitrary absolute positions.

    q: [Hq, R, D] queries whose absolute positions are q_pos [R]; k: [Hkv, L, D] keys at
    positions 0..L-1 (GQA: query head h uses KV head h // (Hq // Hkv), as repeat_kv does).
    Keys after each query's position are masked. Returns float32 [R, Hq, L].
    """
    if q.ndim != 3 or k.ndim != 3 or q_pos.ndim != 1 or q_pos.shape[0] != q.shape[1]:
        raise ValueError(f"shape mismatch q {tuple(q.shape)} k {tuple(k.shape)} q_pos {tuple(q_pos.shape)}")
    hq, n_rows, head_dim = q.shape
    hkv, length = k.shape[0], k.shape[1]
    if hq % hkv != 0:
        raise ValueError(f"query heads {hq} must be a multiple of KV heads {hkv}")
    group = hq // hkv
    if n_rows and int(q_pos.max()) >= length:
        raise ValueError(f"query position {int(q_pos.max())} has no key (L={length})")
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty(n_rows, hq, length, dtype=torch.float32, device=q.device)
    k_idx = torch.arange(length, device=q.device)
    qp = q_pos.to(q.device)
    for rs in range(0, n_rows, row_chunk):
        re = min(n_rows, rs + row_chunk)
        r = re - rs
        # Group query heads by their KV head instead of repeating K: head h = kv * group + j
        qg = q[:, rs:re].float().reshape(hkv, group * r, head_dim)
        logits = torch.empty(hkv, group * r, length, dtype=torch.float32, device=q.device)
        for ks in range(0, length, k_tile):
            ke = min(length, ks + k_tile)
            logits[:, :, ks:ke] = torch.matmul(qg, k[:, ks:ke].float().transpose(-1, -2)) * scale
        logits = logits.view(hq, r, length)
        logits.masked_fill_(k_idx[None, None, :] > qp[None, rs:re, None], float("-inf"))
        out[rs:re] = F.softmax(logits, dim=-1).transpose(0, 1)
        del logits, qg
    return out


def attn_output_from_probs(prob: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """P·V per query head. prob: [R, Hq, L], v: [Hkv, L, D] -> [R, Hq, D] (float32)."""
    n_rows, hq, length = prob.shape
    hkv = v.shape[0]
    if hq % hkv != 0:
        raise ValueError(f"query heads {hq} must be a multiple of KV heads {hkv}")
    pg = prob.float().reshape(n_rows, hkv, hq // hkv, length)
    return torch.einsum("rkgl,kld->rkgd", pg, v.float()).reshape(n_rows, hq, v.shape[-1])


def qtfig2_check_rows(query_kind: torch.Tensor, per_kind: int = 3) -> list[int]:
    """Row indices for the P·V check: first / middle / last row of every kind present, plus the last row."""
    idx = set()
    n = int(query_kind.numel())
    for bit in (QT_KIND_SYSTEM, QT_KIND_FRAME_CENTER, QT_KIND_QUESTION, QT_KIND_EXTRA):
        rows = ((query_kind & bit) > 0).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        picks = torch.linspace(0, rows.numel() - 1, min(per_kind, rows.numel())).round().long()
        idx.update(int(rows[i]) for i in picks)
    if n:
        idx.add(n - 1)
    return sorted(idx)


# --- Question-token attention / V / per-head output dump (qt_vdim, 2026-11-17) ---


def head_attn_output(prob: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention output of one query head: o[r] = sum_k prob[r, k] * v[k].

    prob: [R, N] softmax rows of that head; v: [N, D] values of the KV head it reads
    (query head h reads KV head h // (Hq // Hkv)). Returns float32 [R, D].
    """
    if prob.ndim != 2 or v.ndim != 2 or prob.shape[1] != v.shape[0]:
        raise ValueError(f"shape mismatch prob {tuple(prob.shape)} v {tuple(v.shape)}")
    return torch.matmul(prob.float(), v.float())


def output_match(recon: torch.Tensor, stored: torch.Tensor) -> dict[str, float]:
    """Relative L2 and max-abs error between a recomputed and a stored attention output."""
    if recon.shape != stored.shape:
        raise ValueError(f"shape mismatch recon {tuple(recon.shape)} stored {tuple(stored.shape)}")
    r, s = recon.float(), stored.float()
    diff = r - s
    return {
        "rel_l2_err": float(diff.norm() / s.norm().clamp_min(1e-12)),
        "max_abs_err": float(diff.abs().max()) if diff.numel() else 0.0,
        "finite": bool(torch.isfinite(r).all()) and bool(torch.isfinite(s).all()),
    }


def check_head_output(prob_h: torch.Tensor, v_h: torch.Tensor, out_h: torch.Tensor, rel_tol: float = 0.05) -> dict:
    """Assert out_h == prob_h @ v_h (relative L2 <= rel_tol) and that prob rows sum to 1.

    prob_h: [R, N], v_h: [N, D], out_h: [R, D]. Raises AssertionError on mismatch; returns the stats.
    """
    stats = output_match(head_attn_output(prob_h, v_h), out_h)
    sums = prob_h.float().sum(-1)
    stats.update({"rel_tol": float(rel_tol), "prob_row_sum_min": float(sums.min()), "prob_row_sum_max": float(sums.max())})
    assert stats["finite"], f"non-finite values: {stats}"
    assert stats["rel_l2_err"] <= rel_tol, f"o != P·V: {stats}"
    assert abs(stats["prob_row_sum_min"] - 1) <= 0.02 and abs(stats["prob_row_sum_max"] - 1) <= 0.02, \
        f"prob rows do not sum to 1: {stats}"
    return stats


def qt_vdim_raw_bytes(n_layers: int, n_prob_heads: int, n_rows: int, n_keys: int, head_dim: int,
                      n_q_heads: int, itemsize: int = 2) -> dict[str, int]:
    """Uncompressed sizes of the qt_vdim arrays (fp16 by default)."""
    return {
        "prob": n_layers * n_prob_heads * n_rows * n_keys * itemsize,
        "v": n_layers * n_keys * head_dim * itemsize,
        "attn_out_head": n_layers * n_rows * head_dim * itemsize,
        "attn_out_all_heads": n_layers * n_rows * n_q_heads * head_dim * itemsize,
    }
