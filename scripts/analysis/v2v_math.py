"""Video-to-video attention statistics, accumulated query chunk by query chunk (no N x N matrix).

The hooks of scripts/analysis/dump_attn_kv_maps.py call V2VAccumulator.record() once per (layer, prefill forward)
with that forward's post-RoPE Q, the cache K and V (past + new) and the attention output. For every
video query row in the forward, in chunks of `row_chunk` rows, it computes the causal softmax row over
all keys in fp32 (TF32 is exact here because Q/K come from bf16/fp16), then reduces it to

  frame sums          sum of P over the key tokens of every frame          -> [Hq, F] per row
  system sums         sum of P over the system tokens, and P at key 0      -> [Hq] per row
  key column sums     sum over the video query rows of P                    -> [Hq, N]

and the same frame / system sums for the output-contribution version P * ||v_k|| renormalised per row
(the "probability x V norm" plot of the question-token analysis, here with video queries).
Rows are averaged per query frame at the end. Only the [Hq, r, L] chunk exists at any time.

Checked while running: every row sums to 1 (|sum - 1| <= 1e-3, fp32), and for the first and last row of
every forward the recomputed P @ V matches the attention output of the model (relative L2 <= rel_tol).
"""

from __future__ import annotations

import math

import torch

TOKEN_SYSTEM, TOKEN_VISION, TOKEN_TEXT = 0, 1, 2


def parse_layers(spec: str, n_layers: int) -> list[int]:
    """'0-27' / '0-13' / '3,5,7' / 'all' -> sorted unique layers inside 0..n_layers-1."""
    spec = (spec or "all").strip().lower()
    if spec == "all":
        return list(range(n_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"bad layer range {part!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    layers = sorted(out)
    if not layers or layers[0] < 0 or layers[-1] >= n_layers:
        raise ValueError(f"layers {spec!r} must be inside 0..{n_layers - 1}")
    return layers


def layer_tag(layers: list[int]) -> str:
    """File tag: one layer -> 'L05', contiguous -> 'L00-27', otherwise 'L03_05_07'."""
    if len(layers) == 1:
        return f"L{layers[0]:02d}"
    if layers == list(range(layers[0], layers[-1] + 1)):
        return f"L{layers[0]:02d}-{layers[-1]:02d}"
    return "L" + "_".join(f"{x:02d}" for x in layers)


def key_visible_queries(total_len: int, video_start: int, video_end: int) -> torch.Tensor:
    """Number of video query rows (positions video_start..video_end-1) that can see key k (causal)."""
    k = torch.arange(total_len, dtype=torch.int64)
    return (video_end - torch.clamp(k, min=video_start)).clamp(min=0).to(torch.int32)


def chunk_row_stats(
    q: torch.Tensor,
    k: torch.Tensor,
    v_norm: torch.Tensor,
    row_pos: torch.Tensor,
    *,
    scale: float,
    system_size: int,
    video_start: int,
    tokens_per_frame: int,
) -> dict[str, torch.Tensor]:
    """Statistics of causal softmax rows for query rows at absolute positions row_pos.

    q: [Hq, r, D] post-RoPE queries; k: [Hkv, L, D] keys 0..L-1 (GQA: head h reads KV head h // (Hq // Hkv));
    v_norm: [Hkv, L] float32 L2 norm of V; row_pos: [r] sorted positions (< L).
    The video keys present are frames 0..nf-1 with nf = (L - video_start) // tokens_per_frame; keys from
    video_start + nf * tokens_per_frame on are 'other' (zero for video queries, by causality).
    Returns float32 tensors on q's device (see reduce_probs): col [Hq, L], p_frame [Hq, r, nf],
    p_system / p_first / p_other / p_rowsum [Hq, r], and pv_* the same for P*||v|| renormalised per row.
    """
    prob = chunk_probs(q, k, row_pos, scale=scale)
    return reduce_probs(prob, v_norm, system_size=system_size, video_start=video_start,
                        tokens_per_frame=tokens_per_frame)


def chunk_probs(q: torch.Tensor, k: torch.Tensor, row_pos: torch.Tensor, *, scale: float,
                k_float: torch.Tensor | None = None) -> torch.Tensor:
    """Causal softmax rows [Hq, r, L] in float32. k_float: optional k.float() reused across chunks."""
    hq, r, dim = q.shape
    hkv, length = k.shape[0], k.shape[1]
    if hq % hkv:
        raise ValueError(f"query heads {hq} must be a multiple of KV heads {hkv}")
    if r == 0:
        return torch.empty(hq, 0, length, dtype=torch.float32, device=q.device)
    group = hq // hkv
    rp = row_pos.to(q.device)
    p0, p_last = int(rp[0]), int(rp[-1])
    if p_last >= length:
        raise ValueError(f"query position {p_last} has no key (L={length})")
    kf = k.float() if k_float is None else k_float
    qg = q.float().reshape(hkv, group * r, dim)  # head h = kv * group + g
    logits = torch.empty(hkv, group * r, length, dtype=torch.float32, device=q.device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        # bf16 / fp16 inputs are exact in TF32; accumulation stays fp32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.baddbmm(logits, qg, kf.transpose(1, 2), beta=0.0, alpha=scale, out=logits)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    logits = logits.view(hq, r, length)
    if p0 + 1 < length:
        kpos = torch.arange(p0 + 1, length, device=q.device)
        mask = kpos[None, :] > rp[:, None]  # [r, L - p0 - 1]
        logits[:, :, p0 + 1:].masked_fill_(mask[None], float("-inf"))
    prob = torch.softmax(logits, dim=-1)
    del logits
    return prob


def _segments(p: torch.Tensor, system_size: int, video_start: int, tokens_per_frame: int):
    length = p.shape[-1]
    if length < video_start:
        raise ValueError(f"key length {length} < video start {video_start}")
    nf = (length - video_start) // tokens_per_frame
    ve = video_start + nf * tokens_per_frame
    hq, r = p.shape[0], p.shape[1]
    frame = p[..., video_start:ve].reshape(hq, r, nf, tokens_per_frame).sum(-1) if nf else \
        p.new_zeros(hq, r, 0)
    system = p[..., :system_size].sum(-1)
    first = p[..., 0].clone()
    other = p[..., system_size:video_start].sum(-1) + p[..., ve:].sum(-1)
    return frame, system, first, other


def reduce_probs(prob: torch.Tensor, v_norm: torch.Tensor, *, system_size: int, video_start: int,
                 tokens_per_frame: int, v_norm_rep: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Reduce softmax rows prob [Hq, r, L] (consumed: multiplied in place by ||v||) to the statistics."""
    hq, r, length = prob.shape
    out: dict[str, torch.Tensor] = {}
    out["col"] = prob.sum(1)
    f, s, first, o = _segments(prob, system_size, video_start, tokens_per_frame)
    out.update(p_frame=f, p_system=s, p_first=first, p_other=o, p_rowsum=s + o + f.sum(-1))
    if v_norm_rep is None:
        hkv = v_norm.shape[0]
        v_norm_rep = v_norm[:, :length].float().repeat_interleave(hq // hkv, dim=0)
    prob.mul_(v_norm_rep[:, None, :length])
    f, s, first, o = _segments(prob, system_size, video_start, tokens_per_frame)
    z = (s + o + f.sum(-1)).clamp_min(1e-30)
    out.update(pv_frame=f / z[..., None], pv_system=s / z, pv_first=first / z, pv_other=o / z, pv_z=z)
    return out


class V2VAccumulator:
    """Running per-layer sums of the video-query statistics (CPU float64)."""

    def __init__(self, layers: list[int], n_q_heads: int, n_kv_heads: int, total_len: int, *, system_size: int,
                 video_start: int, frames: int, tokens_per_frame: int, row_chunk: int = 32,
                 rel_tol: float = 0.05, rowsum_tol: float = 1e-3, log_every: int = 0):
        if row_chunk < 1:
            raise ValueError("row_chunk must be >= 1")
        if n_q_heads % n_kv_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        self.layers = list(layers)
        self.hq, self.hkv = n_q_heads, n_kv_heads
        self.group = n_q_heads // n_kv_heads
        self.total_len = int(total_len)
        self.S, self.vs, self.F, self.T = int(system_size), int(video_start), int(frames), int(tokens_per_frame)
        self.ve = self.vs + self.F * self.T
        if self.ve > self.total_len:
            raise ValueError(f"video end {self.ve} > N {self.total_len}")
        self.row_chunk = int(row_chunk)
        self.rel_tol, self.rowsum_tol = float(rel_tol), float(rowsum_tol)
        hq, F, N = self.hq, self.F, self.total_len
        z = lambda *s: torch.zeros(*s, dtype=torch.float64)  # noqa: E731
        self.acc = {
            layer: {
                "p_frame": z(hq, F, F), "pv_frame": z(hq, F, F),
                "p_system": z(hq, F), "p_first": z(hq, F), "p_other": z(hq, F),
                "pv_system": z(hq, F), "pv_first": z(hq, F), "pv_other": z(hq, F),
                "col": z(hq, N),
                "rows": torch.zeros(F, dtype=torch.int64),
            }
            for layer in self.layers
        }
        self.rows_done = {layer: torch.zeros(self.ve - self.vs, dtype=torch.bool) for layer in self.layers}
        self.rowsum = {layer: [math.inf, -math.inf] for layer in self.layers}
        self.pv_check: dict[int, list[dict]] = {layer: [] for layer in self.layers}
        self.calls = 0
        self.log_every = int(log_every)

    def wants(self, layer: int | None) -> bool:
        return layer is not None and layer in self.acc

    def record(self, layer: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
               attn_output: torch.Tensor, scaling: float | None) -> int:
        """One prefill forward of one layer. query [1, Hq, S, D]; key/value [1, Hkv, L, D] (past + new);
        attn_output [1, S, Hq, D] (attention interface output before o_proj). Returns rows processed."""
        if layer not in self.acc:
            return 0
        n_new, length = query.shape[2], key.shape[2]
        q_start = length - n_new
        lo, hi = max(q_start, self.vs), min(length, self.ve)
        if hi <= lo:
            return 0
        if tuple(query.shape[1:2]) != (self.hq,) or key.shape[1] != self.hkv:
            raise RuntimeError(f"v2v layer {layer}: heads q {tuple(query.shape)} k {tuple(key.shape)}")
        if length > self.total_len:
            raise RuntimeError(f"v2v layer {layer}: key length {length} > N {self.total_len}")
        if tuple(attn_output.shape[:3]) != (1, n_new, self.hq):
            raise RuntimeError(f"v2v layer {layer}: unexpected attention output shape {tuple(attn_output.shape)}")
        dev = query.device
        scale = float(scaling) if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        q0 = query[0]
        kf = key[0].float()
        vf = value[0].float()
        v_norm = vf.norm(dim=-1)  # [Hkv, L]
        v_rep = v_norm.repeat_interleave(self.group, dim=0)  # [Hq, L]
        F, hq = self.F, self.hq
        buf = {name: torch.zeros(hq, F, F, dtype=torch.float32, device=dev) for name in ("p_frame", "pv_frame")}
        for name in ("p_system", "p_first", "p_other", "pv_system", "pv_first", "pv_other"):
            buf[name] = torch.zeros(hq, F, dtype=torch.float32, device=dev)
        col = torch.zeros(hq, length, dtype=torch.float32, device=dev)
        rows_cnt = torch.zeros(F, dtype=torch.float32, device=dev)
        rs_min = torch.full((), math.inf, device=dev)
        rs_max = torch.full((), -math.inf, device=dev)
        for rs in range(lo, hi, self.row_chunk):
            re_ = min(hi, rs + self.row_chunk)
            row_pos = torch.arange(rs, re_, device=dev)
            q = q0[:, rs - q_start:re_ - q_start]
            prob = chunk_probs(q, key[0], row_pos, scale=scale, k_float=kf)
            if rs == lo or re_ == hi:  # o == P·V on the first and last row of this forward
                idx = [0] if re_ - rs == 1 else [0, re_ - rs - 1]
                p_sel = prob[:, idx]  # [Hq, s, L]
                recon = torch.matmul(p_sel.reshape(self.hkv, self.group * len(idx), length), vf)
                recon = recon.view(hq, len(idx), -1).transpose(0, 1)  # [s, Hq, D]
                stored = attn_output[0, [rs - q_start + i for i in idx]].float()
                err = float((recon - stored).norm() / stored.norm().clamp_min(1e-12))
                entry = {"rows": [rs + i for i in idx], "rel_l2_err": err}
                self.pv_check[layer].append(entry)
                if not (err <= self.rel_tol):
                    raise AssertionError(f"v2v layer {layer}: o != P·V at rows {entry['rows']}: {err:.3e}")
            st = reduce_probs(prob, v_norm, system_size=self.S, video_start=self.vs, tokens_per_frame=self.T,
                              v_norm_rep=v_rep)
            del prob
            qf = (row_pos - self.vs) // self.T
            nf = st["p_frame"].shape[-1]
            for name in ("p_frame", "pv_frame"):
                buf[name].narrow(2, 0, nf).index_add_(1, qf, st[name])
            for name in ("p_system", "p_first", "p_other", "pv_system", "pv_first", "pv_other"):
                buf[name].index_add_(1, qf, st[name])
            col += st["col"]
            rows_cnt.index_add_(0, qf, torch.ones_like(qf, dtype=torch.float32))
            rs_min = torch.minimum(rs_min, st["p_rowsum"].min())  # stays on the device: no sync per chunk
            rs_max = torch.maximum(rs_max, st["p_rowsum"].max())
            del st
        rs_min, rs_max = float(rs_min), float(rs_max)
        if abs(rs_min - 1) > self.rowsum_tol or abs(rs_max - 1) > self.rowsum_tol:
            raise AssertionError(f"v2v layer {layer}: prob rows sum to [{rs_min}, {rs_max}]")
        acc = self.acc[layer]
        for name, t in buf.items():
            acc[name] += t.to("cpu", torch.float64)
        acc["col"][:, :length] += col.to("cpu", torch.float64)
        acc["rows"] += rows_cnt.to("cpu").round().to(torch.int64)
        self.rows_done[layer][lo - self.vs:hi - self.vs] = True
        self.rowsum[layer] = [min(self.rowsum[layer][0], rs_min), max(self.rowsum[layer][1], rs_max)]
        self.calls += 1
        if self.log_every and layer == self.layers[-1]:
            self._log_progress(hi)
        return hi - lo

    def work_fraction(self, pos_done: int) -> float:
        """Share of the causal score work (sum of key lengths of video rows) done up to row pos_done."""
        w = lambda p: (p * (p + 1) - self.vs * (self.vs + 1)) / 2.0  # noqa: E731
        total = w(self.ve)
        return w(min(max(pos_done, self.vs), self.ve)) / total if total > 0 else 1.0

    def _log_progress(self, pos_done: int):
        import time
        now = time.time()
        if not hasattr(self, "_t0"):
            self._t0 = now
        frac = self.work_fraction(pos_done)
        el = now - self._t0
        eta = el * (1 - frac) / frac if frac > 0 else float("nan")
        print(f"v2v progress: video rows up to {pos_done}/{self.ve} work {100 * frac:.1f}% "
              f"elapsed {el:.0f}s eta {eta:.0f}s", flush=True)

    def missing_rows(self) -> dict[int, int]:
        return {layer: int((~d).sum()) for layer, d in self.rows_done.items() if not bool(d.all())}

    def finalize(self) -> dict[str, torch.Tensor]:
        """Per-query-frame means, stacked over the selected layers ([Ls, Hq, ...])."""
        miss = self.missing_rows()
        if miss:
            raise RuntimeError(f"v2v: video query rows missing per layer {miss}")
        n_vq = self.ve - self.vs
        out: dict[str, list[torch.Tensor]] = {}
        for layer in self.layers:
            acc = self.acc[layer]
            rows = acc["rows"].to(torch.float64)
            if not bool((rows == self.T).all()):
                raise RuntimeError(f"v2v layer {layer}: rows per frame {acc['rows'].unique().tolist()} != {self.T}")
            for name in ("p_frame", "pv_frame"):
                out.setdefault(name, []).append(acc[name] / rows[None, :, None])
            for name in ("p_system", "p_first", "p_other", "pv_system", "pv_first", "pv_other"):
                out.setdefault(name, []).append(acc[name] / rows[None, :])
            out.setdefault("key_mean_prob", []).append(acc["col"] / n_vq)
        return {name: torch.stack(v) for name, v in out.items()}


def frame_summaries(frame: torch.Tensor) -> dict[str, torch.Tensor]:
    """frame [..., F, F] (row i = query frame, column j = key frame, causal) -> [...] summaries.

    diag: mean_i M[i, i] (same frame); prev: mean_{i>=1} M[i, i-1] (previous frame);
    near2: mean_{i>=2} (M[i, i-1] + M[i, i-2]); video: mean_i sum_j M[i, j];
    diag_frac: mean_i M[i, i] / sum_j M[i, j] (share of the video mass on the same frame).
    """
    F = frame.shape[-1]
    d = torch.diagonal(frame, dim1=-2, dim2=-1)
    video = frame.sum(-1)
    res = {"diag": d.mean(-1), "video": video.mean(-1),
           "diag_frac": (d / video.clamp_min(1e-30)).mean(-1)}
    if F > 1:
        prev = torch.diagonal(frame, offset=-1, dim1=-2, dim2=-1)
        res["prev"] = prev.mean(-1)
        res["prev_frac"] = (prev / video[..., 1:].clamp_min(1e-30)).mean(-1)
    if F > 2:
        prev2 = torch.diagonal(frame, offset=-2, dim1=-2, dim2=-1)
        res["near2"] = (prev[..., 1:] + prev2).mean(-1)
    return res
