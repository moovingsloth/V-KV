"""
Adaptive layer-wise 2-bit / 4-bit KV selection for layermix (--layer_bits_adaptive, docs/adaptive_layer_bits.md)

Instead of a fixed list of 2-bit layers (configs/layermix/*.json), the bits of every decoder layer are decided per
video, once, right before the video's first KV compression, from statistics of the first block:

- probe_topk: for every layer, a trial compression of the block at 4 bits (KIVI) and at 2 bits (OSCAR), each keeping
  the fraction of tokens that format can keep at the end of this video in the layer's byte share; score = attention
  output error at 4 bits - error at 2 bits (the tapped queries of the block's last frame, against the full FP16
  attention). The K layers with the largest score are 2-bit.
- probe_cap: same scores; every layer with score > 0 (the 2-bit option is predicted to lose less) is 2-bit, at most K
  (largest first). The number of 2-bit layers varies per video in [0, K].
- dist_topk: the K layers whose sink-removed attention distance (system tokens and first frame dropped, renormalized,
  normalized by the reachable distance) is largest are 2-bit.

Before the first compression nothing is quantized (QuantKVLayer quantizes only inside compress), so the cache is
rebuilt with the chosen bits by moving its FP16 tensors (transplant_fp16): the rest of the video is exactly a static
--layer_bits run with those bits. Ties go to the lower layer index; a non-finite score ranks last.
"""

import math
from typing import Dict, List, Optional, Sequence

import torch

from vkv.quant_kv import STAT_DTYPE, MixedKVLayer, QuantKVLayer

ADAPTIVE_METHODS = ("probe_topk", "probe_cap", "dist_topk")
PROBE_METHODS = ("probe_topk", "probe_cap")
QUERY_FRAMES = 1  # tapped queries: the last frame of the first block
SINK_FRAMES = 1  # dist_topk drops the system tokens and this many first frames (the owner's "first key bin")
CAP_THRESHOLD = 0.0  # probe_cap: 2-bit iff err(4) - err(2) > this (equal predicted error)
ADAPTIVE_VERSION = 1  # bump when the decision rule changes (recorded in the config)


def select_low_layers(scores: Sequence[float], k: int, method: str) -> dict:
    """
    2-bit layers from per-layer scores (higher = prefer 2 bits). topk methods: exactly k layers; probe_cap: the
    layers with score > CAP_THRESHOLD among the k best. Order: score descending, then layer index ascending. A
    non-finite score counts as -inf (ranked last, never chosen by probe_cap).
    Returns {layer_bits, low_bit_layers, n_2bit_layers, nonfinite_layers, fallback}
    """
    if method not in ADAPTIVE_METHODS:
        raise ValueError(f"adaptive method must be one of {', '.join(ADAPTIVE_METHODS)}, got {method!r}")
    n = len(scores)
    if not 0 <= k <= n:
        raise ValueError(f"budget of {k} 2-bit layers is outside 0..{n}")
    values = [float(s) for s in scores]
    nonfinite = [i for i, v in enumerate(values) if not math.isfinite(v)]
    values = [v if math.isfinite(v) else -math.inf for v in values]
    order = sorted(range(n), key=lambda i: (-values[i], i))
    chosen = order[:k]
    if method == "probe_cap":
        chosen = [i for i in chosen if values[i] > CAP_THRESHOLD]
    low = sorted(chosen)
    return {
        "layer_bits": [2 if i in set(low) else 4 for i in range(n)],
        "low_bit_layers": low,
        "n_2bit_layers": len(low),
        "nonfinite_layers": nonfinite,
        "fallback": "all_scores_nonfinite" if n and len(nonfinite) == n else None,
    }


class QueryTap:
    """
    Keeps the post-RoPE queries of the last `n_tokens` tokens of the latest attention call of every layer
    (QuantKVLayer.query_tap), and the attention scaling. Attach before the first block, detach before probing.
    """

    def __init__(self, n_tokens: int):
        if n_tokens < 1:
            raise ValueError(f"QueryTap needs n_tokens >= 1, got {n_tokens}")
        self.n_tokens = n_tokens
        self.queries: Dict[int, tuple] = {}

    def __call__(self, layer_idx: int, query: torch.Tensor, scaling: float):
        self.queries[layer_idx] = (query[:, :, -self.n_tokens:].detach().clone(), float(scaling))

    def attach(self, cache):
        for layer in _plain_layers(cache):
            layer.query_tap = self

    def detach(self, cache):
        for layer in _plain_layers(cache):
            layer.query_tap = None

    def get(self, layer_idx: int):
        if layer_idx not in self.queries:
            raise RuntimeError(f"adaptive layer bits: no queries were tapped for layer {layer_idx} (the first block's "
                               f"forward did not go through the quantized attention)")
        return self.queries[layer_idx]


def _plain_layers(cache) -> List[QuantKVLayer]:
    """The QuantKVLayer of every layer; layer-wise bits only (a MixedKVLayer has heads of two widths)"""
    if any(isinstance(layer, MixedKVLayer) for layer in cache.layers):
        raise NotImplementedError("adaptive layer bits needs one bit width per layer (no head-wise mixed layer)")
    return list(cache.layers)


def _layer_geometry(layer: QuantKVLayer, token_per_frame: int, recent_frames: int):
    """(R recent FP16 frames, FP16 bytes per token of the layer, old candidates, quantized candidates)"""
    cache = layer.cache
    T = token_per_frame
    R = cache.fp16_recent_frames(T, recent_frames)
    _, H, _, D = layer.fp_k.shape
    fp_token = 2 * H * D * layer.fp_k.element_size()
    n_frames = (layer.num_fp() - cache.sys_len - layer.fp_carry) // T
    n_old = max(0, layer.fp_carry + (n_frames - R) * T)
    n_cand = n_old // cache.group_size * cache.group_size if cache.quantizer == "kivi" else n_old
    return R, fp_token, n_old, n_cand


def _stat_bytes(layer: QuantKVLayer) -> int:
    """Key statistics a first compression fixes (QuantKVLayer._fix_key_stats): mean (and std with key_channel_norm)"""
    cache = layer.cache
    if not cache.needs_key_stats:
        return 0
    H, D = layer.fp_k.shape[1], layer.fp_k.shape[3]
    return (2 if cache.key_channel_norm else 1) * H * D * torch.finfo(STAT_DTYPE).bits // 8


def expected_keep_fraction(layer: QuantKVLayer, per_layer_bytes: int, token_per_frame: int, recent_frames: int,
                           total_frames: int) -> float:
    """
    Fraction of the video's past vision tokens this layer's format can keep at the end of the video: quantized
    tokens per head that fit in `per_layer_bytes` next to the FP16 system and recent frames (and the key statistics;
    KIVI: its key-group statistics amortized over a group), over (total_frames - recent FP16 frames) x T
    """
    cache = layer.cache
    T = token_per_frame
    R, fp_token, _, _ = _layer_geometry(layer, T, recent_frames)
    H = layer.fp_k.shape[1]
    per_token = H * cache.quant_token_bytes
    if cache.quantizer == "kivi":
        per_token += cache.kivi_group_bytes / cache.group_size
    fixed = fp_token * (cache.sys_len + R * T) + _stat_bytes(layer)
    capacity = max(0.0, (per_layer_bytes - fixed) / per_token)
    total = max(1, (total_frames - R) * T)
    return min(1.0, capacity / total)


def trial_target_bytes(layer: QuantKVLayer, keep: int, token_per_frame: int, recent_frames: int) -> int:
    """
    Byte target under which layer.compress keeps `keep` quantized tokens per head of a first compression (non-KIVI:
    exactly; KIVI: at least, since the target counts every key group of the candidates as live)
    """
    cache = layer.cache
    T = token_per_frame
    R, fp_token, n_old, n_cand = _layer_geometry(layer, T, recent_frames)
    H = layer.fp_k.shape[1]
    tokens = keep * H * cache.quant_token_bytes
    if cache.quantizer == "kivi":
        carry = n_old - n_cand
        return fp_token * (cache.sys_len + carry + R * T) + tokens + n_cand // cache.group_size * cache.kivi_group_bytes
    return fp_token * (cache.sys_len + R * T) + _stat_bytes(layer) + tokens


def relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    """||out - ref||_F / ||ref||_F in float32"""
    ref = ref.float()
    return float((out.float() - ref).norm() / ref.norm().clamp_min(1e-12))


def _check_uncompressed(layer: QuantKVLayer, layer_idx: int):
    if layer.num_quant() or layer.fp_carry or layer.k_mean is not None or layer.num_fp() != layer.seen:
        raise RuntimeError(f"adaptive layer bits: layer {layer_idx} was already compressed; the decision must come "
                           f"before the first compression")


def probe_scores(cache, trials: Dict[int, "object"], tap: QueryTap, per_layer_bytes: int, token_per_frame: int,
                 recent_frames: int, total_frames: int, method: str, tar_share) -> dict:
    """
    probe_topk / probe_cap scores of an uncompressed cache (every layer FP16). trials: bit width -> uniform
    QuantizedKVCache of that width (KIVI 4-bit, OSCAR 2-bit) with the run's options; each layer is copied into it
    (the FP16 tensors are shared, compress never writes them), compressed with the real compress to the expected
    end-of-video keep fraction, attended with the tapped queries, then dropped. Returns per-layer lists: scores
    (err_4bit - err_2bit), err_<b>bit, keep_frac_<b>bit, kept_<b>bit (quantized tokens per head of the trial)
    """
    out = {"scores": []}
    for b in trials:
        out.update({f"err_{b}bit": [], f"keep_frac_{b}bit": [], f"kept_{b}bit": []})
    T = token_per_frame
    for l, layer in enumerate(_plain_layers(cache)):
        _check_uncompressed(layer, l)
        query, scaling = tap.get(l)
        ref = layer.attend(query, scaling)
        errs = {}
        for b, trial in trials.items():
            trial_layer = QuantKVLayer(trial, l)
            trial.layers[l] = trial_layer
            trial_layer.fp_k, trial_layer.fp_v, trial_layer.seen = layer.fp_k, layer.fp_v, layer.seen
            frac = expected_keep_fraction(trial_layer, per_layer_bytes, T, recent_frames, total_frames)
            _, _, _, n_cand = _layer_geometry(trial_layer, T, recent_frames)
            keep = min(n_cand, round(frac * n_cand))
            target = trial_target_bytes(trial_layer, keep, T, recent_frames)
            share = tar_share(trial.fp16_recent_frames(T, recent_frames)) if callable(tar_share) else tar_share
            trial_layer.compress(target, T, recent_frames, method, share)
            errs[b] = relative_error(trial_layer.attend(query, scaling), ref)
            out[f"err_{b}bit"].append(errs[b])
            out[f"keep_frac_{b}bit"].append(frac)
            out[f"kept_{b}bit"].append(trial_layer.num_quant())
            trial.layers[l] = QuantKVLayer(trial, l)  # free the trial storage
        out["scores"].append(errs[4] - errs[2])
    return out


def sink_removed_distance(layer: QuantKVLayer, query: torch.Tensor, scaling: float, token_per_frame: int,
                          sink_frames: int = SINK_FRAMES) -> float:
    """
    Mean normalized attention distance of the tapped queries (the last tokens of the layer's FP16 tokens) over an
    uncompressed layer: causal softmax over all keys, keys before sys_len + sink_frames x T dropped and the rest
    renormalized, distance (pos_q - pos_k) / (pos_q - first kept position), averaged over query heads and tokens.
    NaN if no query reaches a kept key.
    """
    cache = layer.cache
    k = layer.fp_k
    _, H, L, _ = k.shape
    _, Hq, n, _ = query.shape
    n_rep = Hq // H
    first = cache.sys_len + sink_frames * token_per_frame
    pos_k = torch.arange(L, device=k.device)
    pos_q = torch.arange(L - n, L, device=k.device)
    causal = pos_k.view(1, -1) <= pos_q.view(-1, 1)  # [n, L]
    kept = causal & (pos_k.view(1, -1) >= first)
    reach = (pos_q - first).clamp_min(1).float().view(-1, 1)
    dist = ((pos_q.view(-1, 1) - pos_k.view(1, -1)).float() / reach).masked_fill(~kept, 0.0)
    total, count = 0.0, 0
    for h in range(H):
        q = query[:, h * n_rep:(h + 1) * n_rep].float()  # [1, n_rep, n, D]
        logits = (q @ k[:, h:h + 1].float().transpose(-1, -2)) * scaling  # [1, n_rep, n, L]
        p = logits.masked_fill(~causal, float("-inf")).softmax(dim=-1).masked_fill(~kept, 0.0)
        mass = p.sum(dim=-1)  # [1, n_rep, n]
        d = (p * dist).sum(dim=-1) / mass
        valid = mass > 0
        total += float(d[valid].sum())
        count += int(valid.sum())
    return total / count if count else float("nan")


def distance_scores(cache, tap: QueryTap, token_per_frame: int, sink_frames: int = SINK_FRAMES) -> dict:
    """dist_topk scores of an uncompressed cache: {"scores": sink-removed distance per layer}"""
    scores = []
    for l, layer in enumerate(_plain_layers(cache)):
        _check_uncompressed(layer, l)
        query, scaling = tap.get(l)
        scores.append(sink_removed_distance(layer, query, scaling, token_per_frame, sink_frames))
    return {"scores": scores}


def transplant_fp16(old, new):
    """Move the FP16 state of an uncompressed cache into `new` (same layers / heads, other bits): fp_k, fp_v, seen,
    the frame grid and the eviction recorder"""
    old_layers, new_layers = _plain_layers(old), _plain_layers(new)
    if len(old_layers) != len(new_layers):
        raise ValueError(f"transplant_fp16: {len(old_layers)} vs {len(new_layers)} layers")
    for l, (a, b) in enumerate(zip(old_layers, new_layers)):
        _check_uncompressed(a, l)
        b.fp_k, b.fp_v, b.seen = a.fp_k, a.fp_v, a.seen
    new.frame_grid = old.frame_grid
    new.set_evict_recorder(old.evict_recorder)
    return new


def decision_record(method: str, budget: int, num_layers: int, selection: Optional[dict] = None,
                    details: Optional[dict] = None, **fields) -> dict:
    """Per-question log of the decision; without `selection`: the video had no compression (bits never used)"""
    record = {"method": method, "budget_low_layers": budget, "version": ADAPTIVE_VERSION}
    if selection is None:
        record.update(decision_step=None, layer_bits=None, low_bit_layers=None, n_2bit_layers=None, scores=None,
                      nonfinite_layers=[], fallback="no_compression")
    else:
        record.update(selection)
    record.update(details or {})
    record.update(fields)
    record["num_layers"] = num_layers
    return record
