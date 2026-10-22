"""VaN unit ranking shared by FP16 eviction and packed INT KV storage."""

import torch


def validate_van_options(granularity="token", segment_frames=1, agg="mean"):
    if granularity not in ("token", "frame", "segment"):
        raise ValueError("van_granularity must be token, frame or segment")
    if agg not in ("mean", "max", "sum"):
        raise ValueError("van_agg must be mean, max or sum")
    if not isinstance(segment_frames, int) or segment_frames < 1:
        raise ValueError("van_segment_frames must be an integer >= 1")


def aggregate_van(scores, positions, token_per_frame, granularity, segment_frames=1, agg="mean"):
    """Broadcast unit scores to candidates; preserve frame IDs through sparse INT evictions.

    Last axis is candidates, all other axes are independent heads/layers. Segment
    zero starts at the first frame in this candidate window (shared across heads).
    """
    validate_van_options(granularity, segment_frames, agg)
    if token_per_frame < 1:
        raise ValueError("token_per_frame must be >= 1")
    if scores.shape != positions.shape:
        raise ValueError("VaN scores and candidate positions must have the same shape")
    if granularity == "token" or scores.numel() == 0:
        return scores
    frames = positions.long() // token_per_frame
    units = (frames - frames.min()) // (segment_frames if granularity == "segment" else 1)
    broadcast = torch.empty_like(scores, dtype=torch.float32)
    for row, ids, out in zip(scores.reshape(-1, scores.shape[-1]),
                             units.reshape(-1, units.shape[-1]),
                             broadcast.reshape(-1, broadcast.shape[-1])):
        unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        # Accumulate FP16 norms in FP32 to avoid overflowing a large segment sum.
        values = row.float()
        reduced = values.new_zeros(unique.numel())
        if agg == "max":
            reduced.fill_(-float("inf"))
            reduced.scatter_reduce_(0, inverse, values, reduce="amax", include_self=True)
        else:
            reduced.scatter_add_(0, inverse, values)
            if agg == "mean":
                reduced /= torch.bincount(inverse, minlength=reduced.numel())
        out.copy_(reduced[inverse])
    return broadcast


def select_van_units(scores, keep, positions, token_per_frame, granularity="token",
                     segment_frames=1, agg="mean", protected=None):
    """Ranking prefix of exactly `keep` tokens, with TaR tokens first and intact.

    Rank whole units by their broadcast score, break unit ties by temporal unit
    ID, then order tokens within each unit by token VaN. A prefix therefore cuts
    at most one VaN unit. `protected` marks the unchanged token-level TaR picks.
    """
    validate_van_options(granularity, segment_frames, agg)
    if not 0 <= keep <= scores.shape[-1]:
        raise ValueError(f"VaN token budget {keep} outside [0, {scores.shape[-1]}]")
    if granularity == "token":
        combined = scores if protected is None else scores.masked_fill(protected, float("inf"))
        return combined.topk(keep, dim=-1).indices
    if protected is None:
        protected = torch.zeros_like(scores, dtype=torch.bool)
    if protected.shape != scores.shape or bool((protected.sum(dim=-1) > keep).any()):
        raise ValueError("TaR tokens exceed the VaN selection budget")
    pooled = aggregate_van(scores.float(), positions, token_per_frame, granularity, segment_frames, agg)
    frames = positions.long() // token_per_frame
    units = (frames - frames.min()) // (segment_frames if granularity == "segment" else 1) if frames.numel() else frames
    # Stable sorts from least to most significant key. Unit ID separates units
    # with tied aggregate scores, so top-k cannot interleave tied units.
    order = scores.argsort(dim=-1, descending=True, stable=True)
    for key, descending in ((units, False), (pooled, True), (protected.to(torch.int8), True)):
        rank = key.gather(-1, order).argsort(dim=-1, descending=descending, stable=True)
        order = order.gather(-1, rank)
    return order[..., :keep]


def check_van_budget(actual, budget):
    if actual > budget:
        raise ValueError(f"KV budget overflow: {actual} bytes > {budget} bytes")
