"""CPU-only reference lookup and byte-constrained KIVI token matching."""

import json
from collections import Counter
from dataclasses import dataclass


def check_budget(kv_bytes, budget):
    if not isinstance(kv_bytes, int) or not isinstance(budget, int) or not 0 <= kv_bytes <= budget:
        raise ValueError(f"keep-match KV budget violation: {kv_bytes} B / {budget} B")


def cap_keep(proposed, target):
    """None is the original, uncapped path."""
    return proposed if target is None else min(proposed, target)


def compact_ranked_selection(ranked_groups, target, token_bytes, group_bytes, budget):
    """Return up to target rank indices per head within the shared live-group budget.

    Preserve the ranking's prefix if it fits. Otherwise prefer dense shared groups (minimum occupancy
    across heads), breaking ties by summed reciprocal rank, then group id. Within those groups retain
    the original pooled ranking. On shortfall, keep the largest common count that fits a prefix of
    that same group order. This is a deterministic feasibility heuristic, not an optimal knapsack.
    """
    _count(target)
    if not ranked_groups or token_bytes <= 0 or group_bytes <= 0:
        raise ValueError("keep-match needs heads and positive token/group bytes")
    check_budget(0, budget)
    target = min(target, min(len(head) for head in ranked_groups), budget // token_bytes)
    prefix_groups = {g for head in ranked_groups for g in head[:target]}
    if target * token_bytes + len(prefix_groups) * group_bytes <= budget:
        return [list(range(target)) for head in ranked_groups], False
    counts = [Counter(head) for head in ranked_groups]
    preference = Counter()
    for head in ranked_groups:
        for rank, group in enumerate(head):
            preference[group] += 1 / (rank + 1)
    groups = sorted(preference, key=lambda g: (-min(c[g] for c in counts), -preference[g], g))
    limit = (budget - target * token_bytes) // group_bytes
    allowed = set(groups[:limit])
    selected = [[i for i, g in enumerate(head) if g in allowed][:target] for head in ranked_groups]
    if any(len(head) != target for head in selected):
        # Freeing group bytes can make more tokens fit. Scan the fixed dense-group order once,
        # rather than repeatedly re-ranking candidates at smaller targets.
        available = [0] * len(counts)
        keep, best_limit = 0, 0
        for size, group in enumerate(groups, 1):
            remaining = budget - size * group_bytes
            if remaining < 0:
                break
            for h, count in enumerate(counts):
                available[h] += count[group]
            fit = min(target, min(available), remaining // token_bytes)
            if fit > keep:
                keep, best_limit = fit, size
        allowed = set(groups[:best_limit])
        selected = [[i for i, g in enumerate(head) if g in allowed][:keep] for head in ranked_groups]
        # Never underfill below what the original ranked prefix already supplied.
        live, prefix_fit = set(), 0
        for rank in range(target):
            live.update(head[rank] for head in ranked_groups)
            if (rank + 1) * token_bytes + len(live) * group_bytes > budget:
                break
            prefix_fit = rank + 1
        if prefix_fit >= keep:
            keep = prefix_fit
            selected = [list(range(keep)) for head in ranked_groups]
        target = keep
    live = {ranked_groups[h][i] for h, head in enumerate(selected) for i in head}
    check_budget(target * token_bytes + len(live) * group_bytes, budget)
    return selected, True


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"keep-match requires a nonnegative integer count, got {value!r}")
    return value


@dataclass(frozen=True)
class KeepTarget:
    question_id: str
    per_layer: tuple
    fp16_tokens: int
    system_tokens: int
    total_frames: int
    token_per_frame: int
    block_size: int
    compress_frame_num: int
    kv_budget_before_compress: int

    @classmethod
    def from_row(cls, row):
        qid = row.get("question_id")
        if qid is None or str(qid) == "":
            raise ValueError("keep-match reference needs question_id")
        layers = tuple(_count(v) for v in row["quant_tokens_per_head_per_layer"])
        if not layers or layers[0] != _count(row["quant_tokens_per_head"]):
            raise ValueError(f"keep-match inconsistent layer counts for {qid}")
        fields = {k: _count(row[k]) for k in ("fp16_tokens", "system_tokens", "total_frames", "token_per_frame",
                                             "block_size", "compress_frame_num", "kv_budget_before_compress")}
        if fields["fp16_tokens"] < fields["system_tokens"] or fields["token_per_frame"] == 0:
            raise ValueError(f"keep-match invalid FP16 tail for {qid}")
        if row.get("retained_tokens_per_head") != layers[0] + fields["fp16_tokens"]:
            raise ValueError(f"keep-match inconsistent retained count for {qid}")
        check_budget(row["kv_bytes"], row["kv_budget_before_compress"])
        if row.get("kv_budget_ok") is not True:
            raise ValueError(f"keep-match reference budget failed for {qid}")
        return cls(str(qid), layers, **fields)

    def final_compression_frame(self, recent_frames, group_size):
        """Recover the final FP16/quantized boundary, not any intermediate eviction decisions."""
        T = self.token_per_frame
        boundary = self.total_frames * T - (self.fp16_tokens - self.system_tokens)
        if boundary == 0 and not any(self.per_layer):
            return None  # reference never quantized any tokens
        frame = (boundary + T - 1) // T + recent_frames
        carry = (frame - recent_frames) * T - boundary
        if boundary < 0 or boundary % group_size or not 0 <= carry < group_size or frame > self.total_frames:
            raise ValueError(f"keep-match cannot recover final compression boundary for {self.question_id}")
        return frame

    def metadata(self, stats, budget):
        """Validate budget, per-layer caps and the unchanged FP16 tail; report any shortfall."""
        if budget != self.kv_budget_before_compress:
            raise ValueError(f"keep-match byte budget differs from reference for {self.question_id}")
        check_budget(stats["kv_bytes"], budget)
        actual = stats["quant_tokens_per_head_per_layer"]
        ok = (isinstance(actual, list) and len(actual) == len(self.per_layer)
              and all(type(got) is int and 0 <= got <= need for got, need in zip(actual, self.per_layer))
              and stats["quant_tokens_per_head"] == actual[0]
              and stats["fp16_tokens"] == self.fp16_tokens
              and stats["retained_tokens_per_head"] == actual[0] + self.fp16_tokens)
        if not ok:
            raise ValueError(f"keep-match final token mismatch for {self.question_id}: {actual} vs {self.per_layer}; "
                             f"FP16 {stats['fp16_tokens']} vs {self.fp16_tokens}")
        shortfall = [{"layer": layer, "need": need, "got": got}
                     for layer, (need, got) in enumerate(zip(self.per_layer, actual)) if got < need]
        return {"keep_match_target_tokens_per_head": self.per_layer[0],
                "keep_match_actual_tokens_per_head": stats["quant_tokens_per_head"],
                "keep_match_target_tokens_per_head_per_layer": list(self.per_layer),
                "keep_match_actual_tokens_per_head_per_layer": actual,
                "keep_match_target_fp16_tokens": self.fp16_tokens, "keep_match_ok": True,
                "keep_match_shortfall": shortfall, "keep_match_exact": not shortfall,
                "keep_match_short_tokens": sum(s["need"] - s["got"] for s in shortfall)}


class KeepReference:
    def __init__(self, path):
        self.targets = {}
        with open(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                target = KeepTarget.from_row(json.loads(line))
                if target.question_id in self.targets:
                    raise ValueError(f"duplicate keep-match question_id: {target.question_id}")
                self.targets[target.question_id] = target
        if not self.targets:
            raise ValueError("empty keep-match reference")

    def for_question(self, question_id):
        if question_id is None or str(question_id) not in self.targets:
            raise ValueError(f"missing keep-match reference question_id: {question_id}")
        return self.targets[str(question_id)]
