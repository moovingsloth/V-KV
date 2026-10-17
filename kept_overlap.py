"""Opt-in kept-token identity diagnostics; never used by the normal inference path."""

import time

import torch
from transformers import DynamicCache

from quant_kv import kv_cache_nbytes


def jaccard_per_layer(reference_ids, main_ids):
    """Mean set Jaccard over heads, then layers. IDs are unique within each head.

    Use sorted search rather than an N x N equality matrix for long video caches.
    The caller tracks vision IDs only (no system/text tokens).
    """
    per_layer = []
    for ref, main in zip(reference_ids, main_ids):
        ref = ref.sort(dim=-1).values.contiguous()
        main = main.sort(dim=-1).values.contiguous()
        if main.shape[-1] == 0:
            per_layer.append(1.0 if ref.shape[-1] == 0 else 0.0)
            continue
        slots = torch.searchsorted(main, ref)
        intersection = ((slots < main.shape[-1]) &
                        (main.gather(-1, slots.clamp(max=main.shape[-1] - 1)) == ref)).sum(-1)
        union = ref.shape[-1] + main.shape[-1] - intersection
        scores = torch.where(union > 0, intersection.double() / union.clamp(min=1), 1.0)
        per_layer.append(scores.mean().item())
    return sum(per_layer) / len(per_layer), per_layer


class KeptOverlapDiagnostic:
    """One question's independent FP16 stream and absolute vision-token identities.

    KeptKVLayer.fp16_kv() (also used by fp16_view) concatenates system, stored
    INT, FP16 residual, and appended block tokens. keep() takes sorted indices:
    its quantized prefix and FP16 suffix preserve that selection order, even
    with head_layers (ragged residuals). finalize() preserves the order too,
    including KIVI's FP16 group leftovers. Thus gather + append tracks exactly
    the candidates presented to process_kv_cache. Cache-order regression tests
    cover these cases without adding any bookkeeping to the production cache.
    """

    def __init__(self, num_layers, num_heads, sync):
        self.cache = DynamicCache()
        self.main_ids = [None] * num_layers
        self.reference_ids = [None] * num_layers
        self.num_heads = num_heads
        self.sync = sync
        self.reference_time = 0.0
        self.rounds = []
        self.final_per_layer = []
        self.reference_bytes = None
        self.reference_count = None

    def _timed_reference(self, fn):
        # Drain main-stream work before starting: none of it belongs to ref_time.
        self.sync()
        start = time.perf_counter()
        try:
            return fn()
        finally:
            self.sync()
            self.reference_time += time.perf_counter() - start

    def forward(self, model, inputs_embeds, position_ids, start_id, end_id, main_cache):
        def run():
            # Keep the main stream's random state even if a model uses randomness.
            with torch.random.fork_rng(), torch.inference_mode():
                outputs = model.model(inputs_embeds=inputs_embeds.clone(), position_ids=position_ids.clone(),
                                      past_key_values=self.cache, use_cache=True)
            self.cache = outputs.past_key_values

        self._timed_reference(run)
        new_ids = torch.arange(start_id, end_id, device=inputs_embeds.device).expand(self.num_heads, -1)
        for ids in (self.main_ids, self.reference_ids):
            for layer in range(len(ids)):
                ids[layer] = new_ids.clone() if ids[layer] is None else torch.cat([ids[layer], new_ids], dim=-1)
        # Validate per-head candidate counts, including independently stored heads.
        for layer, ids in zip(main_cache.layers, self.main_ids):
            for head in layer.head_layers or [layer]:
                if head.num_quant() + head.num_fp() - main_cache.sys_len != ids.shape[-1]:
                    raise RuntimeError("main cache candidate count differs from tracked token IDs")

    def compress(self, main_indices, select_fn, compress_kwargs):
        def select():
            with torch.random.fork_rng(), torch.inference_mode():
                return select_fn(past_key_values=self.cache, **dict(compress_kwargs, quantizer=None))

        self.cache, reference_indices = self._timed_reference(select)
        if main_indices is None or reference_indices is None:
            if main_indices is not None or reference_indices is not None:
                raise RuntimeError("reference compression schedule differs")
            return
        for ids, indices in ((self.main_ids, main_indices), (self.reference_ids, reference_indices)):
            if len(ids) != len(indices):
                raise RuntimeError("selection layer count differs from tracked token IDs")
            for layer, idx in enumerate(indices):
                # Sorted, unique selections are the cache's temporal-order contract.
                if not bool((idx[:, 1:] > idx[:, :-1]).all()):
                    raise RuntimeError("selected token indices must be sorted and unique")
                ids[layer] = ids[layer].gather(-1, idx.to(device=ids[layer].device, dtype=torch.long))
        if not all(a.shape == b.shape for a, b in zip(self.main_ids, self.reference_ids)):
            raise RuntimeError("main and reference retained token shapes differ")
        score, self.final_per_layer = jaccard_per_layer(self.reference_ids, self.main_ids)
        self.rounds.append(score)
        self.reference_bytes = kv_cache_nbytes(self.cache)
        self.reference_count = self.reference_ids[0].shape[-1]

    def stats(self):
        return {
            "kept_overlap_jaccard_rounds": self.rounds,
            "kept_overlap_jaccard_final": self.rounds[-1] if self.rounds else None,
            "kept_overlap_rounds": len(self.rounds),
            "kept_overlap_jaccard_final_per_layer": self.final_per_layer,
            "kept_overlap_ref_time_s": self.reference_time,
            "kept_overlap_ref_kv_bytes": self.reference_bytes,
            "kept_overlap_retained_vision_tokens_per_head_ref": self.reference_count,
        }


def overlap_summary(results):
    """Rebuild from per-question rows, including resumed questions and merged shards."""
    rows = [r for r in results if "kept_overlap_rounds" in r]
    finals = [r["kept_overlap_jaccard_final"] for r in rows if r["kept_overlap_jaccard_final"] is not None]
    videos = {}
    for row in rows:
        videos.setdefault(str(row["video_name"]), [])
        if row["kept_overlap_jaccard_final"] is not None:
            videos[str(row["video_name"])].append(row["kept_overlap_jaccard_final"])
    rounds = [[] for _ in range(max((r["kept_overlap_rounds"] for r in rows), default=0))]
    rounds_by_video = [{} for _ in rounds]
    for row in rows:
        for index, value in enumerate(row["kept_overlap_jaccard_rounds"]):
            rounds[index].append(value)
            rounds_by_video[index].setdefault(str(row["video_name"]), []).append(value)
    video_means = {video: sum(values) / len(values) if values else None for video, values in videos.items()}
    video_finals = [value for value in video_means.values() if value is not None]
    return {
        "kept_overlap_diag": True,
        "n_questions": len(rows),
        "n_videos": len(videos),
        "mean_jaccard_final": sum(finals) / len(finals) if finals else None,
        "min_jaccard_final": min(finals) if finals else None,
        "mean_jaccard_per_round": [sum(values) / len(values) for values in rounds],
        "n_questions_per_round": [len(values) for values in rounds],
        "per_video_mean_jaccard_final": video_means,
        "mean_jaccard_final_per_video_mean": sum(video_finals) / len(video_finals) if video_finals else None,
        "mean_jaccard_per_round_by_video": [sum(sum(values) / len(values) for values in by_video.values())
                                             / len(by_video) for by_video in rounds_by_video],
        "note": "diagnostic run: prefill_time and GPU peak include the FP16 reference stream; "
                "compress_overhead_pct is skewed by reference work in its prefill_time denominator. "
                "Round 1 is ~1.0 on GPU (exactly 1.0 on CPU tests); any shortfall in round 1 is "
                "attention-kernel numerics (flash_attn in QuantKVLayer.attend vs HF flash_attention_2), "
                "not quantization. All questions of one video share the same prefill, so their overlap "
                "values are identical.",
    }
