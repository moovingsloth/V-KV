"""
Qwen2-VL Inference with Integrated Vision-LLM Block Processing

This module integrates vision encoding and LLM block processing:
- Instead of encoding all video frames at once, we process them block by block
- Each block: Vision Tower (partial frames) -> Vision Tokens -> LLM Forward -> KV Compression
"""

import os
import json
from collections import Counter
import torch
import time
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers import DynamicCache
from qwen_vl_utils import process_vision_info
import argparse
import subprocess

# Import utilities
from kvcache_utils import process_kv_cache
from kept_overlap import KeptOverlapDiagnostic, overlap_summary
from quant_kv import (QuantizedKVCache, KeptKVCache, KeptKVQuantizer, FakeQuantEviction, install_quant_attention,
                      tar_share_of_past, dynamic_cache_stats, kv_cache_nbytes, load_oscar_rotations, OSCAR_CLIP_K, OSCAR_CLIP_V,
                      OSCAR_K_ROTATION, OSCAR_V_ROTATION, CORE_METHODS, QUANTIZERS, KIVI_GROUP, KIVI_RESIDUAL)
from dataset_utils import EvalDataset, format_question, extract_answer, get_default_data_path


def git_repo_state(path=None):
    """Return {commit, dirty} for path (default: this file's repo). Empty commit if not a git tree."""
    root = path or os.path.dirname(os.path.abspath(__file__))
    head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True)
    return {
        "commit": head.stdout.strip() if head.returncode == 0 else "",
        "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else False,
    }


GIB = 2 ** 30
MIB = 2 ** 20
EFFICIENCY_KEYS = ["peak_mem_allocated_gib", "peak_mem_reserved_gib", "prefill_time", "decode_time",
                   "inference_time", "decode_tokens", "decode_tok_per_s",
                   "retained_vision_tokens_per_head", "quant_tokens_per_head", "fp16_tokens", "kv_bytes",
                   "max_kv_bytes_before_compress", "max_kv_bytes_after_compress", "kv_mb", "kv_mb_peak",
                   "kv_bytes_if_fp16", "kv_bytes_if_quantized", "compress_time_s", "compress_overhead_pct"]
# --decode_bench_tokens fields (OfflineVideoEval._decode_bench), aggregated apart from EFFICIENCY_KEYS when present
DECODE_BENCH_KEYS = ["decode_bench_tokens", "decode_bench_time_s", "decode_bench_tok_per_s",
                     "decode_bench_step_ms_mean", "decode_bench_step_ms_p50", "decode_bench_step_ms_p90",
                     "decode_bench_step_ms_first"]


def _compute_accuracy(stats_dict):
    """Compute accuracy from stats dict with correct/total counts"""
    return {k: v["correct"] / v["total"] if v["total"] > 0 else 0 for k, v in stats_dict.items()}


def _create_summary(stats_dict):
    """Create detailed summary with accuracy, counts, and percentage"""
    return {
        k: {
            "accuracy": v["correct"] / v["total"] if v["total"] > 0 else 0.0,
            "correct": v["correct"],
            "total": v["total"],
            "percentage": f"{v['correct'] / v['total'] * 100:.2f}%" if v["total"] > 0 else "0.00%"
        }
        for k, v in stats_dict.items()
    }


def _efficiency_summary(results):
    """Mean of the per-sample efficiency fields (max for peak memory) over the samples that have them"""
    summary = {"num_samples": len(results)}
    for key in EFFICIENCY_KEYS:
        values = [r[key] for r in results if r.get(key) is not None]
        if not values:
            continue
        summary[key] = max(values) if key.startswith("peak_mem") else sum(values) / len(values)
    timed = [r for r in results if r.get("decode_tokens") is not None and (r.get("decode_time") or 0) > 0]
    if timed:
        summary["decode_tok_per_s_total"] = sum(r["decode_tokens"] for r in timed) / sum(
            r["decode_time"] for r in timed)
    # Only for --decode_bench_tokens rows, so that the other runs' efficiency.json stays as before
    for key in DECODE_BENCH_KEYS:
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            summary[key] = sum(values) / len(values)
    benched = [r for r in results if (r.get("decode_bench_time_s") or 0) > 0]
    if benched:
        summary["decode_bench_tok_per_s_total"] = sum(r["decode_bench_tokens"] for r in benched) / sum(
            r["decode_bench_time_s"] for r in benched)
    commits = {r["git_commit"] for r in results if r.get("git_commit") is not None}
    if commits:
        summary["git_commit"] = next(iter(commits)) if len(commits) == 1 else None
    return summary


def summarize_results(results, dataset_name, experiment_config):
    """Accuracy statistics (overall / task type / VideoMME duration) and efficiency summary of per-sample results"""
    task_type_stats = {}
    duration_stats = {"short": {"correct": 0, "total": 0},
                      "medium": {"correct": 0, "total": 0},
                      "long": {"correct": 0, "total": 0}}
    for result in results:
        task_type = result["task_type"]
        task_type_stats.setdefault(task_type, {"correct": 0, "total": 0})
        task_type_stats[task_type]["total"] += 1
        task_type_stats[task_type]["correct"] += int(result["is_correct"])
        duration = result.get("duration")
        if dataset_name == "videomme" and duration in duration_stats:
            duration_stats[duration]["total"] += 1
            duration_stats[duration]["correct"] += int(result["is_correct"])

    total_count = len(results)
    correct_count = sum(int(r["is_correct"]) for r in results)
    final_results = {
        "results": results,
        "accuracy_statistics": {
            "overall_accuracy": correct_count / total_count if total_count > 0 else 0,
            "total_questions": total_count,
            "total_correct": correct_count,
            "task_type_accuracy": _compute_accuracy(task_type_stats),
            "task_type_details": task_type_stats,
            "type_wise_summary": _create_summary(task_type_stats)
        },
        "efficiency": {"overall": _efficiency_summary(results)},
        "experiment_config": experiment_config
    }

    if dataset_name == "videomme":
        final_results["accuracy_statistics"]["duration_accuracy"] = _compute_accuracy(duration_stats)
        final_results["accuracy_statistics"]["duration_details"] = duration_stats
        final_results["accuracy_statistics"]["duration_wise_summary"] = _create_summary(duration_stats)
        for duration in duration_stats:
            final_results["efficiency"][duration] = _efficiency_summary(
                [r for r in results if r.get("duration") == duration])

    return final_results


def save_results(final_results, dataset_name, output_path):
    """Save results.json (everything), accuracy.json (compatible format) and efficiency.json"""
    os.makedirs(output_path, exist_ok=True)

    # Save detailed results
    with open(os.path.join(output_path, "results.json"), 'w') as f:
        json.dump(final_results, f, indent=2)

    # Save simple accuracy results (compatible format)
    stats = final_results["accuracy_statistics"]
    if dataset_name == "videomme":
        simple_results = {"average_acc": stats["overall_accuracy"], **stats.get("duration_accuracy", {})}
    elif "mlvu" in dataset_name or "lvb" in dataset_name:
        task_acc = stats["task_type_accuracy"]
        simple_results = {**task_acc, "Acc": sum(task_acc.values()) / len(task_acc) if task_acc else 0}
    else:
        simple_results = {"acc": stats["overall_accuracy"]}

    repo = git_repo_state()
    simple_results["git_commit"] = repo["commit"]
    simple_results["git_dirty"] = repo["dirty"]
    with open(os.path.join(output_path, "accuracy.json"), 'w') as f:
        json.dump(simple_results, f, indent=2)
    with open(os.path.join(output_path, "efficiency.json"), 'w') as f:
        json.dump(final_results["efficiency"], f, indent=2)

    if final_results["experiment_config"].get("kept_overlap_diag"):
        with open(os.path.join(output_path, "kept_overlap.json"), "w") as f:
            json.dump(overlap_summary(final_results["results"]), f, indent=2)

    return output_path


def shard_by_video(data, num_shards, shard_index):
    """Deal whole videos round-robin, so all questions of a video (and its dump file) land in one shard"""
    video_order = {}
    for item in data:
        video_order.setdefault(item["video"], len(video_order))
    return [item for item in data if video_order[item["video"]] % num_shards == shard_index]


def read_video_list(path):
    """video_name per line (blank lines and # comments skipped), in file order without duplicates"""
    with open(path) as f:
        names = [line.split("#", 1)[0].strip() for line in f]
    return list(dict.fromkeys(name for name in names if name))


def filter_by_video_list(data, names):
    """(samples whose str(video_name) is in names, listed names without a sample)"""
    wanted = set(names)
    kept = [item for item in data if str(item["video_name"]) in wanted]
    found = {str(item["video_name"]) for item in kept}
    return kept, [name for name in names if name not in found]


def parse_question_ids(text):
    """--question_ids "592-1,605-1" -> ["592-1", "605-1"] (blanks skipped, in order without duplicates)"""
    return list(dict.fromkeys(qid.strip() for qid in text.split(",") if qid.strip()))


def filter_by_question_ids(data, question_ids):
    """(samples whose str(question_id) is in question_ids, listed ids without a sample)"""
    wanted = set(question_ids)
    kept = [item for item in data if item.get("question_id") is not None and str(item["question_id"]) in wanted]
    found = {str(item["question_id"]) for item in kept}
    return kept, [qid for qid in question_ids if qid not in found]


def _percentile(values, q):
    """q-th percentile of the sorted values, linear interpolation between ranks (numpy's default)"""
    pos = (len(values) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def decode_bench_stats(step_seconds):
    """Per-question --decode_bench_tokens fields from the wall time (s) of each step. Time and tok/s cover every step;
    the step mean / p50 / p90 cover the steps after the first (warm-up, decode_bench_step_ms_first), or the only one"""
    ms = [t * 1000 for t in step_seconds]
    steady = sorted(ms[1:] or ms)
    total = sum(step_seconds)
    return {
        "decode_bench_tokens": len(ms),
        "decode_bench_time_s": total,
        "decode_bench_tok_per_s": len(ms) / total if total > 0 else None,
        "decode_bench_step_ms_mean": sum(steady) / len(steady),
        "decode_bench_step_ms_p50": _percentile(steady, 50),
        "decode_bench_step_ms_p90": _percentile(steady, 90),
        "decode_bench_step_ms_first": ms[0],
    }


def resume_key(video_path, question, question_id=None, choices=None):
    """Identity of a question for resuming: its question_id, else its candidates (MLVU repeats question text on a
    video with other candidates, e.g. ego Q950 / Q937)"""
    if question_id is not None:
        return (video_path, question, "id", str(question_id))
    if choices is not None:
        return (video_path, question, "choices", tuple(choices) if isinstance(choices, (list, tuple)) else choices)
    return (video_path, question)


def item_resume_key(data_item):
    return resume_key(data_item["video"], data_item["questions"], data_item.get("question_id"),
                      data_item.get("choices"))


def finished_keys(results):
    """(resume keys of finished rows, count of legacy rows per (video_path, question)); rows written before
    question_id was stored have no question_id field"""
    done, legacy = set(), Counter()
    for r in results:
        if "question_id" in r:
            done.add(resume_key(r["video_path"], r["question"], r["question_id"], r.get("choices")))
        else:
            legacy[(r["video_path"], r["question"])] += 1
    return done, legacy


def is_finished(data_item, done, legacy):
    """Whether data_item already has a result. A legacy row stands for the first item, in dataset order, with its
    (video_path, question): the old resume key ran that one and skipped the later ones, so those run now"""
    if item_resume_key(data_item) in done:
        return True
    pair = (data_item["video"], data_item["questions"])
    if legacy[pair] > 0:
        legacy[pair] -= 1
        return True
    return False


class OfflineVideoEval:
    """
    Offline Video Understanding Evaluation
    
    Features:
    - Vision encoding and LLM block processing are integrated
    - Each block processes: raw pixels -> vision tower -> vision tokens -> LLM -> KV compression
    """
    
    # Class constants
    MAX_GEN_TOKENS = 300
    DEFAULT_EOS_TOKEN_ID = 151645
    DEFAULT_MAX_PIXELS = 128 * 28 * 28
    VIDEO_FORMATS = [".mp4", ".avi", ".mov", ".mkv"]
    
    def __init__(self, model_path, max_frames_num=32, block_size=-1, compress_frame_num=0,
                 compression_method="uniform", tar_ratio=0.5, query_ratio=0.25, adaptive_pooling=False,
                 load_dumped=False, per_frame=False, verbose=False, kv_bits=16, recent_fp16_frames=None,
                 low_mem_prefill="auto", key_channel_norm=True, attn_q_chunk=1024, attn_k_tile=4096,
                 video_max_pixels=DEFAULT_MAX_PIXELS, video_total_pixels=0, kv_budget=0, compress_ratio=0.75,
                 coverage_time_bin=1, coverage_space_block=2, dump_positions=0,
                 kept_kv_bits=16, kv_quantizer="minmax", oscar_rotation_dir=None, oscar_clip_k=OSCAR_CLIP_K,
                 oscar_clip_v=OSCAR_CLIP_V, oscar_center_keys=True, fake_quant_bits=0, kivi_residual=KIVI_RESIDUAL,
                 tar=True, van=True, uniform_select=False, model=None, processor=None, kivi_group_size=KIVI_GROUP,
                 compress_timer=True, equal_bytes=False, kept_kv_storage="auto", kept_overlap_diag=False,
                 decode_bench_tokens=0, question_ids=None):
        """
        Initialize OfflineVideoEval class for Qwen2VL inference on video benchmarks
        
        Args:
            model_path: Path to the Qwen2VL model
            max_frames_num: Maximum number of frames to sample from video
            block_size: Size of blocks for block processing (-1 for no blocking)
            compress_frame_num: Number of frames to compress in kv cache
            compression_method: Method for KV cache compression
            tar_ratio: Ratio for tar vs other methods
            query_ratio: Ratio of query frames for tar method
            adaptive_pooling: Whether to use adaptive pooling (with kv_bits 4 / 2: of the VaN of the dequantized tokens,
                at their positions in the video; quant_kv.QuantKVLayer._pool_van)
            load_dumped: Whether to load dumped preprocessed inputs if available
            per_frame: Whether to select complete frames (for val_norm method)
            kv_bits: 16 = FP16 eviction (original); 4 / 2 = keep selected past tokens in INT4 / INT2.
                With 4 / 2, block_size and compress_frame_num are FP16-equivalent byte budgets before / after
                compression.
            recent_fp16_frames: Most recent frames kept in FP16 (and used as TaR queries) when kv_bits < 16.
                Default: int(query_ratio * block_size), the query frames the original always keeps.
            low_mem_prefill: "on" keeps the video pixels on CPU and uploads them block by block
                (prefill never computes logits). "auto" = on iff kv_bits < 16.
            key_channel_norm: Quantize keys after per-channel mean/std normalization (fixed at the first compression)
            attn_q_chunk, attn_k_tile: Query chunk and dequantized key tile sizes of the quantized attention
            model, processor: Already loaded model and processor (skips loading from model_path)
            video_max_pixels: Per-frame pixel cap passed to qwen-vl-utils (0: leave it to qwen-vl-utils)
            video_total_pixels: Per-video pixel budget passed to qwen-vl-utils (0: qwen-vl-utils default)
            kv_budget: KV cache budget M in vision tokens; if > 0, block_size = M // tokens per frame
                per video and compress_frame_num = compress_ratio * block_size (overrides both)
            compress_ratio: |C| / |M| used with kv_budget
            coverage_time_bin, coverage_space_block: Cells of infinipot-v-coverage(-rand): time bins of this many
                frames x squares of this many tokens per side
            dump_positions: Save the kept token positions after prefill for this many videos (kv_bits < 16) to
                <output>/positions/<video>.pt, for scripts/kv_coverage.py
            kept_kv_bits: 16 = FP16 (original); 4 / 2 = FP16 eviction unchanged (same tokens kept), but every kept
                vision token is stored in INT4 / INT2, the last block too before the question (kv_bits must be 16;
                docs/kept_kv_real.md)
            kept_kv_storage: kept_kv_bits < 16: "simulated" (quant_kv.KeptKVQuantizer: the dequantized values in a
                DynamicCache, minmax only), "real" (quant_kv.KeptKVCache: INT codes + scales in memory, attention
                dequantizes tile by tile) or "auto" = simulated for minmax (its earlier results stay reproducible),
                real for kivi / oscar
            kv_quantizer: "minmax" (groups of 64, key channel normalization), "oscar" (OSCAR rotation + clipping,
                quant_kv.oscar_quantize) or "kivi" (KIVI: keys per channel over groups of 32 tokens, values per token
                in groups of 32, >= 128 most recent tokens FP16; docs/kivi_int4.md) for the INT storage (kv_bits < 16),
                kept_kv_bits or the fake quantization (fake_quant_bits not "kivi")
            oscar_rotation_dir: Directory with the OSCAR rotations (k_rotation_qqt_r_h_pbr.pt,
                v_rotation_sst_r_h_pbr.pt from scripts/oscar_calibrate.py)
            oscar_clip_k, oscar_clip_v: OSCAR per-row clip ratios (quantile of |x|) for keys / values
            oscar_center_keys: Subtract the per-channel key mean (fixed at the first compression) before the OSCAR
                rotation; False = OSCAR as published
            fake_quant_bits: 2 / 4 with kv_bits 16: keep FP16 eviction unchanged but pass every kept token older than
                the recent_fp16_frames through quantize -> dequantize once (equal-token control, quant_kv.FakeQuantEviction)
            kivi_residual: kv_quantizer "kivi": at least this many most recent tokens stay FP16 (KIVI's residual,
                rounded up to whole frames; subsumed by recent_fp16_frames when those cover as many tokens)
            kivi_group_size: kv_quantizer "kivi": tokens per key group (per-channel key statistics) = values per
                value group (per-token value statistics); KIVI's default 32. Must divide head_dim
            tar, van: InfiniPot-V ranking components of the INT KV path (kv_bits 4 / 2, compression_method
                infinipot-v; ablations, ABLATION_NOTES.md). tar=False: the whole past budget by VaN (pooled with
                adaptive_pooling); van=False: the whole past budget by TaR (adaptive_pooling has no VaN to pool)
            uniform_select: INT KV path: keep the same byte budget of past tokens uniformly spaced over the candidates,
                without scores (quant_kv method "uniform"; adaptive_pooling has no effect)
            equal_bytes: INT KV path (kv_bits 4 / 2): when the last compression before the final block keeps every
                candidate and leaves bytes of the budget unused (tokens evicted earlier cannot come back), keep the
                frames before the recent ones FP16 instead of quantizing them, as many as the final block leaves room
                for (QuantizedKVCache.fill_recent_frames). The cache then ends near budget_pre like FP16 eviction
                instead of below it. Changes no selection: it only applies where nothing is evicted
            compress_timer: Time the compression calls (TaR, VaN, pooling, quantization) between
                torch.cuda.synchronize() calls; per question compress_time_s and compress_overhead_pct (% of prefill)
            kept_overlap_diag: Run a separate FP16 reference stream and log kept-token set Jaccard. Only for
                real kept storage without adaptive pooling. Diagnostic prefill time / GPU peaks include both streams.
            decode_bench_tokens: > 0: once each question's answer, its timings and GPU peaks are recorded, run this
                many more forced greedy decode steps (EOS ignored) on the answer's cache, timed one by one
                (decode_bench_* fields; block path only). 0 = off
            question_ids: Question ids main() filtered the dataset to (--question_ids); only recorded in
                experiment_config. None = no filter
        """
        if decode_bench_tokens < 0:
            raise ValueError(f"decode_bench_tokens must be non-negative, got {decode_bench_tokens}")
        if decode_bench_tokens and not (kv_budget > 0 or (block_size > 0 and (
                compress_frame_num > 0 or compression_method == "none"))):
            raise ValueError("decode_bench_tokens continues the block path's decode; it needs block_size and "
                             "compress_frame_num (or kv_budget)")
        self.decode_bench_tokens = decode_bench_tokens
        self._decode_bench_state = None
        self.question_ids = question_ids
        if kept_overlap_diag:
            real_storage = kept_kv_storage == "real" or (kept_kv_storage == "auto" and kv_quantizer in ("kivi", "oscar"))
            if kv_bits != 16 or kept_kv_bits not in (4, 2) or not real_storage:
                raise ValueError("kept_overlap_diag requires kv_bits 16, kept_kv_bits 4 or 2, kept_kv_storage real")
            if adaptive_pooling:
                raise ValueError("kept_overlap_diag cannot identify tokens merged by adaptive_pooling")
            if compression_method == "none":
                raise ValueError("kept_overlap_diag requires compression_method other than none")
        self.kept_overlap_diag = kept_overlap_diag
        if kv_bits not in (16, 4, 2):
            raise ValueError(f"kv_bits must be 16, 4 or 2, got {kv_bits}")
        if low_mem_prefill not in ("auto", "on", "off"):
            raise ValueError(f"low_mem_prefill must be auto, on or off, got {low_mem_prefill}")
        if equal_bytes and kv_bits == 16:
            raise ValueError("equal_bytes fills the INT KV path's byte budget; use it with kv_bits 4 or 2")
        self.equal_bytes = equal_bytes
        if kv_bits < 16 and kv_budget:
            raise NotImplementedError("kv_budget sets block_size per video; it is not supported with kv_bits < 16")
        if kv_bits == 16 and (compression_method in CORE_METHODS or dump_positions):
            raise NotImplementedError(f"{compression_method} and dump_positions need kv_bits 4 or 2")
        if coverage_time_bin < 1 or coverage_space_block < 1:
            raise ValueError("coverage_time_bin and coverage_space_block must be >= 1")
        self.coverage_time_bin, self.coverage_space_block = coverage_time_bin, coverage_space_block
        self.dump_positions = dump_positions
        self.last_positions = None
        if kept_kv_bits not in (16, 4, 2):
            raise ValueError(f"kept_kv_bits must be 16, 4 or 2, got {kept_kv_bits}")
        if kept_kv_bits < 16 and kv_bits < 16:
            raise ValueError("kept_kv_bits quantizes the FP16 eviction path; use it with kv_bits 16")
        if fake_quant_bits not in (0, 2, 4):
            raise ValueError(f"fake_quant_bits must be 0, 2 or 4, got {fake_quant_bits}")
        if fake_quant_bits and kv_bits < 16:
            raise ValueError("fake_quant_bits simulates quantization in the FP16 path; use it with kv_bits 16")
        if fake_quant_bits and kept_kv_bits < 16:
            raise ValueError("fake_quant_bits and kept_kv_bits both quantize the FP16 eviction path; use one")
        if kv_quantizer not in QUANTIZERS:
            raise ValueError(f"kv_quantizer must be one of {', '.join(QUANTIZERS)}, got {kv_quantizer}")
        if kv_quantizer == "kivi" and fake_quant_bits:
            raise NotImplementedError("kv_quantizer kivi supports the INT storage (kv_bits 4 / 2, kept_kv_bits) only")
        if kivi_group_size != KIVI_GROUP and kv_quantizer != "kivi":
            raise ValueError(f"kivi_group_size applies to kv_quantizer kivi only, got {kv_quantizer}")
        if kivi_group_size < 1:
            raise ValueError(f"kivi_group_size must be positive, got {kivi_group_size}")
        if kv_quantizer == "oscar" and not oscar_rotation_dir:
            raise ValueError("kv_quantizer oscar needs oscar_rotation_dir")
        if kept_kv_storage not in ("auto", "simulated", "real"):
            raise ValueError(f"kept_kv_storage must be auto, simulated or real, got {kept_kv_storage}")
        if kept_kv_storage == "auto":
            kept_kv_storage = "simulated" if kv_quantizer == "minmax" else "real"
        if kept_kv_bits < 16 and kept_kv_storage == "simulated" and kv_quantizer != "minmax":
            raise NotImplementedError("kept_kv_storage simulated (KeptKVQuantizer) supports kv_quantizer minmax only")
        self.kept_kv_storage = kept_kv_storage if kept_kv_bits < 16 else None
        if self.kept_kv_storage == "real":
            if recent_fp16_frames is not None and recent_fp16_frames < 0:
                raise ValueError("recent_fp16_frames must be non-negative")
            if kv_quantizer == "kivi" and kivi_residual < 0:
                raise ValueError("kivi_residual must be non-negative")
        if not (tar and van) or uniform_select:
            if kv_bits == 16:
                raise NotImplementedError("tar / van / uniform_select apply to the INT KV path (kv_bits 4 / 2); "
                                          "with kv_bits 16 use tar_ratio 0 / 1 or compression_method uniform")
            if compression_method != "infinipot-v":
                raise ValueError(f"tar / van / uniform_select ablate compression_method infinipot-v, "
                                 f"got {compression_method}")
            if not (tar or van):
                raise ValueError("tar and van cannot both be off; use uniform_select for selection without scores")
            if uniform_select and not (tar and van):
                raise ValueError("uniform_select does not score tokens; leave tar and van on with it")
        self.tar, self.van, self.uniform_select = tar, van, uniform_select
        if adaptive_pooling and kv_bits < 16 and (not van or uniform_select):
            print("Note: adaptive pooling pools the VaN scores; with van off / uniform_select it has no effect")
        self.kept_kv_bits = kept_kv_bits
        self.kv_bits = kv_bits
        self.fake_quant_bits = fake_quant_bits
        self.kv_quantizer = kv_quantizer
        self.oscar_rotation_dir = oscar_rotation_dir
        self.oscar_clip_k, self.oscar_clip_v = oscar_clip_k, oscar_clip_v
        self.oscar_center_keys = oscar_center_keys
        self.kivi_residual = kivi_residual
        self.kivi_group_size = kivi_group_size
        self._recent_fp16_frames_explicit = recent_fp16_frames is not None
        self.recent_fp16_frames = (int(query_ratio * block_size) if recent_fp16_frames is None
                                   else recent_fp16_frames)
        self.low_mem = low_mem_prefill == "on" or (low_mem_prefill == "auto" and kv_bits < 16)
        self.key_channel_norm = key_channel_norm
        self.attn_q_chunk = attn_q_chunk
        self.attn_k_tile = attn_k_tile
        self.last_stats = {}
        self.last_block_log = []
        self.compress_timer = compress_timer
        self.compress_time_s = 0.0
        self.model_path = model_path
        self.max_frames_num = max_frames_num
        self.block_size = block_size
        self.compress_frame_num = compress_frame_num
        self.compression_method = compression_method
        self.tar_ratio = tar_ratio
        self.query_ratio = query_ratio
        self.adaptive_pooling = adaptive_pooling
        self.load_dumped = load_dumped
        self.per_frame = per_frame
        self.video_max_pixels = video_max_pixels
        self.video_total_pixels = video_total_pixels
        self.kv_budget = kv_budget
        self.compress_ratio = compress_ratio
        self.model = model
        self.processor = processor
        self.verbose = verbose

        # Initialize model
        if self.model is None:
            self._initialize_model()
        if self.kv_bits < 16 or self.kept_kv_storage == "real":
            install_quant_attention()
        self.oscar_rot_k = self.oscar_rot_v = None
        if self.kv_quantizer == "oscar":
            num_layers, _, head_dim = self._kv_shape()
            self.oscar_rot_k = load_oscar_rotations(os.path.join(oscar_rotation_dir, OSCAR_K_ROTATION),
                                                    num_layers, head_dim)
            self.oscar_rot_v = load_oscar_rotations(os.path.join(oscar_rotation_dir, OSCAR_V_ROTATION),
                                                    num_layers, head_dim)
        self.weights_mem_gib = torch.cuda.memory_allocated() / GIB if torch.cuda.is_available() else None
    
    def _print(self, message):
        if self.verbose:
            print(f">>> {message}", flush=True)

    def _initialize_model(self):
        """Initialize the Qwen2VL model and processor"""
        self._print("Loading Qwen2VL model...")
        if "2.5-vl" in self.model_path.lower():
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path, 
                dtype="auto", 
                device_map="auto", 
                attn_implementation="flash_attention_2"
            )
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path, 
                dtype="auto", 
                device_map="auto", 
                attn_implementation="flash_attention_2"
            )
        
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self._print("Model loaded successfully!")
    
    def load_dataset(self, dataset_name, data_path):
        """
        Load dataset using EvalDataset class
        
        Args:
            dataset_name: Name of dataset ('videomme', 'mlvu', 'lvb', 'egoschema')
            data_path: Path to dataset
            
        Returns:
            EvalDataset instance
        """
        if data_path is None:
            data_path = get_default_data_path(dataset_name)
        
        self._print(f"Loading dataset: {dataset_name} from {data_path}")
        dataset = EvalDataset(data_path=data_path, dataset=dataset_name)
        self._print(f"Dataset loaded: {len(dataset)} samples")
        
        return dataset
    
    def _get_dump_path(self, video_path):
        """Generate dump path for preprocessed inputs: <root>/video/<...> -> <root>/video_sampled_qwen_<frames>/<...>"""
        head, sep, tail = video_path.rpartition("/video/")
        dump_dir = f"video_sampled_qwen_{self.max_frames_num}"
        if self.video_max_pixels != self.DEFAULT_MAX_PIXELS or self.video_total_pixels:
            dump_dir += f"_maxpx{self.video_max_pixels}_totpx{self.video_total_pixels}"
        dump_path = f"{head}/{dump_dir}/{tail}" if sep else video_path
        for fmt in self.VIDEO_FORMATS:
            if dump_path.endswith(fmt):
                return dump_path.replace(fmt, ".pt")
        return dump_path + ".pt"
    
    def _load_or_process_video(self, messages, text, dump_path, is_first_sample):
        """
        Load preprocessed video inputs or process from scratch
        
        Returns:
            Preprocessed inputs tensor
        """
        # Try loading cached inputs
        if self.load_dumped and os.path.exists(dump_path):
            if is_first_sample:
                self._print("Loading dumped preprocessed inputs...")
            start_time = time.time()
            # The dump is a pickled BatchFeature, which torch>=2.6 refuses to load with weights_only=True
            inputs = self._to_device(torch.load(dump_path, weights_only=False))
            if is_first_sample:
                self._print(f"Loaded dumped inputs in {time.time() - start_time:.4f}s")
            return inputs
        
        # Process video from scratch
        if is_first_sample:
            msg = "No dumped file found! Processing video..." if self.load_dumped else "Processing video from scratch..."
            self._print(msg)
        
        _, video = process_vision_info(messages)
        start_time = time.time()
        inputs = self.processor(
            text=[text],
            images=None,
            videos=video,
            padding=True,
            return_tensors="pt",
        )
        if is_first_sample:
            self._print(f"Processed video in {time.time() - start_time:.4f}s")
        
        # Save for future use if enabled
        if self.load_dumped:
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].half()
            os.makedirs(os.path.dirname(dump_path), exist_ok=True)
            # Write then rename: runs sharing the dump directory must never read a half-written file
            tmp_path = f"{dump_path}.tmp{os.getpid()}"
            torch.save(inputs.to("cpu"), tmp_path)
            os.replace(tmp_path, dump_path)

        return self._to_device(inputs)

    def _to_device(self, inputs):
        """Move inputs to the model device; with low_mem the video pixels stay on CPU until their block runs"""
        for key, value in inputs.items():
            if torch.is_tensor(value) and not (self.low_mem and key == "pixel_values_videos"):
                inputs[key] = value.to(self.model.device)
        return inputs
    
    def prepare_video_input(self, video_path, question_text, is_first_sample=False):
        """
        Prepare video input for Qwen2VL model
        
        Args:
            video_path: Path to video file
            question_text: Question text to ask about the video
            is_first_sample: Whether this is the first sample (for logging)
            
        Returns:
            Preprocessed inputs for the model
        """
        # Prepare messages for video input
        video_ele = {"type": "video", "video": video_path, "max_frames": self.max_frames_num}
        if self.video_max_pixels:
            video_ele["max_pixels"] = self.video_max_pixels
        if self.video_total_pixels:
            video_ele["total_pixels"] = self.video_total_pixels
        messages = [{
            "role": "user",
            "content": [
                video_ele,
                {"type": "text", "text": question_text},
            ],
        }]

        # Apply chat template
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # Load or process video
        dump_path = self._get_dump_path(video_path)
        inputs = self._load_or_process_video(messages, text, dump_path, is_first_sample)
            
        # Prepare input_ids with video tokens
        input_ids = self.processor.tokenizer(text, return_tensors="pt").input_ids.to(self.model.device)
        video_length = inputs["pixel_values_videos"].shape[0] // 4  # patch merger
        video_pad_tokens = torch.full((video_length,), self.model.config.video_token_id, dtype=torch.long, device=self.model.device).unsqueeze(0)
        
        vision_start_idx = (input_ids == self.model.config.vision_start_token_id).nonzero(as_tuple=True)[-1]
        vision_end_idx = (input_ids == self.model.config.vision_end_token_id).nonzero(as_tuple=True)[-1]
        
        inputs["input_ids"] = torch.cat([input_ids[:, :vision_start_idx + 1], video_pad_tokens, input_ids[:, vision_end_idx:]], dim=-1)
        inputs["attention_mask"] = torch.ones(inputs["input_ids"].shape, device=self.model.device)
        
        return inputs
    
    def generate(self, inputs):
        """
        Standard generation using model.generate (original approach)
        
        Args:
            inputs: Preprocessed inputs
            
        Returns:
            Generated response text
        """
        self.last_stats = {}
        self._sync()
        prefill_start = time.time()
        prefill_end = None

        def record_prefill(module, args, output):
            nonlocal prefill_end
            if prefill_end is not None:
                return
            # Observe the first prompt forward without changing model.generate's arguments or outputs.
            past = getattr(output, "past_key_values", None)
            if past is not None:
                n_vis = int((inputs["input_ids"] == self.model.config.video_token_id).sum())
                stats = dynamic_cache_stats(past, inputs["input_ids"].shape[-1] - n_vis)
                self.last_stats.update(stats, retained_vision_tokens_per_head=n_vis,
                                       max_kv_bytes_before_compress=kv_cache_nbytes(past),
                                       max_kv_bytes_after_compress=None)
            self._sync()
            prefill_end = time.time()

        with torch.no_grad():
            inputs.pop("second_per_grid_ts", None) # for qwen2
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(self.model.device)
            hook = self.model.register_forward_hook(record_prefill)
            try:
                generated_ids = self.model.generate(**inputs, max_new_tokens=self.MAX_GEN_TOKENS)
            finally:
                hook.remove()
            
            # Decode output (same as original code)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response = output_text[0]
        self._sync()
        end = time.time()
        decode_time = end - prefill_end if prefill_end is not None else end - prefill_start
        self.last_decode_tokens = generated_ids_trimmed[0].numel()
        self.last_stats.update(
            prefill_time=prefill_end - prefill_start if prefill_end is not None else 0.0,
            decode_time=decode_time,
            decode_tokens=self.last_decode_tokens,
            decode_tok_per_s=self.last_decode_tokens / decode_time if decode_time > 0 else None,
        )
        if "kv_bytes" in self.last_stats:
            self.last_stats.update(kv_mb=self.last_stats["kv_bytes"] / MIB,
                                   kv_mb_peak=self.last_stats["max_kv_bytes_before_compress"] / MIB)
        return response
    
    def _visual_encoding_block(self, pixel_values_videos, video_grid_thw, frame_start, frame_end, total_frames):
        """
        Perform visual encoding for a specific block of frames
        
        This function enables block-wise vision encoding.
        Instead of encoding all frames at once, we encode only a subset of frames.
        
        Args:
            pixel_values_videos: Full pixel values tensor [total_patches, patch_dim]
            video_grid_thw: Original video grid info [1, 3] = [frame_num, H, W]
            frame_start: Starting frame index for this block
            frame_end: Ending frame index for this block (exclusive)
            total_frames: Total number of frames in the video
            
        Returns:
            video_embeds: Vision embeddings for this block of frames
        """
        # Calculate patches per frame
        # pixel_values_videos shape: [total_patches, patch_dim]
        # where total_patches = frame_num * H_patches * W_patches (before patch merger)
        total_patches = pixel_values_videos.shape[0]
        patches_per_frame = total_patches // total_frames
        
        # Extract pixel values for this block
        patch_start = frame_start * patches_per_frame
        patch_end = frame_end * patches_per_frame
        block_pixel_values = pixel_values_videos[patch_start:patch_end]
        
        # Create block-specific video_grid_thw
        block_frame_num = frame_end - frame_start
        block_video_grid_thw = video_grid_thw.clone()
        block_video_grid_thw[0, 0] = block_frame_num  # Update frame count
        
        # Upload this block only (the full video stays on CPU with low_mem) and convert to model dtype
        block_pixel_values = block_pixel_values.to(self.model.device).type(self.model.dtype)
        
        # Run vision tower on this block
        with torch.inference_mode():
            video_embeds = self.model.get_video_features(
                block_pixel_values,
                video_grid_thw=block_video_grid_thw
            )
            # get_video_features returns a list, concatenate
            video_embeds = torch.cat(video_embeds, dim=0)
        
        return video_embeds
    
    def _block_wise_prefill(self, inputs, input_ids, past_key_values, system_size, inst_size, 
                             token_per_frame, vision_length, total_frames, quantizer=None):
        """
        Perform block-wise prefill with integrated vision encoding
        
        Features:
        - Vision encoding happens within the block loop
        - Each iteration: extract frame pixels -> vision tower -> LLM forward -> KV compression
        
        Args:
            inputs: Original inputs containing pixel_values_videos and video_grid_thw
            input_ids: Input token IDs
            past_key_values: KV cache to update
            system_size: Size of system tokens
            inst_size: Size of instruction tokens
            token_per_frame: Number of tokens per frame (after patch merger)
            vision_length: Total vision token length
            total_frames: Total number of frames in the video
            quantizer: KeptKVQuantizer storing the kept vision tokens in INT (None: FP16). With a KeptKVCache as
                past_key_values (real INT storage), process_kv_cache selects on its FP16 view instead
            
        Returns:
            tuple: (past_key_values, position_ids_full) - Updated KV cache and position IDs for generation
        """
        cur_frame = 0  # Track by frame index instead of token position
        
        # Get system token embeddings (these are text embeddings, processed once)
        system_input_ids = input_ids[:, :system_size]
        system_embeds = self.model.model.get_input_embeddings()(system_input_ids)
        
        # Get pixel values and grid info
        pixel_values_videos = inputs["pixel_values_videos"]
        video_grid_thw = inputs["video_grid_thw"]
        
        # Calculate position_ids for the full sequence (needed for 3D RoPE)
        position_ids_full, _ = self.model.model.get_rope_index(input_ids, video_grid_thw=video_grid_thw)
        
        # Store height_width for KV cache compression
        self.model.config.height_width = (
            position_ids_full[1, :, system_size:system_size + token_per_frame].max() - 
            position_ids_full[1, :, system_size:system_size + token_per_frame].min() + 1
        )
        
        self.fake_quant = (FakeQuantEviction(self._new_quant_cache(system_size, self.fake_quant_bits),
                                             self.recent_fp16_frames) if self.fake_quant_bits else None)
        # KV bytes after each block's insert / after each compression (max), like the INT path's block log
        self.last_kv_peak = {"before_compress": 0, "after_compress": None}

        overlap = KeptOverlapDiagnostic(*self._kv_shape()[:2], self._sync) if self.kept_overlap_diag else None

        # Calculate how many frames to process per block
        # Considering compression: actual new frames = block_size - compress_frame_num (except first block)
        
        while cur_frame < total_frames:
            # Calculate frame range for this block
            frame_start = cur_frame
            
            # Calculate how many frames can be processed in this block
            # For first block: full block_size frames
            # For subsequent blocks: block_size - compress_frame_num (since compress_frame_num frames are cached)
            if frame_start == 0:
                frames_in_block = min(self.block_size, total_frames)
            else:
                # Account for compressed frames in cache
                vis_cache_frames = self.compress_frame_num
                frames_in_block = min(self.block_size - vis_cache_frames, total_frames - frame_start)
            
            frame_end = frame_start + frames_in_block
            
            # Determine block type
            is_first_block = (frame_start == 0)
            is_last_block = (frame_end >= total_frames)
            
            # Step 1: Vision encoding for this block of frames
            block_video_embeds = self._visual_encoding_block(
                pixel_values_videos, video_grid_thw, 
                frame_start, frame_end, total_frames
            )
            block_video_embeds = block_video_embeds.to(system_embeds.device, system_embeds.dtype)
            
            # Step 2: Prepare inputs_embeds for this block
            if is_first_block:
                # First block: system tokens + vision tokens
                block_inputs_embeds = torch.cat([system_embeds, block_video_embeds.unsqueeze(0)], dim=1)
                # Calculate token range for position_ids
                token_start = 0
                token_end = system_size + frames_in_block * token_per_frame
            else:
                # Subsequent blocks: only vision tokens (system tokens are in cache)
                block_inputs_embeds = block_video_embeds.unsqueeze(0)
                # Token range for position_ids
                token_start = system_size + frame_start * token_per_frame
                token_end = system_size + frame_end * token_per_frame
            
            # Get position_ids for this block from the full position_ids
            position_ids = position_ids_full[:, :, token_start:token_end]
            
            # Step 3: LLM forward for this block
            # The language model alone: prefill logits are unused, and Qwen2-VL in transformers 4.57 has no
            # logits_to_keep, so the LM head would materialize block_tokens x vocab logits.
            with torch.inference_mode():
                outputs = self.model.model(
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=block_inputs_embeds,
                    use_cache=True
                )

            # Update cache
            past_key_values = outputs.past_key_values
            peak = self.last_kv_peak
            peak["before_compress"] = max(peak["before_compress"], kv_cache_nbytes(past_key_values))

            if overlap is not None:
                overlap.forward(self.model, block_inputs_embeds, position_ids,
                                frame_start * token_per_frame, frame_end * token_per_frame, past_key_values)
            
            # Step 4: KV cache compression for non-last blocks ("none": chunked full-KV prefill)
            if not is_last_block and self.compression_method != "none":
                # Calculate remaining frames
                res_frame_num = total_frames - frame_end
                
                # Dynamic compression frame calculation
                if (self.compress_frame_num + res_frame_num) >= self.block_size:
                    compress_frame_num = self.compress_frame_num
                else:
                    compress_frame_num = self.block_size - res_frame_num
                
                # Apply KV cache compression
                n_vis_before = past_key_values.get_seq_length() - system_size
                compress_kwargs = dict(
                    model=self.model,
                    system_size=system_size,
                    inst_size=inst_size,
                    token_per_frame=token_per_frame,
                    compress_frame_num=compress_frame_num,
                    method=self.compression_method,
                    tar_ratio=self.tar_ratio,
                    query_ratio=self.query_ratio,
                    adaptive_pooling=self.adaptive_pooling,
                    is_first_block=is_first_block,
                    is_last_block=is_last_block,
                    per_frame=self.per_frame,
                    quantizer=quantizer
                )
                if isinstance(past_key_values, KeptKVCache):
                    # The same selection on the FP16 view of the real INT cache, then applied to its storage
                    kept_indices = self._timed_compress(past_key_values.compress_fp16, process_kv_cache,
                                                        **compress_kwargs)
                else:
                    past_key_values, kept_indices = self._timed_compress(
                        process_kv_cache, past_key_values=past_key_values, **compress_kwargs)
                if self.fake_quant is not None and kept_indices is not None:
                    self._timed_compress(self.fake_quant.apply, past_key_values, kept_indices, n_vis_before,
                                         token_per_frame)
                if kept_indices is not None:
                    peak["after_compress"] = max(peak["after_compress"] or 0, kv_cache_nbytes(past_key_values))

                if overlap is not None:
                    overlap.compress(kept_indices, process_kv_cache, compress_kwargs)
            
            # Move to next block
            cur_frame = frame_end
        
        # Return the last position for generation stage
        if overlap is not None:
            self._kept_overlap_stats = overlap.stats()
        return past_key_values, position_ids_full

    def _kv_shape(self):
        """(layers, KV heads, head_dim) of the language model"""
        text_config = getattr(self.model.config, "text_config", self.model.config)
        return (len(self.model.model.language_model.layers), text_config.num_key_value_heads,
                text_config.hidden_size // text_config.num_attention_heads)

    def _new_quant_cache(self, system_size, bits=None):
        num_layers, num_kv_heads, head_dim = self._kv_shape()
        return QuantizedKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bits=self.kv_bits if bits is None else bits,
            sys_len=system_size,
            key_channel_norm=self.key_channel_norm,
            q_chunk=self.attn_q_chunk,
            k_tile=self.attn_k_tile,
            fp_elem_bytes=torch.finfo(self.model.dtype).bits // 8,
            coverage_time_bin=self.coverage_time_bin,
            coverage_space_block=self.coverage_space_block,
            track_core=self.dump_positions > 0,
            quantizer=self.kv_quantizer,
            oscar_rot_k=self.oscar_rot_k,
            oscar_rot_v=self.oscar_rot_v,
            oscar_clip_k=self.oscar_clip_k,
            oscar_clip_v=self.oscar_clip_v,
            oscar_center_keys=self.oscar_center_keys,
            adaptive_pooling=self.adaptive_pooling and bits is None,
            kivi_residual=self.kivi_residual,
            kivi_group_size=self.kivi_group_size,
            tar=self.tar,
            van=self.van,
        )

    def _new_kept_cache(self, system_size):
        """Real INT storage of the tokens FP16 eviction keeps (kept_kv_bits, kept_kv_storage real)"""
        num_layers, num_kv_heads, head_dim = self._kv_shape()
        return KeptKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bits=self.kept_kv_bits,
            sys_len=system_size,
            key_channel_norm=self.key_channel_norm,
            q_chunk=self.attn_q_chunk,
            k_tile=self.attn_k_tile,
            fp_elem_bytes=torch.finfo(self.model.dtype).bits // 8,
            quantizer=self.kv_quantizer,
            oscar_rot_k=self.oscar_rot_k,
            oscar_rot_v=self.oscar_rot_v,
            oscar_clip_k=self.oscar_clip_k,
            oscar_clip_v=self.oscar_clip_v,
            oscar_center_keys=self.oscar_center_keys,
            kivi_group_size=self.kivi_group_size,
            # FP16 residual: the INT path's recent FP16 frames
            recent_frames=self.recent_fp16_frames,
            kivi_residual=self.kivi_residual,
        )

    def _block_wise_prefill_quant(self, inputs, input_ids, system_size, token_per_frame, total_frames):
        """
        Block-wise prefill with a mixed-precision KV cache (kv_bits 4 / 2)

        Budgets are bytes, in FP16 equivalents of the original settings:
            before compression: system + block_size frames      after compression: system + compress_frame_num frames
        Before each block, the frames that still fit are computed from the actual cache size. If fewer than the
        usual (block_size - compress_frame_num) frames fit, the cache is compressed first (to a larger target near
        the end, like the original's dynamic compress_frame_num). A budget that cannot take a single frame raises.

        Returns:
            tuple: (cache, position_ids_full)
        """
        T = token_per_frame
        R = self.recent_fp16_frames
        step = self.block_size - self.compress_frame_num
        if step < 1:
            raise ValueError(f"block_size ({self.block_size}) must exceed compress_frame_num ({self.compress_frame_num})")
        if not 0 <= R < self.compress_frame_num:
            raise ValueError(f"recent_fp16_frames ({R}) must be in [0, compress_frame_num={self.compress_frame_num})")

        cache = self._new_quant_cache(system_size)
        vision_config = getattr(self.model.config, "vision_config", None)
        merge = getattr(vision_config, "spatial_merge_size", 2)
        rows, cols = (inputs["video_grid_thw"][0, 1:] // merge).tolist()
        if rows * cols != T:
            raise ValueError(f"frame grid {rows} x {cols} does not match {T} tokens per frame")
        cache.frame_grid = (rows, cols)
        # Recent frames the compressions keep FP16 and take TaR queries from (kivi: raised to cover its residual);
        # the TaR allocation uses the same count
        R_fp16 = cache.fp16_recent_frames(T, R)
        if not self.van and R_fp16 < 1:
            raise ValueError("van off ranks by TaR only, which needs recent FP16 frames as TaR queries "
                             "(recent_fp16_frames >= 1)")
        if R_fp16 >= self.compress_frame_num:
            raise ValueError(f"{R_fp16} recent FP16 frames (recent_fp16_frames {R}, kivi_residual "
                             f"{self.kivi_residual} at {T} tokens per frame) leave no room for older tokens in "
                             f"compress_frame_num={self.compress_frame_num}")
        token_bytes = cache.fp16_token_bytes
        frame_bytes = T * token_bytes
        budget_pre = (system_size + self.block_size * T) * token_bytes
        budget_post = (system_size + self.compress_frame_num * T) * token_bytes

        system_embeds = self.model.model.get_input_embeddings()(input_ids[:, :system_size])
        pixel_values_videos = inputs["pixel_values_videos"]
        video_grid_thw = inputs["video_grid_thw"]
        position_ids_full, _ = self.model.model.get_rope_index(input_ids, video_grid_thw=video_grid_thw)

        self.last_block_log = []
        cur_frame = 0
        with torch.inference_mode():
            while cur_frame < total_frames:
                remaining = total_frames - cur_frame
                used = cache.nbytes() if cur_frame > 0 else system_size * token_bytes
                fit = (budget_pre - used) // frame_bytes
                entry = {"frame_start": cur_frame, "bytes_before": used, "compressed": False}

                if fit < min(remaining, step):
                    target = max(budget_post, budget_pre - remaining * frame_bytes)
                    target_frames = (target / token_bytes - system_size) / T
                    compress_start = time.time()
                    recent = R
                    if self.equal_bytes:
                        # Room the final block leaves: only a compression right before it can fill (<= target)
                        recent = cache.fill_recent_frames(budget_pre - remaining * frame_bytes, T, R)
                        entry["fp16_fill_frames"] = recent - R_fp16 if recent != R else 0
                    entry["compressed"] = self._timed_compress(
                        cache.compress,
                        target_bytes=target,
                        token_per_frame=T,
                        recent_frames=recent,
                        method="uniform" if self.uniform_select else self.compression_method,
                        tar_share=tar_share_of_past(self.tar_ratio, target_frames, R_fp16),
                    )
                    used = cache.nbytes()
                    if entry["compressed"] and used > target:
                        raise RuntimeError(f"KV cache {used} B after compression exceeds the target {target} B")
                    fit = (budget_pre - used) // frame_bytes
                    entry.update(target_bytes=target, bytes_after_compress=used,
                                 compress_time=time.time() - compress_start)

                frames_in_block = min(remaining, fit)
                if frames_in_block < 1:
                    raise RuntimeError(
                        f"KV budget cannot take a single frame: {used} B in cache after compression, "
                        f"budget {budget_pre} B, one frame {frame_bytes} B (block_size={self.block_size}, "
                        f"compress_frame_num={self.compress_frame_num}, recent_fp16_frames={R} ({R_fp16} kept FP16), "
                        f"kv_bits={self.kv_bits})")
                frame_end = cur_frame + frames_in_block

                block_video_embeds = self._visual_encoding_block(
                    pixel_values_videos, video_grid_thw, cur_frame, frame_end, total_frames
                ).to(system_embeds.device, system_embeds.dtype)
                if cur_frame == 0:
                    block_inputs_embeds = torch.cat([system_embeds, block_video_embeds.unsqueeze(0)], dim=1)
                    token_start = 0
                else:
                    block_inputs_embeds = block_video_embeds.unsqueeze(0)
                    token_start = system_size + cur_frame * T
                token_end = system_size + frame_end * T

                # Language model only: Qwen2-VL ignores logits_to_keep in transformers 4.57
                self.model.model(
                    position_ids=position_ids_full[:, :, token_start:token_end],
                    past_key_values=cache,
                    inputs_embeds=block_inputs_embeds,
                    use_cache=True,
                )
                del block_video_embeds, block_inputs_embeds

                entry.update(frame_end=frame_end, bytes_after_insert=cache.nbytes(),
                             budget_pre=budget_pre, budget_post=budget_post, **cache.stats())
                if entry["bytes_after_insert"] > budget_pre:
                    raise RuntimeError(f"KV cache {entry['bytes_after_insert']} B exceeds the budget {budget_pre} B")
                self.last_block_log.append(entry)
                cur_frame = frame_end

        return cache, position_ids_full

    def _generation_stage(self, inputs, past_key_values, position_ids_full):
        """
        Generation stage: generate tokens autoregressively after prefill
        
        Args:
            inputs: Original inputs (to get instruction tokens)
            past_key_values: KV cache after prefill
            position_ids_full: Position IDs from prefill
            
        Returns:
            Generated response text
        """
        input_ids = inputs["input_ids"]
        video_token_id = self.model.config.video_token_id
        mask_indices = (input_ids[0, :] == video_token_id).nonzero(as_tuple=True)[0]
        
        # Extract instruction part after vision tokens
        inst_start = mask_indices[-1] + 1
        post_input_ids = input_ids[:, inst_start:]
        input_len = post_input_ids.shape[-1]
        
        # Initialize for generation
        input_ids_save = post_input_ids
        input_ids_current = post_input_ids
        
        # Calculate 3D position ids starting from prefill end
        position_ids = torch.arange(input_len, device=input_ids_current.device).expand(input_ids_current.shape[0], -1)
        position_ids = (position_ids + position_ids_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
        
        # Get EOS token ID once
        eos_token_id = getattr(self.processor.tokenizer, 'eos_token_id', self.DEFAULT_EOS_TOKEN_ID)
        
        # Generation loop
        for _ in range(self.MAX_GEN_TOKENS):
            with torch.no_grad():
                outputs = self.model(input_ids_current, past_key_values=past_key_values, position_ids=position_ids)
            
            past_key_values = outputs[1]
            next_token = outputs[0][:, -1, :].argmax(dim=-1).unsqueeze(1)
            
            input_ids_save = torch.cat([input_ids_save, next_token], dim=-1)
            input_ids_current = next_token
            position_ids = position_ids[:, :, -1:] + 1
            
            if next_token[0, -1] == eos_token_id:
                break
        
        if self.decode_bench_tokens:
            # Continuation for _decode_bench: the last token is not in the cache yet, position_ids are its positions
            self._decode_bench_state = (past_key_values, input_ids_current, position_ids)

        # Decode generated tokens (excluding instruction)
        output_ids = input_ids_save[:, input_len:]
        self.last_decode_tokens = output_ids.shape[-1]  # includes EOS, excludes question tokens
        return self.processor.tokenizer.decode(output_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    
    def block_process(self, inputs):
        """
        Block processing approach with integrated vision-LLM processing
        
        This is the main entry point for block processing.
        Vision encoding happens inside the block loop.
        
        Args:
            inputs: Preprocessed inputs
            
        Returns:
            Generated response text
        """
        # Extract video tokens and calculate dimensions
        input_ids = inputs["input_ids"]
        video_token_id = self.model.config.video_token_id
        frame_number = inputs["video_grid_thw"][0, 0].item()
        
        # Calculate token positions and dimensions
        mask_indices = (input_ids[0, :] == video_token_id).nonzero(as_tuple=True)[0]
        system_size = input_ids[0, :mask_indices[0] - 1].shape[-1] + 1  # vision_start
        inst_size = input_ids[0, mask_indices[-1] + 2:].shape[-1] + 1  # including vision end token
        token_per_frame = int((input_ids == video_token_id).sum() // frame_number)
        
        # Calculate video-related dimensions
        total_frames = frame_number
        
        token_length = input_ids.shape[1]
        vision_length = token_length - system_size - inst_size
        
        self._print(f"Block Processing: {total_frames} frames, {token_per_frame} tokens/frame")
        self._print(f"Block size: {self.block_size}, Compress frames: {self.compress_frame_num}, KV bits: {self.kv_bits}, "
                    f"kept KV bits: {self.kept_kv_bits}")

        # Step 1: Block-wise Prefill with integrated vision encoding
        self.compress_time_s = 0.0
        self._sync()
        prefill_start = time.time()
        if self.kv_bits == 16:
            # Initialize past_key_values for caching
            past_key_values = DynamicCache()
            quantizer = None
            if self.kept_kv_storage == "real":
                if not self._recent_fp16_frames_explicit:
                    # kv_budget derives block_size per video, after construction.
                    self.recent_fp16_frames = int(self.query_ratio * self.block_size)
                past_key_values = self._new_kept_cache(system_size)
                R_fp16 = past_key_values.fp16_recent_frames(token_per_frame, self.recent_fp16_frames)
                if self.recent_fp16_frames < 0 or 0 < self.compress_frame_num <= R_fp16:
                    raise ValueError(f"{R_fp16} recent FP16 frames (recent_fp16_frames {self.recent_fp16_frames}, "
                                     f"kivi_residual {self.kivi_residual} at {token_per_frame} tokens per frame) "
                                     f"must be in [0, compress_frame_num={self.compress_frame_num})")
            elif self.kept_kv_bits < 16:
                quantizer = KeptKVQuantizer(len(self.model.model.language_model.layers), self.kept_kv_bits,
                                            key_channel_norm=self.key_channel_norm)
            past_key_values, position_ids_full = self._block_wise_prefill(
                inputs, input_ids, past_key_values,
                system_size, inst_size, token_per_frame, vision_length,
                total_frames, quantizer=quantizer
            )
            if isinstance(past_key_values, KeptKVCache):
                self._timed_compress(past_key_values.finalize, token_per_frame)
                kv_stats = past_key_values.stats()
            elif quantizer is None:
                kv_stats = dynamic_cache_stats(past_key_values, system_size)
            else:
                self._timed_compress(quantizer.finalize, past_key_values, system_size)
                kv_stats = quantizer.stats(past_key_values, system_size)
            if self.fake_quant is not None:
                kv_stats.update(self.fake_quant.stats(past_key_values))
            # Actual storage bytes for FP16, simulated quantization, and real kept storage alike.
            kv_stats.update(max_kv_bytes_before_compress=self.last_kv_peak["before_compress"],
                            max_kv_bytes_after_compress=self.last_kv_peak["after_compress"])
        else:
            past_key_values, position_ids_full = self._block_wise_prefill_quant(
                inputs, input_ids, system_size, token_per_frame, total_frames
            )
            kv_stats = past_key_values.stats()
            if self.dump_positions:
                self.last_positions = dict(past_key_values.positions(), total_frames=total_frames,
                                           token_per_frame=token_per_frame)
        self._sync()
        decode_start = time.time()

        # Step 2: Generation Stage
        self.last_decode_tokens = None  # generation overrides may not provide a count
        response = self._generation_stage(inputs, past_key_values, position_ids_full)
        self._sync()

        self.last_stats = {
            "prefill_time": decode_start - prefill_start,
            "decode_time": time.time() - decode_start,
            "total_frames": total_frames,
            "token_per_frame": token_per_frame,
            "decode_tokens": self.last_decode_tokens,
            **kv_stats,
        }
        if self.compress_timer:
            self.last_stats.update(
                compress_time_s=self.compress_time_s,
                compress_overhead_pct=self.compress_time_s / self.last_stats["prefill_time"] * 100,
            )
        if self.kv_bits < 16:
            log = self.last_block_log
            self.last_stats.update(
                num_blocks=len(log),
                num_compressions=sum(e["compressed"] for e in log),
                compress_time=sum(e.get("compress_time", 0.0) for e in log),
                max_kv_bytes_before_compress=max(e["bytes_after_insert"] for e in log),
                kv_budget_before_compress=log[0]["budget_pre"],
                max_kv_bytes_after_compress=max((e["bytes_after_compress"] for e in log if e["compressed"]), default=None),
                kv_budget_after_compress=log[0]["budget_post"],
                # Compressions near the end target more than budget_post (dynamic compress_frame_num)
                kv_budget_ok=all(e["bytes_after_insert"] <= e["budget_pre"]
                                 and (not e["compressed"] or e["bytes_after_compress"] <= e["target_bytes"])
                                 for e in log),
            )
            if self.equal_bytes:
                self.last_stats["fp16_fill_frames"] = max(e.get("fp16_fill_frames", 0) for e in log)
        self.last_stats.update(
            kv_mb=self.last_stats["kv_bytes"] / MIB,
            kv_mb_peak=self.last_stats["max_kv_bytes_before_compress"] / MIB,
            decode_tok_per_s=(self.last_decode_tokens / self.last_stats["decode_time"]
                              if self.last_decode_tokens is not None and self.last_stats["decode_time"] > 0 else None),
        )
        self._print(f"KV stats: {kv_stats}")

        if self.kept_overlap_diag:
            self.last_stats.update(self._kept_overlap_stats)
            self.last_stats["kept_overlap_prefill_time_excl_ref_s"] = (
                self.last_stats["prefill_time"] - self.last_stats["kept_overlap_ref_time_s"])

        return response

    def _sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _decode_bench(self):
        """decode_bench_tokens forced greedy decode steps continuing the last answer on its cache (EOS ignored), with
        _generation_stage's model call, each between GPU synchronizations; the cache grows by that many tokens and is
        released afterwards"""
        state, self._decode_bench_state = self._decode_bench_state, None
        if state is None:
            raise RuntimeError("decode_bench_tokens needs the block path's _generation_stage")
        past_key_values, input_ids_current, position_ids = state
        step_seconds = []
        with torch.inference_mode():
            for _ in range(self.decode_bench_tokens):
                self._sync()
                start = time.perf_counter()
                outputs = self.model(input_ids_current, past_key_values=past_key_values, position_ids=position_ids)
                past_key_values = outputs[1]
                input_ids_current = outputs[0][:, -1, :].argmax(dim=-1).unsqueeze(1)
                position_ids = position_ids[:, :, -1:] + 1
                self._sync()
                step_seconds.append(time.perf_counter() - start)
        return decode_bench_stats(step_seconds)

    def _timed_compress(self, fn, *args, **kwargs):
        """fn(*args, **kwargs); with compress_timer, its time between GPU synchronizations adds to compress_time_s"""
        if not self.compress_timer:
            return fn(*args, **kwargs)
        self._sync()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        self._sync()
        self.compress_time_s += time.perf_counter() - start
        return out
    
    def output_path(self, output_dir, exp_tag, shard_tag=None):
        """<output_dir>/<model name>/<exp_tag>[/shards/<shard_tag>]"""
        path = os.path.join(output_dir, self.model_path.rstrip("/").split("/")[-1], exp_tag)
        return os.path.join(path, "shards", shard_tag) if shard_tag else path
    
    def _print_summary(self, final_results, dataset_name, output_path, last_question=None, last_response=None):
        """Print evaluation summary"""
        stats = final_results["accuracy_statistics"]
        
        if dataset_name == "sample":
            print(f"\n=== Sample Generation Results ===")
            print(f">>> QUESTION: {last_question}")
            print(f">>> RESPONSE: {last_response}")
            return
        
        print(f"\n=== EVALUATION SUMMARY ===")
        print(f"Dataset: {dataset_name}")
        print(f"Overall Accuracy: {stats['overall_accuracy']:.4f} ({stats['total_correct']}/{stats['total_questions']})")
        
        if stats["task_type_accuracy"]:
            print(f"\nAccuracy by Task Type:")
            for task_type, acc in stats["task_type_accuracy"].items():
                details = stats["task_type_details"][task_type]
                print(f"  {task_type}: {acc:.4f} ({details['correct']}/{details['total']})")
        
        if dataset_name == "videomme" and stats.get("duration_accuracy"):
            print(f"\nAccuracy by Duration:")
            for duration, acc in stats["duration_accuracy"].items():
                details = stats["duration_details"][duration]
                print(f"  {duration}: {acc:.4f} ({details['correct']}/{details['total']})")

        eff = final_results["efficiency"]["overall"]
        print(f"\nEfficiency (kv_bits={self.kv_bits}, kept_kv_bits={self.kept_kv_bits}):")
        for key in EFFICIENCY_KEYS + DECODE_BENCH_KEYS:
            if key in eff:
                print(f"  {key}: {eff[key]:.4f}")
        print(f"\nResults saved to: {output_path}")

    def _dump_positions(self, output_path, video_name, result):
        """Kept token positions of this video's cache (the same for all of its questions), once per video"""
        pos_dir = os.path.join(output_path, "positions")
        os.makedirs(pos_dir, exist_ok=True)
        path = os.path.join(pos_dir, f"{str(video_name).replace(os.sep, '_')}.pt")
        if os.path.exists(path) or len(os.listdir(pos_dir)) >= self.dump_positions:
            return
        meta = {k: result.get(k) for k in ("video_name", "duration", "frame_count")}
        tmp_path = f"{path}.tmp{os.getpid()}"
        torch.save(dict(self.last_positions, **meta), tmp_path)
        os.replace(tmp_path, path)

    def experiment_config(self, dataset_name):
        quantized = min(self.kv_bits, self.kept_kv_bits) < 16 or bool(self.fake_quant_bits)
        return {
            "dataset": dataset_name,
            "model_path": self.model_path,
            "max_frames": self.max_frames_num,
            "block_size": self.block_size,
            "compress_frame_num": self.compress_frame_num,
            "compression_method": self.compression_method,
            "load_dumped": self.load_dumped,
            "per_frame": self.per_frame,
            "kv_bits": self.kv_bits,
            "fake_quant_bits": self.fake_quant_bits,
            "recent_fp16_frames": (self.recent_fp16_frames
                                   if self.kv_bits < 16 or self.fake_quant_bits or self.kept_kv_storage == "real"
                                   else None),
            "low_mem_prefill": self.low_mem,
            "kv_quantizer": self.kv_quantizer if quantized else None,
            "key_channel_norm": self.key_channel_norm and self.kv_quantizer == "minmax" if quantized else None,
            "oscar_rotation_dir": self.oscar_rotation_dir if self.kv_quantizer == "oscar" else None,
            "oscar_clip_k": self.oscar_clip_k if self.kv_quantizer == "oscar" else None,
            "oscar_clip_v": self.oscar_clip_v if self.kv_quantizer == "oscar" else None,
            "oscar_center_keys": self.oscar_center_keys if self.kv_quantizer == "oscar" else None,
            "kept_kv_bits": self.kept_kv_bits,
            "tar_ratio": self.tar_ratio,
            "query_ratio": self.query_ratio,
            "adaptive_pooling": self.adaptive_pooling,
            "video_max_pixels": self.video_max_pixels,
            "video_total_pixels": self.video_total_pixels,
            "kv_budget": self.kv_budget,
            "compress_ratio": self.compress_ratio,
            "coverage_time_bin": self.coverage_time_bin if self.compression_method in CORE_METHODS else None,
            "coverage_space_block": self.coverage_space_block if self.compression_method in CORE_METHODS else None,
            # Only with kivi, so that the minmax / oscar configs stay as before; the residual is the INT path's and
            # the real kept storage's
            **({"kivi_group_size": self.kivi_group_size,
                **({"kivi_residual": self.kivi_residual}
                   if self.kv_bits < 16 or self.kept_kv_storage == "real" else {})}
               if quantized and self.kv_quantizer == "kivi" else {}),
            # Only with real storage, so that the simulated kept_kv_bits configs stay as before
            **({"kept_kv_storage": "real"} if self.kept_kv_storage == "real" else {}),
            # INT KV selection ablations (ABLATION_NOTES.md); kv_bits 4 / 2 only, so FP16 configs stay as before
            **({"tar": "on" if self.tar else "off", "van": "on" if self.van else "off",
                "uniform_select": self.uniform_select, "selection": self.selection_label(),
                "adaptive_pooling_effective": self.adaptive_pooling and self.van and not self.uniform_select}
               if self.kv_bits < 16 else {}),
            # Only when on, so that the configs without it stay as before
            **({"equal_bytes": True} if self.equal_bytes else {}),
            **({"kept_overlap_diag": True} if self.kept_overlap_diag else {}),
            **({"decode_bench_tokens": self.decode_bench_tokens} if self.decode_bench_tokens > 0 else {}),
            **({"question_ids": list(self.question_ids)} if self.question_ids is not None else {}),
            "git_commit": git_repo_state()["commit"],
            "git_dirty": git_repo_state()["dirty"],
        }

    def selection_label(self):
        """INT KV past-token selection: "tar+van" (InfiniPot-V), "tar", "van" or "uniform", "+pool" if pooled"""
        if self.uniform_select:
            return "uniform"
        label = "+".join(name for name, on in (("tar", self.tar), ("van", self.van)) if on)
        return label + "+pool" if self.adaptive_pooling and self.van else label

    def evaluate_dataset(self, dataset, dataset_name, output_dir, exp_tag, shard_tag=None):
        """
        Run evaluation on the loaded dataset

        Args:
            dataset: EvalDataset instance
            dataset_name: Name of the dataset
            output_dir: Directory to save results
            exp_tag: Experiment tag for output naming
            shard_tag: Results go to <exp_tag>/shards/<shard_tag> (merge with scripts/merge_shards.py)

        Returns:
            Dictionary containing results and accuracy statistics
        """
        output_path = self.output_path(output_dir, exp_tag, shard_tag)
        os.makedirs(output_path, exist_ok=True)
        # One JSON line per finished question, so an interrupted run resumes where it stopped
        partial_path = os.path.join(output_path, "partial.jsonl")
        results = []
        if os.path.exists(partial_path):
            with open(partial_path) as f:
                results = [json.loads(line) for line in f if line.strip()]
            print(f"Resuming: {len(results)} samples already done in {partial_path}")
        done, legacy = finished_keys(results)
        git_commit = git_repo_state()["commit"]
        last_question, last_response = None, None

        print(f"Starting evaluation on {dataset_name} with {len(dataset)} samples...")

        for idx, data_item in enumerate(tqdm(dataset, desc=f"Evaluating {dataset_name}", dynamic_ncols=True)):
            if is_finished(data_item, done, legacy):
                continue
            is_first_sample = (idx == 0)
            question_text = format_question(data_item, dataset_name)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            inputs = self.prepare_video_input(data_item["video"], question_text, is_first_sample)

            # Choose and run inference method
            start_time = time.time()
            frame_count = inputs["video_grid_thw"][0, 0].item()
            token_per_frame = int(inputs["video_grid_thw"][0, 1:].prod().item()) // 4  # patch merger
            if self.kv_budget > 0:
                # Memory threshold M in tokens: frames per block follow this video's tokens per frame
                self.block_size = max(2, self.kv_budget // token_per_frame)
                self.compress_frame_num = max(1, round(self.block_size * self.compress_ratio))
            # With a block size, every video goes through the block path; one that fits in a block is prefilled
            # without compression. model.generate() would materialize logits for every prompt token (33K tokens
            # for a 46-frame short video with paper sampling), which does not fit 24 GB. Qwen2-VL's generation
            # config is greedy (top_k=1, repetition_penalty=1.0), like the block path's decoding.
            use_block_processing = self.block_size > 0 and (
                self.compress_frame_num > 0 or self.compression_method == "none")

            if is_first_sample:
                print(f"Frame count: {frame_count}, Block size: {self.block_size}, Compress frames: {self.compress_frame_num}")
                print(f"Using {'Block Processing' if use_block_processing else 'Standard Generation'}")

            self.last_stats = {}
            self.last_positions = None
            response = self.block_process(inputs) if use_block_processing else self.generate(inputs)
            self._sync()
            inference_time = time.time() - start_time
            last_question, last_response = question_text, response

            # Evaluate result
            pred_answer = extract_answer(response, dataset_name)
            ground_truth = data_item["answer"]
            is_correct = pred_answer == ground_truth
            task_type = data_item.get("task_type", "unknown")

            # Store result
            result = {
                "video_name": data_item["video_name"],
                "question": data_item["questions"],
                "question_id": data_item.get("question_id"),
                "choices": data_item.get("choices"),
                "ground_truth": ground_truth,
                "predicted_answer": pred_answer,
                "model_response": response,
                "is_correct": is_correct,
                "task_type": task_type,
                "inference_time": inference_time,
                "git_commit": git_commit,
                "peak_mem_allocated_gib": 0.0,
                "peak_mem_reserved_gib": 0.0,
                "video_path": data_item["video"],
                "block_processing": use_block_processing,
                "frame_count": frame_count,
                "token_per_frame": token_per_frame,
                "block_size": self.block_size if use_block_processing else -1,
                "compress_frame_num": self.compress_frame_num if use_block_processing else 0,
                **self.last_stats,
            }
            if torch.cuda.is_available():
                # Everything PyTorch allocated on the GPU: weights, inputs, KV cache and metadata, temporaries
                result["peak_mem_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
                result["peak_mem_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
            if self.decode_bench_tokens:
                # After the scored answer, its decode / inference times and this question's GPU peaks
                bench = self._decode_bench()
                self.last_stats.update(bench)
                result.update(bench)
            if dataset_name == "videomme":
                result["duration"] = data_item.get("duration")
            if self.last_positions is not None:
                self._dump_positions(output_path, data_item["video_name"], result)
            results.append(result)
            with open(partial_path, "a") as f:
                f.write(json.dumps(result) + "\n")

            if idx % 100 == 0:
                torch.cuda.empty_cache()

        # Build final results
        experiment_config = self.experiment_config(dataset_name)
        experiment_config["weights_mem_gib"] = self.weights_mem_gib
        final_results = summarize_results(results, dataset_name, experiment_config)

        # Save and print results
        save_results(final_results, dataset_name, output_path)
        self._print_summary(final_results, dataset_name, output_path, last_question, last_response)

        return final_results


def build_parser():
    parser = argparse.ArgumentParser(description="Offline Video Understanding Evaluation")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2-VL-7B-Instruct",
                        help="Path to the Qwen2VL model")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["videomme", "mlvu", "lvb", "egoschema", "sample"],
                        help="Dataset to evaluate on")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to dataset (auto-detected if not provided)")
    parser.add_argument("--output_dir", type=str, default="results/ovu",
                        help="Output directory for results")
    parser.add_argument("--exp_tag", type=str, default="baseline",
                        help="Experiment tag for output naming")
    
    # Video processing parameters
    parser.add_argument("--max_frames_num", type=int, default=32,
                        help="Maximum number of frames to sample")
    parser.add_argument("--load_dumped", action="store_true",
                        help="Load dumped preprocessed inputs if available")
    
    # Block processing parameters
    parser.add_argument("--use_block_processing", action="store_true",
                        help="Use block processing instead of standard generation")
    parser.add_argument("--block_size", type=int, default=-1,
                        help="Block size for block processing (-1 for no blocking)")
    parser.add_argument("--compress_frame_num", type=int, default=0,
                        help="Number of frames to compress in kv cache")
    parser.add_argument("--compression_method", type=str, default="uniform",
                        help="Method for KV cache compression; 'none' keeps the full KV cache and only "
                             "prefills block by block (use --compress_frame_num 0)")
    parser.add_argument("--tar_ratio", type=float, default=0.5,
                        help="Ratio for tar vs other methods")
    parser.add_argument("--query_ratio", type=float, default=0.25,
                        help="Ratio of query frames for tar method")
    parser.add_argument("--adaptive_pooling", action="store_true",
                        help="Use adaptive pooling for KV cache compression")
    parser.add_argument("--per_frame", action="store_true",
                        help="Select complete frames instead of individual tokens (for val_norm method)")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    # Mixed-precision KV storage
    parser.add_argument("--kv_bits", type=int, default=16, choices=[16, 4, 2],
                        help="16: FP16 eviction (original). 4 / 2: keep the selected past tokens in INT4 / INT2 and "
                             "the recent frames in FP16; block_size / compress_frame_num become FP16-equivalent "
                             "byte budgets before / after compression")
    parser.add_argument("--kept_kv_bits", type=int, default=16, choices=[16, 4, 2],
                        help="16: FP16 (original). 4 / 2: InfiniPot-V's FP16 eviction keeps the same tokens, but "
                             "they are stored in INT4 / INT2 with --kv_quantizer (the last block too, before the "
                             "question); use with --kv_bits 16. docs/kept_kv_real.md")
    parser.add_argument("--kept_kv_storage", type=str, default="auto", choices=["auto", "simulated", "real"],
                        help="--kept_kv_bits 4 / 2: simulated (dequantized values in the FP16 cache, minmax only), "
                             "real (INT codes + scales in memory) or auto = simulated for minmax, real for kivi / "
                             "oscar")
    parser.add_argument("--kept_overlap_diag", action="store_true",
                        help="Diagnostic only: compare real kept-INT token identities to an independent FP16 "
                             "stream (no adaptive_pooling); prefill time and GPU peak include the reference")
    parser.add_argument("--kv_quantizer", type=str, default="minmax", choices=list(QUANTIZERS),
                        help="INT format: minmax (groups of 64, key channel norm), oscar (OSCAR rotation + clip) or "
                             "kivi (KIVI: K per channel / V per token, groups of --kivi_group_size, "
                             ">= --kivi_residual recent tokens FP16)")
    parser.add_argument("--oscar_rotation_dir", type=str, default=None,
                        help=f"Directory with {OSCAR_K_ROTATION} / {OSCAR_V_ROTATION} (scripts/oscar_calibrate.py)")
    parser.add_argument("--oscar_clip_k", type=float, default=OSCAR_CLIP_K, help="OSCAR key clip ratio (0: off)")
    parser.add_argument("--oscar_clip_v", type=float, default=OSCAR_CLIP_V, help="OSCAR value clip ratio (0: off)")
    parser.add_argument("--no_oscar_center_keys", action="store_true",
                        help="OSCAR as published: no per-channel key mean subtraction before the rotation")
    parser.add_argument("--kivi_residual", type=int, default=KIVI_RESIDUAL,
                        help="--kv_quantizer kivi: most recent tokens kept FP16 at least (KIVI's residual). Rounded "
                             "UP to whole frames: max(--recent_fp16_frames, ceil(N / tokens per frame)) recent "
                             "frames stay FP16. Video-MME paper sampling (>= 119 tokens per frame): 32 -> 1, 128 -> 2, 256 "
                             "-> 3 frames (1 / 1 / 2 from 128 tokens per frame); the default int(0.125 * block_size) "
                             "recent frames (2 at block 23, 5 at block 46) already cover that except 256 at block < 24")
    parser.add_argument("--kivi_group_size", type=int, default=KIVI_GROUP,
                        help=f"--kv_quantizer kivi: tokens per key group (per-channel key scale / zero point) = "
                             f"values per value group (per-token value scale / zero point); default {KIVI_GROUP}, "
                             f"must divide head_dim (e.g. 32 or 64). Group statistics count in the byte budget")
    parser.add_argument("--fake_quant_bits", type=int, default=0, choices=[0, 2, 4],
                        help="With --kv_bits 16: same tokens as FP16 eviction, older ones quantized -> dequantized "
                             "once with --kv_quantizer (equal-token control)")
    parser.add_argument("--tar", type=str, default="on", choices=["on", "off"],
                        help="With --kv_bits 4/2 and infinipot-v: off = no TaR, the whole past budget by VaN "
                             "(ablation; ABLATION_NOTES.md)")
    parser.add_argument("--van", type=str, default="on", choices=["on", "off"],
                        help="With --kv_bits 4/2 and infinipot-v: off = no VaN, the whole past budget by TaR "
                             "(--adaptive_pooling then has no effect: it pools VaN)")
    parser.add_argument("--uniform_select", action="store_true",
                        help="With --kv_bits 4/2 and infinipot-v: keep the same byte budget of past tokens uniformly "
                             "spaced, without scores (--adaptive_pooling then has no effect)")
    parser.add_argument("--equal_bytes", action="store_true",
                        help="With --kv_bits 4/2: when the compression before the final block keeps every candidate "
                             "and leaves budget unused, keep the frames before the recent ones FP16 instead of "
                             "quantizing them, as many as fit, so the cache ends near the FP16 budget like FP16 "
                             "eviction (no selection changes)")
    parser.add_argument("--recent_fp16_frames", type=int, default=None,
                        help="Recent frames kept in FP16 with --kv_bits 4/2 and with the real --kept_kv_bits "
                             "storage (default: int(query_ratio * block_size))")
    parser.add_argument("--low_mem_prefill", type=str, default="auto", choices=["auto", "on", "off"],
                        help="Upload video pixels block by block "
                             "(auto: on iff kv_bits < 16)")
    parser.add_argument("--no_key_channel_norm", action="store_true",
                        help="Quantize raw keys instead of per-channel normalized keys")
    parser.add_argument("--attn_q_chunk", type=int, default=1024,
                        help="Query chunk of the quantized-KV attention")
    parser.add_argument("--attn_k_tile", type=int, default=4096,
                        help="Tokens per dequantized KV tile in the quantized-KV attention")
    parser.add_argument("--coverage_time_bin", type=int, default=1,
                        help="infinipot-v-coverage(-rand): frames per cell")
    parser.add_argument("--coverage_space_block", type=int, default=2,
                        help="infinipot-v-coverage(-rand): tokens per cell side (cells are squares of a frame's grid)")
    parser.add_argument("--dump_positions", type=int, default=0,
                        help="With --kv_bits 4/2: save the kept token positions of this many videos to "
                             "<output>/positions for scripts/kv_coverage.py")
    parser.add_argument("--decode_bench_tokens", type=int, default=0,
                        help="After each answer, time this many extra forced greedy decode steps on its cache "
                             "(EOS ignored; decode_bench_* fields, block path only). 0 = off")
    parser.add_argument("--no_compress_timer", action="store_true",
                        help="Do not time the compression calls (compress_time_s / compress_overhead_pct): skips "
                             "their torch.cuda.synchronize() calls")

    # Paper-matched sampling and memory budget
    parser.add_argument("--video_max_pixels", type=int, default=OfflineVideoEval.DEFAULT_MAX_PIXELS,
                        help="Per-frame pixel cap for qwen-vl-utils (0: qwen-vl-utils decides from total pixels)")
    parser.add_argument("--video_total_pixels", type=int, default=0,
                        help="Per-video pixel budget for qwen-vl-utils (0: its default). The paper's "
                             "384 frames x 130 tokens matches 24576*28*28 with --video_max_pixels 0")
    parser.add_argument("--kv_budget", type=int, default=0,
                        help="KV memory threshold M in vision tokens; sets block_size / compress_frame_num per video")
    parser.add_argument("--compress_ratio", type=float, default=0.75,
                        help="|C| / |M| with --kv_budget")

    # Sharding (one process per GPU; merge with scripts/merge_shards.py)
    parser.add_argument("--video_list", type=str, default=None,
                        help="File with one video_name (Video-MME: YouTube id) per line; only those videos' samples "
                             "are evaluated (applied before sharding)")
    parser.add_argument("--question_ids", type=str, default=None,
                        help="Comma-separated question_ids (Video-MME: e.g. 592-1,605-1); only those samples are "
                             "evaluated (after --video_list, before sharding)")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Split the dataset by video into this many shards")
    parser.add_argument("--shard_index", type=int, default=0,
                        help="Shard evaluated by this process")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error(f"--shard_index must be in [0, {args.num_shards})")
    question_ids = parse_question_ids(args.question_ids) if args.question_ids is not None else None
    if question_ids == []:
        parser.error("--question_ids lists no question id")

    # Initialize evaluator
    evaluator = OfflineVideoEval(
        model_path=args.model_path,
        max_frames_num=args.max_frames_num,
        block_size=args.block_size,
        compress_frame_num=args.compress_frame_num,
        compression_method=args.compression_method,
        tar_ratio=args.tar_ratio,
        query_ratio=args.query_ratio,
        adaptive_pooling=args.adaptive_pooling,
        load_dumped=args.load_dumped,
        per_frame=args.per_frame,
        verbose=args.verbose,
        kv_bits=args.kv_bits,
        recent_fp16_frames=args.recent_fp16_frames,
        low_mem_prefill=args.low_mem_prefill,
        key_channel_norm=not args.no_key_channel_norm,
        attn_q_chunk=args.attn_q_chunk,
        attn_k_tile=args.attn_k_tile,
        video_max_pixels=args.video_max_pixels,
        video_total_pixels=args.video_total_pixels,
        kv_budget=args.kv_budget,
        compress_ratio=args.compress_ratio,
        coverage_time_bin=args.coverage_time_bin,
        coverage_space_block=args.coverage_space_block,
        dump_positions=args.dump_positions,
        kept_kv_bits=args.kept_kv_bits,
        kv_quantizer=args.kv_quantizer,
        oscar_rotation_dir=args.oscar_rotation_dir,
        oscar_clip_k=args.oscar_clip_k,
        oscar_clip_v=args.oscar_clip_v,
        oscar_center_keys=not args.no_oscar_center_keys,
        fake_quant_bits=args.fake_quant_bits,
        kivi_residual=args.kivi_residual,
        kivi_group_size=args.kivi_group_size,
        tar=args.tar == "on",
        van=args.van == "on",
        uniform_select=args.uniform_select,
        compress_timer=not args.no_compress_timer,
        equal_bytes=args.equal_bytes,
        kept_kv_storage=args.kept_kv_storage,
        kept_overlap_diag=args.kept_overlap_diag,
        decode_bench_tokens=args.decode_bench_tokens,
        question_ids=question_ids,
    )

    # Load dataset
    dataset = evaluator.load_dataset(args.dataset, args.data_path)
    if args.video_list:
        total = len(dataset)
        dataset.data, missing = filter_by_video_list(dataset.data, read_video_list(args.video_list))
        print(f"Video list {args.video_list}: {len(dataset)} of {total} samples "
              f"({len({item['video_name'] for item in dataset.data})} videos; {len(missing)} listed videos not in "
              f"the dataset{': ' + ', '.join(missing[:10]) if missing else ''})")
        if not dataset.data:
            raise SystemExit(f"--video_list {args.video_list} matches no sample of {args.dataset}")
    if question_ids is not None:
        total = len(dataset)
        dataset.data, missing = filter_by_question_ids(dataset.data, question_ids)
        print(f"Question ids: {len(dataset)} of {total} samples")
        if missing:
            print(f"Warning: --question_ids without a sample{' (after --video_list)' if args.video_list else ''}: "
                  f"{', '.join(missing)}")
        if not dataset.data:
            raise SystemExit(f"--question_ids {args.question_ids} matches no sample of {args.dataset}")
    shard_tag = None
    if args.num_shards > 1:
        total = len(dataset)
        dataset.data = shard_by_video(dataset.data, args.num_shards, args.shard_index)
        shard_tag = f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
        print(f"Shard {args.shard_index}/{args.num_shards}: {len(dataset)} of {total} samples")

    if args.verbose:
        print(f"Dataset: {args.dataset}")
        print(f"Number of samples: {len(dataset)}")
        print(f"Model: {args.model_path}")
        print(f"Load dumped: {args.load_dumped}")
        print(f"Block processing: {args.use_block_processing}")
        if args.use_block_processing:
            print(f"Block size: {args.block_size}")
            print(f"Compress frames: {args.compress_frame_num}")
            print(f"Compression method: {args.compression_method}")
        print(f"\n=== Starting Evaluation ===")
    
    # Run evaluation
    results = evaluator.evaluate_dataset(
        dataset=dataset,
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        exp_tag=args.exp_tag,
        shard_tag=shard_tag
    )
    peak = results["efficiency"]["overall"].get("peak_mem_allocated_gib")
    if peak is not None:
        print(f"Peak GPU memory allocated (max over samples): {peak:.2f} GiB "
              f"(weights {evaluator.weights_mem_gib:.2f} GiB)")
    if args.dataset != "sample":
        print(f"\n=== Evaluation Complete ===")
        print(f"Overall Accuracy: {results['accuracy_statistics']['overall_accuracy']:.4f}")
        print(f"Total Questions: {results['accuracy_statistics']['total_questions']}")
        print(f"Total Correct: {results['accuracy_statistics']['total_correct']}")


if __name__ == "__main__":
    main()
