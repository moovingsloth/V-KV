"""
Qwen2-VL Inference with Integrated Vision-LLM Block Processing

This module integrates vision encoding and LLM block processing:
- Instead of encoding all video frames at once, we process them block by block
- Each block: Vision Tower (partial frames) -> Vision Tokens -> LLM Forward -> KV Compression
"""

import os
import json
import functools
from collections import Counter
import numpy as np
import torch
import time
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers import DynamicCache
from transformers.generation.streamers import BaseStreamer
from qwen_vl_utils import process_vision_info
import argparse
import hashlib
import subprocess

# Import utilities
from vkv.kvcache_utils import layer_pooling, process_kv_cache
from vkv.force_keep import ForceKeepMismatch, ForceKeepReplay, apply_kept_indices, pack_keep_mask, reference_dir
from vkv.attn_sparsity import AttnSparsityRecorder
from vkv.quant_kv import parse_layer_ranges, value_bits_from_layers, validate_quantonly_ab  # noqa: E402
from vkv.quant_kv import (QuantizedKVCache, KeptKVQuantizer, FakeQuantEviction, install_quant_attention,
                          tar_share_of_past, dynamic_cache_stats, load_oscar_rotations, OSCAR_CLIP_K, OSCAR_CLIP_V,
                          OSCAR_K_ROTATION, OSCAR_V_ROTATION, CORE_METHODS, QUANTIZERS, KIVI_GROUP, KIVI_RESIDUAL,
                          HeadMixKVCache, EvictionRecorder, HEADMIX_QUANTIZER, head_bits_summary, load_head_bits,
                          validate_head_bits, MIXED_KIVI_QUANTIZER, MIXED_2BIT_QUANTIZERS, mixed_bit_quantizer,
                          mixed_quantizer_label, load_layer_bits, layer_bits_spec_to_tensor, layer_bits_to_head_bits,
                          parse_layer_list)
from vkv.adaptive_bits import (ADAPTIVE_METHODS, ADAPTIVE_VERSION, CAP_THRESHOLD, PROBE_METHODS, QUERY_FRAMES,
                               SINK_FRAMES, QueryTap, decision_record, distance_scores, probe_scores, select_low_layers,
                               transplant_fp16)
from vkv.dataset_utils import ANSWER_MODES, EvalDataset, format_question, extract_answer, get_default_data_path


def git_repo_state(path=None):
    """Return {commit, dirty} for path (default: this file's repo). Empty commit if not a git tree."""
    root = path or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True)
    return {
        "commit": head.stdout.strip() if head.returncode == 0 else "",
        "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else False,
    }


GIB = 2 ** 30
EFFICIENCY_KEYS = ["peak_mem_allocated_gib", "peak_mem_reserved_gib", "prefill_time", "decode_time",
                   "retained_vision_tokens_per_head", "quant_tokens_per_head", "fp16_tokens", "kv_bytes",
                   "kv_bytes_if_fp16", "kv_bytes_if_quantized", "compress_time_s", "compress_overhead_pct"]
# kv_bits mixed only (HeadMixKVCache.stats): means over the samples, next to EFFICIENCY_KEYS
HEADMIX_EFFICIENCY_KEYS = ["effective_kv_bits", "kv_bytes_4bit", "kv_bytes_2bit", "effective_kv_bits_4bit",
                           "effective_kv_bits_2bit", "retained_vision_tokens_per_head_4bit",
                           "retained_vision_tokens_per_head_2bit", "max_kv_bytes_before_compress",
                           "kv_budget_before_compress"]


def _id_set(token_id):
    """Token id(s) as a set: an int, a list of ints (generation_config.eos_token_id may be either) or None"""
    if token_id is None:
        return set()
    if isinstance(token_id, (list, tuple, set)):
        return {int(t) for t in token_id}
    return {int(token_id)}


def count_generated_tokens(token_ids, eos_token_id=None, pad_token_id=None):
    """Newly generated tokens in token_ids (1-D, prompt already removed): up to and including the first EOS, and
    stopping before padding (model.generate pads rows that finished early). An id in both sets counts as EOS."""
    if torch.is_tensor(token_ids):
        token_ids = token_ids.reshape(-1).tolist()
    eos, pad = _id_set(eos_token_id), _id_set(pad_token_id)
    count = 0
    for token in token_ids:
        token = int(token)
        if token in eos:
            return count + 1
        if token in pad:
            break
        count += 1
    return count


def mask_tokens(logits, token_ids):
    """logits [batch, vocab] with token_ids (ids outside the vocabulary are ignored) set to -inf (a copy)"""
    ids = [i for i in token_ids if 0 <= i < logits.shape[-1]]
    if not ids:
        return logits
    logits = logits.clone()
    logits[:, ids] = float("-inf")
    return logits


class StopTokenMask:
    """model.generate logits processor of min_new_tokens: masks stop_ids while fewer than min_new_tokens tokens
    follow the prompt_len prompt tokens"""

    def __init__(self, prompt_len, min_new_tokens, stop_ids):
        self.prompt_len, self.min_new_tokens, self.stop_ids = prompt_len, min_new_tokens, list(stop_ids)

    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] - self.prompt_len < self.min_new_tokens:
            return mask_tokens(scores, self.stop_ids)
        return scores


def tokens_per_second(tokens, decode_time_s):
    """tokens / decode_time_s; None if either is missing, no token was timed or the time is not positive"""
    if tokens is None or decode_time_s is None or tokens <= 0 or decode_time_s <= 0:
        return None
    return tokens / decode_time_s


def decode_summary(results):
    """Means of the per-question decode fields over the rows that have them (rows of a partial.jsonl written before
    they were logged have none) and the total rate sum(decode_timed_tokens) / sum(decode_time_s); None without data"""
    summary = {}
    for key, name in (("gen_tokens", "decode_gen_tokens_mean"), ("decode_time_s", "decode_time_s_mean"),
                      ("decode_tok_per_s", "decode_tok_per_s_mean")):
        values = [r[key] for r in results if r.get(key) is not None]
        summary[name] = sum(values) / len(values) if values else None
    pairs = [(r["decode_timed_tokens"], r["decode_time_s"]) for r in results
             if r.get("decode_timed_tokens") is not None and r.get("decode_time_s") is not None]
    summary["decode_tok_per_s_total"] = tokens_per_second(sum(n for n, _ in pairs), sum(t for _, t in pairs))
    return summary


def sample_next_token(logits, sampling=None, generator=None):
    """Next token of the block-path decode loop. sampling None: greedy argmax (unchanged default).
    Otherwise a dict with temperature, top_p, top_k (0: off): temperature scaling, top-k, then nucleus (top-p)
    filtering as in transformers' samplers, and one torch.multinomial draw from `generator`."""
    if not sampling:
        return logits.argmax(dim=-1).unsqueeze(1)
    logits = logits.float() / max(float(sampling["temperature"]), 1e-8)
    top_k = int(sampling.get("top_k") or 0)
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    top_p = float(sampling.get("top_p", 1.0))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=False, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum <= (1 - top_p)
        remove[..., -1:] = False  # always keep the most likely token
        logits = logits.masked_fill(remove.scatter(-1, sorted_idx, remove), float("-inf"))
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def question_seed(base_seed, key):
    """Per-question seed: independent of sharding and order, so a question gets the same draw in any shard."""
    return (int(base_seed) * 1_000_003 + int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)) % (2 ** 63)


class FirstTokenTimer(BaseStreamer):
    """model.generate streamer that only takes a timestamp: generate puts the prompt first, then each new token;
    first_token_time is the perf_counter time (after a GPU synchronization) when the first new token arrives"""

    def __init__(self, sync=None):
        self.sync = sync
        self.prompt_seen = False
        self.first_token_time = None

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
        elif self.first_token_time is None:
            if self.sync is not None:
                self.sync()
            self.first_token_time = time.perf_counter()

    def end(self):
        pass


def retained_dump_layers(num_layers):
    """Layers whose kept tokens --dump_retained_tokens saves: first, middle, last"""
    return sorted({0, num_layers // 2, num_layers - 1})


def vision_token_grid(mrope, token_per_frame):
    """(frame, row, col) [n_vis] of every vision token from its M-RoPE position ids mrope [3, n_vis] (t, h, w):
    frame = rank of t among the video's temporal positions, row / col = h / w minus their minimum. Raises if that
    disagrees with the token order (frame-major, then row-major within the frame)"""
    t, h, w = (mrope[i].long() for i in range(3))
    frame = torch.searchsorted(torch.unique(t), t)
    row, col = h - h.min(), w - w.min()
    grid_w = int(col.max()) + 1
    order = frame * token_per_frame + row * grid_w + col
    if not torch.equal(order, torch.arange(mrope.shape[1], device=mrope.device)):
        raise RuntimeError("M-RoPE positions of the vision tokens do not follow frame-major, row-major order")
    return frame, row, col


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
    """Mean of the per-sample efficiency fields (max for peak memory) over the samples that have them, and the decode
    speed fields (decode_summary)"""
    summary = {"num_samples": len(results)}
    for key in EFFICIENCY_KEYS:
        values = [r[key] for r in results if r.get(key) is not None]
        if not values:
            continue
        summary[key] = max(values) if key.startswith("peak_mem") else sum(values) / len(values)
    mixed = [r for r in results if r.get("kv_bits") == "mixed"]
    if mixed:
        # Same memory = same stored bytes: the byte cap (the FP16 cap of the uniform runs) and how close each run got
        for key in HEADMIX_EFFICIENCY_KEYS:
            values = [r[key] for r in mixed if r.get(key) is not None]
            if values:
                summary[key] = sum(values) / len(values)
        capped = [r for r in mixed if r.get("kv_budget_before_compress")]
        if capped:
            summary["max_kv_bytes_over_budget"] = max(r["max_kv_bytes_before_compress"] / r["kv_budget_before_compress"]
                                                      for r in capped)
        summary["kv_budget_ok_all"] = all(r.get("kv_budget_ok", False) for r in mixed)
        per_head = [r["retained_vision_tokens_per_kv_head"] for r in mixed if r.get("retained_vision_tokens_per_kv_head")]
        if per_head:
            summary["retained_vision_tokens_per_kv_head"] = torch.tensor(per_head, dtype=torch.float64).mean(0).tolist()
        adaptive = [r for r in mixed if "n_2bit_layers" in r]
        if adaptive:
            # --layer_bits_adaptive: realized 2-bit layers per question (None: no compression, bits unused)
            counts = [r["n_2bit_layers"] for r in adaptive if r["n_2bit_layers"] is not None]
            summary["n_undecided"] = len(adaptive) - len(counts)
            summary["n_2bit_layers_mean"] = sum(counts) / len(counts) if counts else None
            summary["n_2bit_layers_min"] = min(counts) if counts else None
            summary["n_2bit_layers_max"] = max(counts) if counts else None
            times = [r["adaptive_decision_time_s"] for r in adaptive if r.get("adaptive_decision_time_s") is not None]
            summary["adaptive_decision_time_s"] = sum(times) / len(times) if times else None
    summary.update(decode_summary(results))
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

    config = final_results.get("experiment_config", {})
    if config.get("kv_bits") == "mixed":
        # Head-wise mixed precision: which heads were 4 / 2 bit (the matrix itself is in results.json)
        for key in ("avg_kv_bits", "n_heads_4bit", "n_heads_2bit", "head_bits_path", "head_bits_sha256"):
            simple_results[key] = config.get(key)
        # Layer-wise mixed precision (--layer_bits / --high_bit_layers, docs/layermix.md): only when set
        for key in ("mixed_2bit_quantizer", "high_bit_layers", "layer_bits_path", "layer_bits_sha256",
                    "layer_bits_adaptive"):
            if key in config:
                simple_results[key] = config[key]
        if "layer_bits_adaptive" in config:
            # Realized 2-bit layer counts over the decided questions
            eff = final_results["efficiency"]["overall"]
            for key in ("n_2bit_layers_mean", "n_2bit_layers_min", "n_2bit_layers_max", "n_undecided"):
                simple_results[key] = eff.get(key)
    if "durations" in config:
        # --durations: only the evaluated durations (the others have no question and would read 0)
        for duration in ("short", "medium", "long"):
            if duration not in config["durations"]:
                simple_results.pop(duration, None)
        simple_results["durations"] = config["durations"]
    if "excluded_videos" in config:
        # --exclude_calibration_videos: the questions left out of these numbers
        for key in ("exclude_calibration_videos", "excluded_videos", "excluded_questions"):
            simple_results[key] = config[key]
    repo = git_repo_state()
    simple_results["git_commit"] = repo["commit"]
    simple_results["git_dirty"] = repo["dirty"]
    with open(os.path.join(output_path, "accuracy.json"), 'w') as f:
        json.dump(simple_results, f, indent=2)
    with open(os.path.join(output_path, "efficiency.json"), 'w') as f:
        json.dump(final_results["efficiency"], f, indent=2)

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


def calibration_items(data, num_videos):
    """
    The OSCAR calibration videos (scripts/calibration/oscar_calibrate.py pick_videos): one video per task in turn (tasks sorted
    by name), each video's first question in dataset order, until num_videos videos
    """
    by_task = {}
    for item in data:
        by_task.setdefault(item["task_type"], {}).setdefault(item["video"], item)
    queues = [list(by_task[t].values()) for t in sorted(by_task)]
    picked = []
    while len(picked) < num_videos and any(queues):
        for q in queues:
            if q and len(picked) < num_videos:
                picked.append(q.pop(0))
    return picked


def video_key(video_path):
    """<task dir>/<file name> of a video path: the same video under any data root (calibration.json lists the
    paths of the machine that calibrated)"""
    return "/".join(os.path.normpath(video_path).split(os.sep)[-2:])


def calibration_exclusion(data, num_videos, rotation_dir=None):
    """
    --exclude_calibration_videos: (sorted video keys of the first num_videos calibration videos of `data`, number of
    questions on them). If rotation_dir has a calibration.json listing videos, its first num_videos must be the
    same videos (else ValueError: the dataset is not the one the rotations were calibrated on)
    """
    keys = sorted({video_key(item["video"]) for item in calibration_items(data, num_videos)})
    if len(keys) < num_videos:
        raise ValueError(f"exclude_calibration_videos {num_videos}: the dataset has only {len(keys)} videos")
    calib = os.path.join(rotation_dir, "calibration.json") if rotation_dir else None
    if calib and os.path.exists(calib):
        with open(calib) as f:
            listed = [v["video"] for v in json.load(f).get("videos", [])][:num_videos]
        if listed and sorted(video_key(v) for v in listed) != keys:
            raise ValueError(f"exclude_calibration_videos {num_videos}: pick_videos gives {keys}, but {calib} lists "
                             f"{sorted(video_key(v) for v in listed)}")
    wanted = set(keys)
    return keys, sum(video_key(item["video"]) in wanted for item in data)


def exclude_videos(data, keys):
    """Samples of `data` whose video_key is not in keys, in order"""
    keys = set(keys)
    return [item for item in data if video_key(item["video"]) not in keys]


def filter_by_question_list(data, question_ids):
    """(samples whose str(question_id) is in question_ids, listed ids without a sample)"""
    wanted = set(question_ids)
    kept = [item for item in data if str(item.get("question_id")) in wanted]
    found = {str(item.get("question_id")) for item in kept}
    return kept, [qid for qid in question_ids if qid not in found]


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
    sampling = None  # set by main() with --do_sample
    _gen = None
    _qseed = 0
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
                 compress_timer=True, equal_bytes=False, head_bits=None, layer_bits=None,
                 mixed_2bit_quantizer="oscar", dump_retained_tokens=False, dump_keep_steps=False,
                 force_keep_indices_from=None, attn_sparsity_dir=None, attn_sparsity_mass=0.95,
                 answer_mode="letter", max_new_tokens=None, min_new_tokens=0, sys_fp16_tokens=None,
                 value_4bit_layers=None,
                 layer_bits_adaptive=None, adaptive_budget_low_layers=None):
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
            kv_bits: 16 = FP16 eviction (original); 8 / 4 / 2 = store selected past tokens at that bit width.
                With 4 / 2, block_size and compress_frame_num are FP16-equivalent byte budgets before / after
                compression. "mixed" = the INT path with a bit width per KV head from head_bits
                (quant_kv.HeadMixKVCache; docs/headmix.md)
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
                <output>/positions/<video>.pt, for scripts/analysis/kv_coverage.py
            kept_kv_bits: 16 = FP16 (original); 4 / 2 = FP16 eviction unchanged (same tokens kept), but every kept
                vision token is stored in INT4 / INT2, the last block too before the question (kv_bits must be 16)
            kv_quantizer: "minmax" (groups of 64, key channel normalization), "oscar" (OSCAR rotation + clipping,
                quant_kv.oscar_quantize) or "kivi" (KIVI: keys per channel over groups of 32 tokens, values per token
                in groups of 32, >= 128 most recent tokens FP16; docs/kivi_int4.md) for the INT storage (kv_bits < 16)
                or the fake quantization (kept_kv_bits supports "minmax" only, fake_quant_bits not "kivi")
            oscar_rotation_dir: Directory with the OSCAR rotations (k_rotation_qqt_r_h_pbr.pt,
                v_rotation_sst_r_h_pbr.pt from scripts/calibration/oscar_calibrate.py)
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
                infinipot-v; ablations, docs/ablation_notes.md). tar=False: the whole past budget by VaN (pooled with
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
            head_bits: kv_bits "mixed" only: path of a .json / .npy file or a [layers][kv heads] matrix of 4 / 2.
                4-bit heads are KIVI (kivi_group_size, kivi_residual), 2-bit heads OSCAR (oscar_rotation_dir and
                the oscar_* options); kv_quantizer must be left at its default
            layer_bits: kv_bits "mixed" only, instead of head_bits: one bit width (4 / 2) per decoder layer, given to
                every KV head of the layer (docs/layermix.md). A .json path, a [layers] list, or a dict
                {"layer_bits": [...]} / {"high_bit_layers": [...], "high_bits": 4, "low_bits": 2}
            mixed_2bit_quantizer: kv_bits "mixed" only: INT format of the 2-bit heads, "oscar" (default, headmix) or
                "kivi" (every head KIVI with kivi_group_size / kivi_residual; no oscar_rotation_dir needed)
            dump_retained_tokens: Save the (frame, row, col) of the vision tokens kept after prefill, per question,
                for retained_dump_layers() x every KV head, split FP16 / quantized, to
                <output>/retained_tokens/<question_id>.npz (scripts/analysis/retained_token_summary.py). Block path only;
                not with kept_kv_bits / fake_quant_bits. Also the global positions (L{l}_H{h}_kv_idx), the KV
                tokens before / after every compression and the adaptive pooling metadata (_retained_tokens)
            dump_keep_steps: With dump_retained_tokens (kv_bits 16): dump every layer and the keep mask of every
                compression step (force_keep.py), the reference for force_keep_indices_from
            force_keep_indices_from: Directory of the retained_tokens npz of a reference run with dump_keep_steps:
                every compression keeps exactly the reference's tokens per layer and head (no TaR / VaN / pooling)
                and kv_bits 4 / 2 quantize them (QuantKVLayer.compress_forced); kv_bits mixed per head group in
                the head's format (HeadMixKVCache.compress_forced). Same blocks as the FP16 path; a missing
                question or any difference from the reference raises
            attn_sparsity_dir: Save the attention sparsity of every decoding step (every layer and query head) per
                question to <dir>/<question_id>.npz (attn_sparsity.py, docs/quantonly.md). Block path only. A side
                computation from the same queries and keys; its time is attn_sparsity_time_s per question
            attn_sparsity_mass: Probability mass of attn_sparsity_dir: sparsity = 1 - k / N with k the fewest keys
                holding this much of the attention
            answer_mode: "letter" (default: the dataset's prompt, first option letter of the response) or "reason"
                (Video-MME: the letter first, then why; the first standalone option letter is the prediction).
                dataset_utils.format_question / extract_answer
            max_new_tokens: Generated tokens at most (None: MAX_GEN_TOKENS, 300)
            min_new_tokens: Generated tokens at least (default 0: unchanged). The stop tokens (stop_token_ids: EOS,
                <|im_end|>, <|endoftext|>, <|im_start|>) are masked out of the argmax of the first min_new_tokens
                steps. Reason mode needs it: Qwen2-VL-7B answers the letter and ends the turn (smoke job 123685: 2
                tokens, "C" + <|im_end|>), so without it there is no explanation and one decode step
            layer_bits_adaptive: kv_bits "mixed" only, instead of head_bits / layer_bits: decide the 2-bit layers per
                video at its first compression (adaptive_bits.py, docs/adaptive_layer_bits.md): "probe_topk",
                "probe_cap" or "dist_topk"
            adaptive_budget_low_layers: with layer_bits_adaptive: K, the number of 2-bit layers per video (exactly K
                for the topk methods, at most K for probe_cap); 1 <= K < layers
        """
        if kv_bits not in (16, 8, 4, 2, "mixed"):
            raise ValueError(f"kv_bits must be 16, 8, 4, 2 or mixed, got {kv_bits}")
        if mixed_2bit_quantizer not in MIXED_2BIT_QUANTIZERS:
            raise ValueError(f"mixed_2bit_quantizer must be one of {', '.join(MIXED_2BIT_QUANTIZERS)}, "
                             f"got {mixed_2bit_quantizer}")
        if layer_bits_adaptive is not None:
            if layer_bits_adaptive not in ADAPTIVE_METHODS:
                raise ValueError(f"layer_bits_adaptive must be one of {', '.join(ADAPTIVE_METHODS)}, "
                                 f"got {layer_bits_adaptive}")
            if kv_bits != "mixed":
                raise ValueError("layer_bits_adaptive needs kv_bits mixed")
            if head_bits is not None or layer_bits is not None:
                raise ValueError("layer_bits_adaptive decides the bits itself; do not give head_bits / layer_bits")
            if adaptive_budget_low_layers is None:
                raise ValueError("layer_bits_adaptive needs adaptive_budget_low_layers (2-bit layers per video)")
        elif adaptive_budget_low_layers is not None:
            raise ValueError("adaptive_budget_low_layers needs layer_bits_adaptive")
        if kv_bits == "mixed":
            if head_bits is None and layer_bits is None and layer_bits_adaptive is None:
                raise ValueError("kv_bits mixed needs head_bits (a bit width per KV head) or layer_bits")
            if head_bits is not None and layer_bits is not None:
                raise ValueError("head_bits and layer_bits are exclusive; give one")
            label = mixed_quantizer_label(mixed_2bit_quantizer)
            if kv_quantizer not in ("minmax", label):
                raise ValueError(f"kv_bits mixed fixes the quantizer per head (4: kivi, 2: {mixed_2bit_quantizer}); "
                                 f"leave kv_quantizer at its default, got {kv_quantizer}")
            if equal_bytes or dump_positions:
                raise NotImplementedError("equal_bytes and dump_positions are not supported with kv_bits mixed")
            kv_quantizer = label
        elif head_bits is not None:
            raise ValueError("head_bits needs kv_bits mixed")
        elif layer_bits is not None:
            raise ValueError("layer_bits needs kv_bits mixed")
        elif mixed_2bit_quantizer != "oscar":
            raise ValueError("mixed_2bit_quantizer needs kv_bits mixed")
        elif kv_quantizer in (HEADMIX_QUANTIZER, MIXED_KIVI_QUANTIZER):
            raise ValueError(f"kv_quantizer {kv_quantizer} is set by kv_bits mixed")
        int_kv = kv_bits != 16  # the INT KV storage path (QuantizedKVCache / HeadMixKVCache)
        if low_mem_prefill not in ("auto", "on", "off"):
            raise ValueError(f"low_mem_prefill must be auto, on or off, got {low_mem_prefill}")
        if equal_bytes and kv_bits == 16:
            raise ValueError("equal_bytes fills the INT KV path's byte budget; use it with kv_bits 4 or 2")
        self.equal_bytes = equal_bytes
        if int_kv and kv_budget:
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
        if kept_kv_bits < 16 and int_kv:
            raise ValueError("kept_kv_bits quantizes the FP16 eviction path; use it with kv_bits 16")
        if fake_quant_bits not in (0, 2, 4):
            raise ValueError(f"fake_quant_bits must be 0, 2 or 4, got {fake_quant_bits}")
        if fake_quant_bits and int_kv:
            raise ValueError("fake_quant_bits simulates quantization in the FP16 path; use it with kv_bits 16")
        if fake_quant_bits and kept_kv_bits < 16:
            raise ValueError("fake_quant_bits and kept_kv_bits both quantize the FP16 eviction path; use one")
        if kv_quantizer not in QUANTIZERS + (HEADMIX_QUANTIZER, MIXED_KIVI_QUANTIZER):
            raise ValueError(f"kv_quantizer must be one of {', '.join(QUANTIZERS)}, got {kv_quantizer}")
        if kv_quantizer == "kivi" and (kept_kv_bits < 16 or fake_quant_bits):
            raise NotImplementedError("kv_quantizer kivi supports the INT storage (kv_bits 4 / 2) only")
        # kivi_group_size also sets the KIVI INT4 value groups of value_4bit_layers (condition B, kv_quantizer oscar)
        if (kivi_group_size != KIVI_GROUP and kv_quantizer not in ("kivi", HEADMIX_QUANTIZER, MIXED_KIVI_QUANTIZER)
                and not (kv_quantizer == "oscar" and value_4bit_layers is not None)):
            raise ValueError(f"kivi_group_size applies to kv_quantizer kivi (or oscar with value_4bit_layers) only, "
                             f"got {kv_quantizer}")
        if kivi_group_size < 1:
            raise ValueError(f"kivi_group_size must be positive, got {kivi_group_size}")
        if kv_quantizer == "oscar" and not oscar_rotation_dir:
            raise ValueError("kv_quantizer oscar needs oscar_rotation_dir")
        if kv_quantizer == "oscar" and kept_kv_bits < 16:
            raise NotImplementedError("kept_kv_bits (KeptKVQuantizer) supports kv_quantizer minmax only")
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
        if dump_retained_tokens and (kept_kv_bits < 16 or fake_quant_bits):
            raise NotImplementedError("dump_retained_tokens splits FP16 / INT storage of kv_bits 16 / 4 / 2; "
                                      "kept_kv_bits and fake_quant_bits are not supported")
        self.dump_retained_tokens = dump_retained_tokens
        if dump_keep_steps and not (dump_retained_tokens and kv_bits == 16):
            raise ValueError("dump_keep_steps records the FP16 path's compression steps; use it with "
                             "dump_retained_tokens and kv_bits 16")
        self.dump_keep_steps = dump_keep_steps
        if kv_bits == "mixed" and dump_retained_tokens:
            raise NotImplementedError("dump_retained_tokens with kv_bits mixed (heads hold different FP16 / INT "
                                      "splits); force_keep_indices_from checks the kept tokens itself")
        if force_keep_indices_from is not None:
            if kept_kv_bits < 16 or fake_quant_bits:
                raise NotImplementedError("force_keep_indices_from with kept_kv_bits / fake_quant_bits")
            if equal_bytes:
                raise ValueError("force_keep_indices_from fixes the kept tokens; equal_bytes would keep others FP16")
            if not os.path.isdir(force_keep_indices_from):
                raise FileNotFoundError(f"force_keep_indices_from: no directory {force_keep_indices_from}")
        self.force_keep_dir = force_keep_indices_from
        # Quantization-only ablations (docs/quantonly_ab.md; --kv_bits 2 --kv_quantizer oscar with replay only):
        # system tokens past the first sys_fp16_tokens stored INT2, values of value_4bit_layers in KIVI INT4
        self.sys_fp16_tokens = sys_fp16_tokens
        self.value_4bit_layers = None if value_4bit_layers is None else list(value_4bit_layers)
        self.value_bits_per_layer = None  # set after the model is loaded
        if not 0.0 < attn_sparsity_mass <= 1.0:
            raise ValueError(f"attn_sparsity_mass must be in (0, 1], got {attn_sparsity_mass}")
        self.attn_sparsity_dir = attn_sparsity_dir
        if answer_mode not in ANSWER_MODES:
            raise ValueError(f"answer_mode must be one of {', '.join(ANSWER_MODES)}, got {answer_mode}")
        self.answer_mode = answer_mode
        # Recorded in the config only when passed (tests set MAX_GEN_TOKENS directly to shorten the decode)
        self.max_new_tokens_arg = max_new_tokens
        if max_new_tokens is not None:
            if max_new_tokens < 1:
                raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
            self.MAX_GEN_TOKENS = max_new_tokens
        if not 0 <= min_new_tokens <= self.MAX_GEN_TOKENS:
            raise ValueError(f"min_new_tokens must be in [0, max_new_tokens={self.MAX_GEN_TOKENS}], "
                             f"got {min_new_tokens}")
        self.min_new_tokens = min_new_tokens
        self.attn_sparsity_mass = attn_sparsity_mass
        self.sparsity = None  # AttnSparsityRecorder (attn_sparsity_dir), created with the model
        self.force_replay = None  # ForceKeepReplay of the current question
        self.force_ref = self.force_ref_name = None  # its reference npz (dict) and file name
        self.force_stats = None
        self.keep_masks = None
        self.kv_steps = None  # (frames seen, KV tokens before, after) of every compression (dump_retained_tokens)
        self.retained_snapshot = None  # kept token positions at the end of prefill (dump_retained_tokens)
        self.retained_pending = None  # (snapshot, position ids, ...) for _retained_tokens after the timings
        self.last_retained = None
        if adaptive_pooling and int_kv and (not van or uniform_select):
            print("Note: adaptive pooling pools the VaN scores; with van off / uniform_select it has no effect")
        self.kept_kv_bits = kept_kv_bits
        self.kv_bits = kv_bits
        self.int_kv = int_kv
        # kv_bits mixed: [layers, kv heads] bits (set_head_bits), its file and sha256
        self.head_bits = self.head_bits_path = self.head_bits_sha256 = None
        # kv_bits mixed with layer_bits: [layers] bits (set_layer_bits), its file and sha256; 2-bit INT format
        self.layer_bits = self.layer_bits_path = self.layer_bits_sha256 = None
        self.mixed_2bit_quantizer = mixed_2bit_quantizer
        # --layer_bits_adaptive: {"method", "budget_low_layers"} (set_adaptive_layer_bits); last_adaptive: the
        # decision of the latest prefill (adaptive_bits.decision_record)
        self.adaptive = None
        self.last_adaptive = None
        # --durations (Video-MME): the durations kept before sharding, recorded in the config (set by main)
        self.duration_filter = None
        # --exclude_calibration_videos: {"exclude_calibration_videos", "excluded_videos", "excluded_questions"} of
        # the whole dataset (set by main; the same in every shard), recorded in the config and accuracy.json
        self.excluded = None
        # Set dump_evict to record every vision token's eviction score in the next INT prefill (last_evict_dump)
        self.dump_evict = False
        self.last_evict_dump = None
        self.fake_quant_bits = fake_quant_bits
        self.kv_quantizer = kv_quantizer
        self.oscar_rotation_dir = oscar_rotation_dir
        self.oscar_clip_k, self.oscar_clip_v = oscar_clip_k, oscar_clip_v
        self.oscar_center_keys = oscar_center_keys
        self.kivi_residual = kivi_residual
        self.kivi_group_size = kivi_group_size
        self.recent_fp16_frames = (int(query_ratio * block_size) if recent_fp16_frames is None
                                   else recent_fp16_frames)
        self.low_mem = low_mem_prefill == "on" or (low_mem_prefill == "auto" and int_kv)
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
        if self.int_kv or attn_sparsity_dir:
            # attn_sparsity_dir: the wrapper also reports FP16 (DynamicCache) attention calls while recording
            install_quant_attention()
        if attn_sparsity_dir:
            text_config = getattr(self.model.config, "text_config", self.model.config)
            self.sparsity = AttnSparsityRecorder(len(self.model.model.language_model.layers),
                                                 text_config.num_attention_heads, attn_sparsity_mass, self._sync)
        self.oscar_rot_k = self.oscar_rot_v = None
        if self.kv_quantizer == "oscar":
            self._load_oscar_rotations()
        if kv_bits == "mixed":
            if layer_bits_adaptive is not None:
                self.set_adaptive_layer_bits(layer_bits_adaptive, adaptive_budget_low_layers)
            elif layer_bits is not None:
                self.set_layer_bits(layer_bits)
            else:
                self.set_head_bits(head_bits)
        if self.value_4bit_layers is not None:
            self.value_bits_per_layer = value_bits_from_layers(self.value_4bit_layers, self._kv_shape()[0])
        if self.sys_fp16_tokens is not None or self.value_bits_per_layer is not None:
            if self.force_keep_dir is None:
                raise ValueError("sys_fp16_tokens / value_4bit_layers need force_keep_indices_from (replay only)")
            validate_quantonly_ab(self.sys_fp16_tokens, self.value_bits_per_layer, self._kv_shape()[0],
                                  self.kv_bits, self.kv_quantizer)
        self.weights_mem_gib = torch.cuda.memory_allocated() / GIB if torch.cuda.is_available() else None
    
    def _load_oscar_rotations(self):
        num_layers, _, head_dim = self._kv_shape()
        self.oscar_rot_k = load_oscar_rotations(os.path.join(self.oscar_rotation_dir, OSCAR_K_ROTATION),
                                                num_layers, head_dim)
        self.oscar_rot_v = load_oscar_rotations(os.path.join(self.oscar_rotation_dir, OSCAR_V_ROTATION),
                                                num_layers, head_dim)

    def set_head_bits(self, head_bits):
        """
        kv_bits mixed: bit width per KV head for the next prefills, from a .json / .npy path or a [layers][kv heads]
        matrix of 4 / 2 (validated against the model). Loads the OSCAR rotations the first time a head is 2-bit.
        """
        if self.kv_bits != "mixed":
            raise ValueError("set_head_bits needs kv_bits mixed")
        num_layers, num_kv_heads, _ = self._kv_shape()
        if isinstance(head_bits, (str, os.PathLike)):
            path = os.fspath(head_bits)
            bits = load_head_bits(path, num_layers, num_kv_heads)
            with open(path, "rb") as f:
                self.head_bits_sha256 = hashlib.sha256(f.read()).hexdigest()
            self.head_bits_path = os.path.abspath(path)
        else:
            bits = validate_head_bits(head_bits, num_layers, num_kv_heads)
            self.head_bits_path = self.head_bits_sha256 = None
        if self.mixed_2bit_quantizer == "oscar" and bool((bits == 2).any()) and self.oscar_rot_k is None:
            if not self.oscar_rotation_dir:
                raise ValueError("2-bit heads use OSCAR: kv_bits mixed with a 2-bit head needs oscar_rotation_dir")
            self._load_oscar_rotations()
        self.head_bits = bits

    def set_layer_bits(self, layer_bits):
        """
        kv_bits mixed, layer-wise: one bit width per decoder layer (docs/layermix.md) from a .json path, a [layers]
        list or a {"layer_bits"} / {"high_bit_layers", "high_bits", "low_bits"} dict; every KV head of a layer gets
        the layer's width (set_head_bits with the expanded [layers, kv heads] matrix)
        """
        num_layers, num_kv_heads, _ = self._kv_shape()
        path = sha = None
        if isinstance(layer_bits, (str, os.PathLike)):
            path = os.fspath(layer_bits)
            bits = load_layer_bits(path, num_layers)
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            path = os.path.abspath(path)
        else:
            bits = layer_bits_spec_to_tensor(layer_bits, num_layers)
        self.set_head_bits(layer_bits_to_head_bits(bits, num_kv_heads))
        self.layer_bits, self.layer_bits_path, self.layer_bits_sha256 = bits, path, sha
        # One log line per run so a smoke job shows the per-layer bits it really used (docs/layermix.md)
        print(f"[layermix] layer_bits={bits.tolist()} high_bit_layers={[i for i, b in enumerate(bits.tolist()) if b == 4]} "
              f"two_bit_quantizer={self.mixed_2bit_quantizer} file={path} sha256={sha}", flush=True)

    def set_adaptive_layer_bits(self, method, budget_low_layers):
        """
        kv_bits mixed, adaptive layer-wise bits (docs/adaptive_layer_bits.md): every video's bits are decided at its
        first compression (_adaptive_decide). Until then the cache is built all 4-bit as a placeholder (nothing is
        quantized before the first compression, so the placeholder never stores a code)
        """
        num_layers, num_kv_heads, _ = self._kv_shape()
        k = int(budget_low_layers)
        if not 1 <= k < num_layers:
            raise ValueError(f"adaptive_budget_low_layers must be in 1..{num_layers - 1}, got {budget_low_layers}")
        self.set_head_bits(torch.full((num_layers, num_kv_heads), 4, dtype=torch.int64))
        if self.mixed_2bit_quantizer == "oscar" and self.oscar_rot_k is None:
            if not self.oscar_rotation_dir:
                raise ValueError("2-bit layers use OSCAR: layer_bits_adaptive needs oscar_rotation_dir")
            self._load_oscar_rotations()
        self.adaptive = {"method": method, "budget_low_layers": k}
        print(f"[adaptive-bits] method={method} budget_low_layers={k} of {num_layers} "
              f"two_bit_quantizer={self.mixed_2bit_quantizer} version={ADAPTIVE_VERSION}", flush=True)

    def adaptive_config(self):
        """Provenance of --layer_bits_adaptive: method, budget and the fixed constants of the rule"""
        method = self.adaptive["method"]
        return {"method": method, "budget_low_layers": self.adaptive["budget_low_layers"],
                "version": ADAPTIVE_VERSION, "decision": "first compression of each video, fixed afterwards",
                "query_frames": QUERY_FRAMES,
                **({"cap_threshold": CAP_THRESHOLD} if method == "probe_cap" else {}),
                **({"sink_frames": SINK_FRAMES} if method == "dist_topk" else {})}

    def uses_quantizer(self, name):
        """Whether the INT storage (or fake quantization) uses quantizer `name` for some head"""
        if self.kv_bits == "mixed":
            present = set(self.head_bits.flatten().tolist())
            if self.adaptive is not None:
                present.add(2)  # any layer may become 2-bit
            return any(mixed_bit_quantizer(self.mixed_2bit_quantizer)[b] == name for b in present)
        return self.kv_quantizer == name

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
        with torch.no_grad():
            inputs.pop("second_per_grid_ts", None) # for qwen2
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(self.model.device)
            # Prefill and decode share this one call. Decode boundary: the streamer only timestamps the first new
            # token, i.e. the end of the prefill forward that emits it, so the window holds the other gen_tokens - 1
            # forwards: decode_tok_per_s divides those (decode_timed_tokens) and is null for a one-token answer (the
            # block path's window also holds the forward emitting the first token: see block_process)
            timer = FirstTokenTimer(self._sync)
            extra = {}
            if self.min_new_tokens:
                # Same masking as the block path (_generation_stage): no stop token before min_new_tokens
                extra["logits_processor"] = [StopTokenMask(inputs["input_ids"].shape[-1], self.min_new_tokens,
                                                           sorted(self.stop_token_ids()))]
            if self.sampling:
                from transformers import set_seed
                set_seed(self._qseed)
                extra.update(do_sample=True, temperature=self.sampling["temperature"],
                             top_p=self.sampling["top_p"], top_k=self.sampling["top_k"])
            generated_ids = self.model.generate(**inputs, max_new_tokens=self.MAX_GEN_TOKENS, streamer=timer,
                                                **extra)
            self._sync()
            decode_end = time.perf_counter()

            # Decode output (same as original code)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            gen_config = self.model.generation_config
            gen_tokens = count_generated_tokens(generated_ids_trimmed[0], gen_config.eos_token_id,
                                                gen_config.pad_token_id)
            if timer.first_token_time is None:
                self.last_stats = self._decode_stats(gen_tokens, None, 0)
            else:
                self.last_stats = self._decode_stats(gen_tokens, decode_end - timer.first_token_time,
                                                     max(gen_tokens - 1, 0))
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response = output_text[0]
        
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
            quantizer: KeptKVQuantizer storing the kept vision tokens in INT (None: FP16)
            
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
        # dump_retained_tokens / force_keep_indices_from (FP16 cache): global positions [KV heads, cached vision
        # tokens] of the dumped (forced: all) layers' cache, in cache order (process_kv_cache's kept_indices index the
        # same vision part). A QuantizedKVCache / HeadMixKVCache (forced INT run) knows its positions itself.
        replay = self.force_replay
        track = None
        if (self.dump_retained_tokens or replay is not None) and not isinstance(past_key_values,
                                                                                (QuantizedKVCache, HeadMixKVCache)):
            num_layers, num_kv_heads, _ = self._kv_shape()
            track = {l: torch.empty(num_kv_heads, 0, dtype=torch.long, device=position_ids_full.device)
                     for l in self._dump_layers(num_layers)}
        keep_masks = [] if self.dump_keep_steps else None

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
            if track is not None:
                block_pos = torch.arange(system_size + frame_start * token_per_frame,
                                         system_size + frame_end * token_per_frame, device=position_ids_full.device)
                for l in track:
                    track[l] = torch.cat([track[l], block_pos.expand(track[l].shape[0], -1)], dim=1)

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
                if replay is not None:
                    kept_indices = self._timed_compress(self._force_compress, past_key_values, track, frame_end,
                                                        system_size, token_per_frame)
                else:
                    past_key_values, kept_indices = self._timed_compress(
                        process_kv_cache,
                        past_key_values=past_key_values,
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
                if self.fake_quant is not None and kept_indices is not None:
                    self._timed_compress(self.fake_quant.apply, past_key_values, kept_indices, n_vis_before,
                                         token_per_frame)
                if track is not None and kept_indices is not None:
                    for l in track:
                        track[l] = track[l].gather(1, kept_indices[l].to(track[l].device))
                if self.kv_steps is not None and kept_indices is not None:
                    self.kv_steps.append((frame_end, system_size + n_vis_before, past_key_values.get_seq_length()))
                if keep_masks is not None and kept_indices is not None:
                    # Converted to CPU after the timings (_retained_tokens)
                    keep_masks.append(torch.stack([
                        torch.zeros(idx.shape[0], n_vis_before, dtype=torch.bool, device=idx.device).scatter_(
                            1, idx, True) for idx in kept_indices]))

            # Move to next block
            cur_frame = frame_end

        if track is not None:
            for l, pos in track.items():
                if pos.shape[1] != past_key_values.layers[l].keys.shape[2] - system_size:
                    raise RuntimeError(f"layer {l}: {pos.shape[1]} tracked positions for "
                                       f"{past_key_values.layers[l].keys.shape[2] - system_size} cached vision tokens")
            if self.dump_retained_tokens:
                self.retained_snapshot = {l: (pos, None) for l, pos in track.items()}
        self.keep_masks = keep_masks
        if replay is not None:
            self.force_stats = replay.finish(self._force_positions(past_key_values, track))

        # Return the last position for generation stage
        return past_key_values, position_ids_full

    def _dump_layers(self, num_layers):
        """Layers the retained token dump covers: every layer for dump_keep_steps / force_keep_indices_from"""
        if self.dump_keep_steps or self.force_keep_dir is not None:
            return list(range(num_layers))
        return retained_dump_layers(num_layers)

    @staticmethod
    def _force_positions(past_key_values, track):
        """Global positions [L, H, n] of the kept vision tokens of every layer (sorted per head)"""
        if track is not None:
            pos = [track[l] for l in sorted(track)]
        else:
            pos = [layer.kept_positions() for layer in past_key_values.layers]
        if len({tuple(p.shape) for p in pos}) != 1:
            raise ForceKeepMismatch(f"the layers keep different numbers of tokens: {[tuple(p.shape) for p in pos]}")
        return torch.stack(pos)

    def _force_compress(self, past_key_values, track, frame_end, system_size, token_per_frame):
        """
        A compression step of force_keep_indices_from after the block ending at frame_end: the reference's kept
        tokens (FP16: gathered like process_kv_cache; INT: QuantizedKVCache / HeadMixKVCache.compress_forced).
        Returns the per-layer [H, k] indices into the vision tokens before the step, or None if the reference did
        not compress here.
        """
        out = self.force_replay.step(frame_end, self._force_positions(past_key_values, track))
        if out is None:
            return None
        keep, idx = out
        if isinstance(past_key_values, (QuantizedKVCache, HeadMixKVCache)):
            past_key_values.compress_forced(list(keep), token_per_frame, self.recent_fp16_frames)
        else:
            apply_kept_indices(past_key_values, system_size, idx)
        return list(idx)

    def _kv_shape(self):
        """(layers, KV heads, head_dim) of the language model"""
        text_config = getattr(self.model.config, "text_config", self.model.config)
        return (len(self.model.model.language_model.layers), text_config.num_key_value_heads,
                text_config.hidden_size // text_config.num_attention_heads)

    def _new_quant_cache(self, system_size, bits=None, head_bits=None):
        """INT KV cache of the run; kv_bits mixed: with head_bits (default self.head_bits)"""
        num_layers, num_kv_heads, head_dim = self._kv_shape()
        if self.kv_bits == "mixed" and bits is None:
            return HeadMixKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                head_bits=self.head_bits if head_bits is None else head_bits,
                two_bit_quantizer=self.mixed_2bit_quantizer,
                sys_len=system_size,
                q_chunk=self.attn_q_chunk,
                k_tile=self.attn_k_tile,
                fp_elem_bytes=torch.finfo(self.model.dtype).bits // 8,
                coverage_time_bin=self.coverage_time_bin,
                coverage_space_block=self.coverage_space_block,
                oscar_rot_k=self.oscar_rot_k,
                oscar_rot_v=self.oscar_rot_v,
                oscar_clip_k=self.oscar_clip_k,
                oscar_clip_v=self.oscar_clip_v,
                oscar_center_keys=self.oscar_center_keys,
                adaptive_pooling=self.adaptive_pooling,
                kivi_residual=self.kivi_residual,
                kivi_group_size=self.kivi_group_size,
                tar=self.tar,
                van=self.van,
            )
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
            # The ablations apply to the stored cache only, not to a fake-quantization codec (bits given)
            sys_fp16_tokens=self.sys_fp16_tokens if bits is None else None,
            value_bits_per_layer=self.value_bits_per_layer if bits is None else None,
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
        recorder = None
        self.last_evict_dump = None
        if self.dump_evict:
            recorder = EvictionRecorder(len(cache.layers), cache.num_kv_heads, total_frames * T, system_size, T,
                                        (rows, cols))
            cache.set_evict_recorder(recorder)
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

        # --layer_bits_adaptive: tap the first block's queries; the bits are decided before the first compression
        tap = None
        if self.adaptive is not None:
            self.last_adaptive = decision_record(self.adaptive["method"], self.adaptive["budget_low_layers"],
                                                 len(cache.layers), total_frames=total_frames)
            tap = QueryTap(QUERY_FRAMES * T)
            tap.attach(cache)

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
                    if tap is not None:
                        cache = self._adaptive_decide(
                            cache, tap, budget_post=budget_post, token_per_frame=T, recent_frames=R,
                            method="uniform" if self.uniform_select else self.compression_method,
                            tar_share=functools.partial(tar_share_of_past, self.tar_ratio, target_frames),
                            total_frames=total_frames, cur_frame=cur_frame,
                            step=sum(e["compressed"] for e in self.last_block_log), block=len(self.last_block_log))
                        tap = None
                    compress_start = time.time()
                    recent = R
                    if self.equal_bytes:
                        # Room the final block leaves: only a compression right before it can fill (<= target)
                        recent = cache.fill_recent_frames(budget_pre - remaining * frame_bytes, T, R)
                        entry["fp16_fill_frames"] = recent - R_fp16 if recent != R else 0
                    tar_share = tar_share_of_past(self.tar_ratio, target_frames, R_fp16)
                    if isinstance(cache, HeadMixKVCache):
                        # Each head group from its own recent FP16 frames (KIVI's residual may raise them)
                        tar_share = functools.partial(tar_share_of_past, self.tar_ratio, target_frames)
                    kv_before = cache.get_seq_length()
                    entry["compressed"] = self._timed_compress(
                        cache.compress,
                        target_bytes=target,
                        token_per_frame=T,
                        recent_frames=recent,
                        method="uniform" if self.uniform_select else self.compression_method,
                        tar_share=tar_share,
                    )
                    if self.kv_steps is not None and entry["compressed"]:
                        self.kv_steps.append((cur_frame, kv_before, cache.get_seq_length()))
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

        if tap is not None:
            tap.detach(cache)  # no compression in this video: the bits were never used
        if recorder is not None:
            self.last_evict_dump = recorder.finalize(cache)
            cache.set_evict_recorder(None)
        return cache, position_ids_full

    def _adaptive_decide(self, cache, tap, budget_post, token_per_frame, recent_frames, method, tar_share,
                         total_frames, cur_frame, step, block):
        """
        --layer_bits_adaptive: score every layer of the uncompressed cache (adaptive_bits), pick the 2-bit layers
        within the budget and return a new HeadMixKVCache with those bits holding the same FP16 tokens. Records the
        decision in self.last_adaptive and prints one [adaptive-bits] line. step: compressions before this one (0);
        block: blocks prefilled before it; cur_frame: frames prefilled before it.
        """
        self._sync()
        start = time.perf_counter()
        tap.detach(cache)
        num_layers, num_kv_heads, _ = self._kv_shape()
        method_name, k = self.adaptive["method"], self.adaptive["budget_low_layers"]
        T = token_per_frame
        if method_name in PROBE_METHODS:
            trials = {}
            for b in (4, 2):
                mix = self._new_quant_cache(cache.sys_len, head_bits=torch.full((num_layers, num_kv_heads), b))
                trials[b] = mix.group_caches[(b, num_kv_heads)]
                trials[b].frame_grid = cache.frame_grid
            details = probe_scores(cache, trials, tap, per_layer_bytes=budget_post // num_layers, token_per_frame=T,
                                   recent_frames=recent_frames, total_frames=total_frames, method=method,
                                   tar_share=tar_share)
            del trials
        else:
            details = distance_scores(cache, tap, T)
        selection = select_low_layers(details["scores"], k, method_name)
        bits = torch.tensor(selection["layer_bits"], dtype=torch.int64)
        new = transplant_fp16(cache, self._new_quant_cache(cache.sys_len,
                                                           head_bits=layer_bits_to_head_bits(bits, num_kv_heads)))
        self._sync()
        self.last_adaptive = decision_record(method_name, k, num_layers, selection, details, decision_step=step,
                                             decision_block=block, decision_frame=cur_frame, total_frames=total_frames,
                                             decision_time_s=time.perf_counter() - start)
        print(f"[adaptive-bits] method={method_name} K={k} frame={cur_frame}/{total_frames} "
              f"n_2bit={selection['n_2bit_layers']} low_bit_layers={selection['low_bit_layers']} "
              f"scores={[round(x, 5) for x in details['scores']]}"
              f"{' fallback=' + selection['fallback'] if selection['fallback'] else ''}", flush=True)
        return new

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
        eos_token_id = self._eos_token_id()
        
        # Generation loop. attn_sparsity_dir: one recorded step per forward (step 0: the question tokens' forward)
        recorder = self.sparsity
        if recorder is not None:
            recorder.start()
        try:
            # min_new_tokens: the stop tokens are masked out of the argmax of the first min_new_tokens steps
            stop_ids = sorted(self.stop_token_ids()) if self.min_new_tokens else []
            for step in range(self.MAX_GEN_TOKENS):
                if recorder is not None:
                    recorder.begin_step()
                with torch.no_grad():
                    outputs = self.model(input_ids_current, past_key_values=past_key_values, position_ids=position_ids)

                past_key_values = outputs[1]
                logits = outputs[0][:, -1, :]
                if step < self.min_new_tokens:
                    logits = mask_tokens(logits, stop_ids)
                next_token = sample_next_token(logits, self.sampling, self._gen)

                input_ids_save = torch.cat([input_ids_save, next_token], dim=-1)
                input_ids_current = next_token
                position_ids = position_ids[:, :, -1:] + 1

                if next_token[0, -1] == eos_token_id:
                    break
        finally:
            if recorder is not None:
                recorder.stop()
        
        # Decode generated tokens (excluding instruction)
        output_ids = input_ids_save[:, input_len:]
        self.last_generated_ids = output_ids[0]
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
        self.retained_snapshot = None
        self.kv_steps = [] if self.dump_retained_tokens else None
        self.keep_masks = self.force_stats = None
        if self.force_keep_dir is not None:
            if self.force_ref is None:
                raise RuntimeError("force_keep_indices_from: no reference dump loaded for this question")
            num_layers, num_kv_heads, _ = self._kv_shape()
            self.force_replay = ForceKeepReplay(self.force_ref, num_layers, num_kv_heads, system_size,
                                                token_per_frame, total_frames, device=input_ids.device,
                                                name=self.force_ref_name)
            self.force_ref = None  # loaded again for every question (_load_force_ref)
        self.compress_time_s = 0.0
        self._sync()
        prefill_start = time.time()
        if self.kv_bits == 16:
            # Initialize past_key_values for caching
            past_key_values = DynamicCache()
            quantizer = None
            if self.kept_kv_bits < 16:
                quantizer = KeptKVQuantizer(len(self.model.model.language_model.layers), self.kept_kv_bits,
                                            key_channel_norm=self.key_channel_norm)
            past_key_values, position_ids_full = self._block_wise_prefill(
                inputs, input_ids, past_key_values,
                system_size, inst_size, token_per_frame, vision_length,
                total_frames, quantizer=quantizer
            )
            if quantizer is None:
                kv_stats = dynamic_cache_stats(past_key_values, system_size)
            else:
                self._timed_compress(quantizer.finalize, past_key_values, system_size)
                kv_stats = quantizer.stats(past_key_values, system_size)
            if self.fake_quant is not None:
                kv_stats.update(self.fake_quant.stats(past_key_values))
        else:
            if self.force_replay is not None:
                # The FP16 path's blocks and compression steps, with the reference's tokens stored INT
                past_key_values, position_ids_full = self._block_wise_prefill(
                    inputs, input_ids, self._new_quant_cache(system_size), system_size, inst_size, token_per_frame,
                    vision_length, total_frames
                )
            else:
                past_key_values, position_ids_full = self._block_wise_prefill_quant(
                    inputs, input_ids, system_size, token_per_frame, total_frames
                )
            kv_stats = past_key_values.stats()
            if self.dump_positions:
                self.last_positions = dict(past_key_values.positions(), total_frames=total_frames,
                                           token_per_frame=token_per_frame)
            if self.dump_retained_tokens:
                self.retained_snapshot = self.quant_retained_snapshot(
                    past_key_values, self._dump_layers(len(past_key_values.layers)))
        self.force_replay = None
        self._sync()
        decode_start = time.time()
        # Decode boundary (decode_time_s): the same prefill / decode split as prefill_time / decode_time. The window
        # opens once the block-wise video prefill and every KV compression have finished on the GPU and closes after
        # _generation_stage: every forward that emits a generated token, the first one too (that forward also runs
        # the question tokens after the video, a few dozen tokens against the compressed cache), plus detokenizing
        # the answer, so it holds gen_tokens forwards.
        decode_start_s = time.perf_counter()

        # Step 2: Generation Stage
        response = self._generation_stage(inputs, past_key_values, position_ids_full)
        self._sync()
        decode_time_s = time.perf_counter() - decode_start_s

        self.last_stats = {
            "prefill_time": decode_start - prefill_start,
            "decode_time": time.time() - decode_start,
            "total_frames": total_frames,
            "token_per_frame": token_per_frame,
            **kv_stats,
            **self._decode_stats(count_generated_tokens(self.last_generated_ids, self._eos_token_id()),
                                 decode_time_s),
        }
        if self.compress_timer:
            self.last_stats.update(
                compress_time_s=self.compress_time_s,
                compress_overhead_pct=self.compress_time_s / self.last_stats["prefill_time"] * 100,
            )
        if self.force_stats is not None:
            self.last_stats.update(self.force_stats)
        if self.sparsity is not None:
            # Inside decode_time / decode_time_s and inference_time; subtract it for latencies
            self.last_stats.update(attn_sparsity_time_s=self.sparsity.time_s,
                                   attn_sparsity_steps=self.sparsity.num_steps)
        if self.int_kv and self.force_keep_dir is None:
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
        if self.retained_snapshot is not None:
            # Converted by evaluate_dataset after inference_time: the CPU copies are not part of any timing
            self.retained_pending = (self.retained_snapshot, position_ids_full, system_size, token_per_frame,
                                     total_frames, {"kv_steps": self.kv_steps, "keep_masks": self.keep_masks})
            self.retained_snapshot = None
        if self.adaptive is not None and self.int_kv:
            # Per question: the decision of this prefill (flat copies for the summaries)
            rec = self.last_adaptive
            self.last_stats.update(adaptive_layer_bits=rec, layer_bits=rec["layer_bits"],
                                   low_bit_layers=rec["low_bit_layers"], n_2bit_layers=rec["n_2bit_layers"],
                                   adaptive_decision_time_s=rec.get("decision_time_s"))
        self._print(f"KV stats: {kv_stats}")

        return response

    @staticmethod
    def quant_retained_snapshot(cache, layers=None):
        """{layer: (FP16 positions [H, n], quantized positions [1, H, m] or None)} of a QuantizedKVCache's dumped
        layers (default retained_dump_layers). Taken before decoding: generation appends to the FP16 part
        (fp_positions would then include the question) but never replaces pos; the CPU copies wait until after
        decoding"""
        if layers is None:
            layers = retained_dump_layers(len(cache.layers))
        return {l: (cache.layers[l].fp_positions().unsqueeze(0).expand(cache.num_kv_heads, -1), cache.layers[l].pos)
                for l in layers}

    def _retained_tokens(self, snapshot, position_ids_full, system_size, token_per_frame, total_frames,
                         extra=None):
        """
        Arrays of the vision tokens kept after prefill, from snapshot {layer: (FP16 positions [H, n], quantized
        positions [1, H, m] or None)} of global token positions: per layer l and KV head h, int16
        L{l}_H{h}_{fp,quant}_{frame,row,col} from the tokens' M-RoPE position ids (vision_token_grid). System
        tokens are dropped; at the end of prefill every other cached token is a vision token.

        Also:
        - L{l}_H{h}_kv_idx int32: global positions of all kept vision tokens (FP16 and quantized), sorted: the index
          into the uncompressed prefill sequence, system tokens first (vision token v is at system_size + v).
        - system_size; with extra["kv_steps"], step_frames_seen / step_kv_tokens_before / step_kv_tokens_after
          [S] int32: frames prefilled and KV tokens per head (layer 0, system tokens included) at every compression.
        - Adaptive pooling: adaptive_pooling (as configured), pool_nd / pool_kernel per dumped layer
          (kvcache_utils.layer_pooling; -1 / 1 without it), pooled_grid_h / pooled_grid_w, and per frame
          frame_pooled / frame_pool_factor. Pooling here averages the VaN scores over the grid; it never merges
          tokens, so every kept token is one cell of the original grid: pooled_grid_* = grid_*, frame_pooled is
          all False, frame_pool_factor all 1 (coordinates need no mapping back).
        - With extra["keep_masks"] (dump_keep_steps): keep_steps, num_steps, step_keep_n and S{s}_keep, the packed
          keep mask [L, H, n] of every compression step (force_keep.py).
        """
        n_vis = total_frames * token_per_frame
        frame, row, col = vision_token_grid(position_ids_full[:, 0, system_size:system_size + n_vis].cpu(),
                                            token_per_frame)
        out = {"layers": np.array(sorted(snapshot), dtype=np.int16), "grid_h": int(row.max()) + 1,
               "grid_w": int(col.max()) + 1}
        for l, (fp, quant) in sorted(snapshot.items()):
            heads = fp.shape[0]
            parts = {"fp": fp.cpu().long(),
                     "quant": quant[0].cpu().long() if quant is not None else torch.empty(heads, 0, dtype=torch.long)}
            kept = [[] for _ in range(heads)]
            for split, pos in parts.items():
                for h in range(heads):
                    vis = pos[h][pos[h] >= system_size] - system_size
                    if vis.numel() and int(vis.max()) >= n_vis:
                        raise RuntimeError(f"layer {l} head {h}: kept position {int(vis.max()) + system_size} is "
                                           f"past the {n_vis} vision tokens")
                    for name, grid in (("frame", frame), ("row", row), ("col", col)):
                        out[f"L{l}_H{h}_{split}_{name}"] = grid[vis].numpy().astype(np.int16)
                    kept[h].append(vis + system_size)
            for h in range(heads):
                out[f"L{l}_H{h}_kv_idx"] = torch.cat(kept[h]).sort().values.numpy().astype(np.int32)

        out["system_size"] = system_size
        num_layers = self._kv_shape()[0]
        pooling = [layer_pooling(l, num_layers) if self.adaptive_pooling else (-1, 1) for l in sorted(snapshot)]
        out.update(adaptive_pooling=bool(self.adaptive_pooling),
                   pool_nd=np.array([p[0] for p in pooling], dtype=np.int16),
                   pool_kernel=np.array([p[1] for p in pooling], dtype=np.int16),
                   pooled_grid_h=out["grid_h"], pooled_grid_w=out["grid_w"],
                   frame_pooled=np.zeros(total_frames, dtype=bool),
                   frame_pool_factor=np.ones(total_frames, dtype=np.int16))
        extra = extra or {}
        steps = extra.get("kv_steps") or []
        for i, name in enumerate(("step_frames_seen", "step_kv_tokens_before", "step_kv_tokens_after")):
            out[name] = np.array([int(st[i]) for st in steps], dtype=np.int32)
        masks = extra.get("keep_masks")
        out["keep_steps"] = masks is not None
        if masks is not None:
            out["num_steps"] = len(masks)
            out["step_keep_n"] = np.array([m.shape[2] for m in masks], dtype=np.int32)
            for i, m in enumerate(masks):
                out[f"S{i}_keep"] = pack_keep_mask(m.cpu().numpy())
        return out

    @staticmethod
    def retained_path(output_path, data_item):
        """<output>/retained_tokens/<question_id>.npz; without a question_id, <video_name>_<hash of the resume key>"""
        return os.path.join(output_path, "retained_tokens", OfflineVideoEval.item_file_name(data_item) + ".npz")

    @staticmethod
    def item_file_name(data_item):
        """Per-question file name (no extension): its question_id, else <video_name>_<hash of the resume key>"""
        qid = data_item.get("question_id")
        if qid is None:
            key = hashlib.sha1(repr(item_resume_key(data_item)).encode()).hexdigest()[:16]
            name = f"{str(data_item['video_name'])[:100]}_{key}"
        else:
            name = str(qid)
        return name.replace(os.sep, "_")

    def _dump_sparsity(self, data_item, condition):
        """attn_sparsity_dir/<question_id>.npz of the last generation stage (AttnSparsityRecorder.save)"""
        gen = self.last_generated_ids
        meta = {
            "video_name": str(data_item["video_name"]), "question_id": str(data_item.get("question_id")),
            "condition": str(condition), "gen_token_ids": np.asarray(gen.cpu(), dtype=np.int32),
            "kv_bits": str(self.kv_bits), "kv_quantizer": str(self.kv_quantizer if self.int_kv else "fp16"),
            "force_keep": self.force_keep_dir is not None,
        }
        if self.sparsity.num_steps != len(gen):
            raise RuntimeError(f"attention sparsity: {self.sparsity.num_steps} steps for {len(gen)} generated tokens")
        self.sparsity.save(os.path.join(self.attn_sparsity_dir, self.item_file_name(data_item) + ".npz"), meta)

    def _load_force_ref(self, data_item, use_block_processing):
        """force_keep_indices_from: this question's reference npz into force_ref; raises if it is missing"""
        if not use_block_processing:
            raise RuntimeError(f"force_keep_indices_from: question {data_item.get('question_id')} does not go "
                               f"through block processing")
        ref_dir = reference_dir(self.force_keep_dir)
        path = os.path.join(ref_dir, os.path.basename(self.retained_path(ref_dir, data_item)))
        if not os.path.exists(path):
            raise FileNotFoundError(f"force_keep_indices_from: no reference dump {path} for question "
                                    f"{data_item.get('question_id')}")
        with np.load(path) as f:
            self.force_ref = dict(f)
        self.force_ref_name = path

    def _dump_retained(self, output_path, data_item, result):
        """retained_path() of this question's last_retained"""
        qid = data_item.get("question_id")
        path = self.retained_path(output_path, data_item)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = {
            "question_id": str(qid), "video_name": str(data_item["video_name"]),
            "duration": str(result.get("duration") or data_item.get("duration") or ""),
            "correct": bool(result["is_correct"]), "total_frames": int(result["frame_count"]),
            "token_per_frame": int(result["token_per_frame"]), "kv_bits": self.kv_bits,
            "num_kv_heads": self._kv_shape()[1], "block_size": int(result.get("block_size", -1)),
            "compress_frame_num": int(result.get("compress_frame_num", 0)),
            "force_keep": self.force_keep_dir is not None,
        }
        tmp_path = f"{path}.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp_path, **meta, **self.last_retained)
        os.replace(tmp_path, path)

    def _sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _eos_token_id(self):
        return getattr(self.processor.tokenizer, 'eos_token_id', self.DEFAULT_EOS_TOKEN_ID)

    STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")

    def stop_token_ids(self):
        """Token ids that end (or would restart) the assistant turn, masked by min_new_tokens: the tokenizer's EOS,
        the generation config's EOS / pad and STOP_TOKENS that the vocabulary has (Qwen2-VL: 151643-151645)"""
        tok = self.processor.tokenizer
        ids = set(_id_set(self._eos_token_id()))
        gen_config = getattr(getattr(self, "model", None), "generation_config", None)
        if gen_config is not None:
            ids |= _id_set(getattr(gen_config, "eos_token_id", None))
            ids |= _id_set(getattr(gen_config, "pad_token_id", None))
        convert, unk = getattr(tok, "convert_tokens_to_ids", None), getattr(tok, "unk_token_id", None)
        if convert is not None:
            for t in self.STOP_TOKENS:
                i = convert(t)
                if isinstance(i, int) and i != unk:
                    ids.add(i)
        return {i for i in ids if isinstance(i, int) and i >= 0}

    @staticmethod
    def _decode_stats(gen_tokens, decode_time_s, timed_tokens=None):
        """Per-question decode speed fields of partial.jsonl. timed_tokens (default gen_tokens): the generated tokens
        whose forwards fall inside the decode_time_s window, the numerator of decode_tok_per_s"""
        if timed_tokens is None:
            timed_tokens = gen_tokens
        return {"gen_tokens": gen_tokens, "decode_timed_tokens": timed_tokens, "decode_time_s": decode_time_s,
                "decode_tok_per_s": tokens_per_second(timed_tokens, decode_time_s)}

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
        for key in EFFICIENCY_KEYS:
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
        quantized = self.int_kv or self.kept_kv_bits < 16 or bool(self.fake_quant_bits)
        oscar = self.uses_quantizer("oscar")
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
            # Only with --do_sample, so that greedy configs stay as before
            **({"sampling": self.sampling} if self.sampling else {}),
            "fake_quant_bits": self.fake_quant_bits,
            "recent_fp16_frames": self.recent_fp16_frames if self.int_kv or self.fake_quant_bits else None,
            "low_mem_prefill": self.low_mem,
            "kv_quantizer": self.kv_quantizer if quantized else None,
            "key_channel_norm": self.key_channel_norm and self.kv_quantizer == "minmax" if quantized else None,
            "oscar_rotation_dir": self.oscar_rotation_dir if oscar else None,
            "oscar_clip_k": self.oscar_clip_k if oscar else None,
            "oscar_clip_v": self.oscar_clip_v if oscar else None,
            "oscar_center_keys": self.oscar_center_keys if oscar else None,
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
            # Only with kivi, so that the minmax / oscar configs stay as before
            **({"kivi_group_size": self.kivi_group_size, "kivi_residual": self.kivi_residual}
               if quantized and self.uses_quantizer("kivi") else {}),
            # INT KV selection ablations (docs/ablation_notes.md); kv_bits 4 / 2 only, so FP16 configs stay as before
            **({"tar": "on" if self.tar else "off", "van": "on" if self.van else "off",
                "uniform_select": self.uniform_select, "selection": self.selection_label(),
                "adaptive_pooling_effective": self.adaptive_pooling and self.van and not self.uniform_select}
               if self.int_kv else {}),
            # Only when on, so that the configs without it stay as before
            **({"equal_bytes": True} if self.equal_bytes else {}),
            # Only with --exclude_calibration_videos, so that the configs without it stay as before
            **(self.excluded or {}),
            # Head-wise mixed precision only (kv_bits mixed)
            **({"head_bits": self.head_bits.tolist(), "head_bits_path": self.head_bits_path,
                "head_bits_sha256": self.head_bits_sha256, **head_bits_summary(self.head_bits)}
               if self.kv_bits == "mixed" and self.adaptive is None else {}),
            # Adaptive layer-wise bits only: the rule (the bits of each question are in its result row)
            **({"layer_bits_adaptive": self.adaptive_config(), "mixed_2bit_quantizer": self.mixed_2bit_quantizer}
               if self.adaptive is not None else {}),
            # Layer-wise mixed precision only (layer_bits), so that the head-wise configs stay as before
            **({"mixed_2bit_quantizer": self.mixed_2bit_quantizer, "layer_bits": self.layer_bits.tolist(),
                "high_bit_layers": [i for i, b in enumerate(self.layer_bits.tolist()) if b == 4],
                "layer_bits_path": self.layer_bits_path, "layer_bits_sha256": self.layer_bits_sha256}
               if self.layer_bits is not None else {}),
            **({"mixed_2bit_quantizer": self.mixed_2bit_quantizer}
               if self.layer_bits is None and self.adaptive is None and self.mixed_2bit_quantizer != "oscar" else {}),
            # Only with --durations, so that the configs without it stay as before
            **({"durations": self.duration_filter} if self.duration_filter else {}),
            **({"dump_keep_steps": True} if self.dump_keep_steps else {}),
            # Only when not the defaults (letter, 300), so that the configs without them stay as before
            **({"answer_mode": self.answer_mode} if self.answer_mode != "letter" else {}),
            **({"max_new_tokens": self.MAX_GEN_TOKENS}
               if self.max_new_tokens_arg is not None and self.MAX_GEN_TOKENS != OfflineVideoEval.MAX_GEN_TOKENS
               else {}),
            **({"min_new_tokens": self.min_new_tokens} if self.min_new_tokens else {}),
            **({"attn_sparsity_dir": os.path.abspath(self.attn_sparsity_dir),
                "attn_sparsity_mass": self.attn_sparsity_mass} if self.attn_sparsity_dir else {}),
            **({"force_keep_indices_from": os.path.abspath(reference_dir(self.force_keep_dir))}
               if self.force_keep_dir is not None else {}),
            # Only with the quantization-only ablations, so that the configs without them stay as before
            **({"sys_fp16_tokens": self.sys_fp16_tokens} if self.sys_fp16_tokens is not None else {}),
            **({"value_4bit_layers": self.value_4bit_layers, "value_bits_per_layer": self.value_bits_per_layer,
                "value_4bit_format": "kivi", "value_kivi_group_size": self.kivi_group_size}
               if self.value_bits_per_layer is not None else {}),
            "git_commit": git_repo_state()["commit"],
            "git_dirty": git_repo_state()["dirty"],
        }

    def selection_label(self):
        """INT KV past-token selection: "tar+van" (InfiniPot-V), "tar", "van" or "uniform", "+pool" if pooled"""
        if self.uniform_select:
            return "uniform"
        label = "+".join(name for name, on in (("tar", self.tar), ("van", self.van)) if on)
        return label + "+pool" if self.adaptive_pooling and self.van else label

    def evaluate_dataset(self, dataset, dataset_name, output_dir, exp_tag, shard_tag=None, provenance=None):
        """
        Run evaluation on the loaded dataset

        Args:
            dataset: EvalDataset instance
            dataset_name: Name of the dataset
            output_dir: Directory to save results
            exp_tag: Experiment tag for output naming
            shard_tag: Results go to <exp_tag>/shards/<shard_tag> (merge with scripts/eval/merge_shards.py)
            provenance: Saved as the top-level "provenance" of results.json (main(): git commit, dirty, args)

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
        if self.dump_retained_tokens:
            # A resumed question is not rerun, so its dump must already exist
            undumped = [r.get("question_id") for r in results if r.get("block_processing") and not os.path.exists(
                self.retained_path(output_path, {"question_id": r.get("question_id"), "video_name": r["video_name"],
                                                 "video": r["video_path"], "questions": r["question"],
                                                 "choices": r.get("choices")}))]
            if undumped:
                raise SystemExit(f"--dump_retained_tokens: {len(undumped)} finished questions in {partial_path} have "
                                 f"no retained token dump (e.g. {undumped[:5]}); use a new --exp_tag")
        last_question, last_response = None, None

        print(f"Starting evaluation on {dataset_name} with {len(dataset)} samples...")

        for idx, data_item in enumerate(tqdm(dataset, desc=f"Evaluating {dataset_name}", dynamic_ncols=True)):
            if is_finished(data_item, done, legacy):
                continue
            is_first_sample = (idx == 0)
            question_text = format_question(data_item, dataset_name, self.answer_mode)
            if self.sampling:
                self._qseed = question_seed(self.sampling["seed"], f"{data_item['video']}\n{question_text}")
                self._gen = torch.Generator(device=self.model.device).manual_seed(self._qseed)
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
            if self.dump_retained_tokens and not use_block_processing:
                print(f"Note: no retained token dump for {data_item.get('question_id')} (standard generation)")
            if self.sparsity is not None and not use_block_processing:
                print(f"Note: no attention sparsity for {data_item.get('question_id')} (standard generation)")

            self.last_stats = {}
            self.last_positions = None
            self.last_retained = self.retained_pending = None
            if self.force_keep_dir is not None:
                self._load_force_ref(data_item, use_block_processing)
            response = self.block_process(inputs) if use_block_processing else self.generate(inputs)
            self._sync()
            inference_time = time.time() - start_time
            if self.retained_pending is not None:
                self.last_retained = self._retained_tokens(*self.retained_pending)
                self.retained_pending = None
            last_question, last_response = question_text, response

            # Evaluate result
            pred_answer = extract_answer(response, dataset_name, self.answer_mode)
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
            if dataset_name == "videomme":
                result["duration"] = data_item.get("duration")
            if self.last_positions is not None:
                self._dump_positions(output_path, data_item["video_name"], result)
            if self.last_retained is not None:
                self._dump_retained(output_path, data_item, result)
            if self.sparsity is not None and use_block_processing:
                self._dump_sparsity(data_item, exp_tag)
            results.append(result)
            with open(partial_path, "a") as f:
                f.write(json.dumps(result) + "\n")

            if idx % 100 == 0:
                torch.cuda.empty_cache()

        # Build final results
        experiment_config = self.experiment_config(dataset_name)
        experiment_config["weights_mem_gib"] = self.weights_mem_gib
        final_results = summarize_results(results, dataset_name, experiment_config)
        if provenance is not None:
            final_results = {"provenance": provenance, **final_results}

        # Save and print results
        save_results(final_results, dataset_name, output_path)
        self._print_summary(final_results, dataset_name, output_path, last_question, last_response)

        return final_results


def kv_bits_arg(value):
    """--kv_bits value: 16, 8, 4 or 2 (int) or the string mixed"""
    if value == "mixed":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--kv_bits must be 16, 8, 4, 2 or mixed, got {value!r}") from None


def resolve_kv_args(parser, args):
    """--kv_bits mixed needs one of --head_bits / --layer_bits / --high_bit_layers and no --kv_quantizer (fixed per
    head); --kv_quantizer defaults to minmax (kivi+oscar, or kivi-mixed with --mixed_2bit_quantizer kivi, with mixed).
    --high_bit_layers becomes args.layer_bits = {"high_bit_layers", "high_bits", "low_bits"}. parser.error on a
    contradiction"""
    sources = [name for name, value in (("--head_bits", args.head_bits), ("--layer_bits", args.layer_bits),
                                         ("--high_bit_layers", args.high_bit_layers),
                                         ("--layer_bits_adaptive", args.layer_bits_adaptive)) if value is not None]
    if (args.layer_bits_adaptive is None) != (args.adaptive_budget_low_layers is None):
        parser.error("--layer_bits_adaptive and --adaptive_budget_low_layers go together")
    if args.kv_bits == "mixed":
        if not sources:
            parser.error("--kv_bits mixed needs --head_bits, --layer_bits, --high_bit_layers or --layer_bits_adaptive")
        if len(sources) > 1:
            parser.error(f"give one of {' / '.join(sources)}")
        if args.kv_quantizer is not None:
            parser.error("--kv_bits mixed fixes the quantizer per head (4: kivi, 2: --mixed_2bit_quantizer); "
                         "do not pass --kv_quantizer")
    else:
        if sources:
            parser.error(f"{sources[0]} needs --kv_bits mixed")
        if args.mixed_2bit_quantizer != "oscar":
            parser.error("--mixed_2bit_quantizer needs --kv_bits mixed")
    if args.high_bit_layers is not None:
        try:
            layers = parse_layer_list(args.high_bit_layers)
        except ValueError as e:
            parser.error(f"--high_bit_layers: {e}")
        args.layer_bits = {"high_bit_layers": layers, "high_bits": args.high_bits, "low_bits": args.low_bits}
    if args.durations is not None:
        if args.dataset != "videomme":
            parser.error("--durations applies to --dataset videomme")
        durations = [d.strip() for d in args.durations.split(",") if d.strip()]
        bad = sorted(set(durations) - {"short", "medium", "long"})
        if bad or not durations:
            parser.error(f"--durations must list short / medium / long, got {args.durations!r}")
        args.durations = sorted(set(durations), key=["short", "medium", "long"].index)
    if args.kv_quantizer is None:
        args.kv_quantizer = mixed_quantizer_label(args.mixed_2bit_quantizer) if args.kv_bits == "mixed" else "minmax"
    if args.sys_fp16_tokens is not None or args.value_4bit_layers is not None:
        if args.kv_bits != 2 or args.kv_quantizer != "oscar" or args.force_keep_indices_from is None:
            parser.error("--sys_fp16_tokens / --value_4bit_layers need --kv_bits 2 --kv_quantizer oscar "
                         "--force_keep_indices_from")
        if args.sys_fp16_tokens is not None and args.sys_fp16_tokens < 0:
            parser.error("--sys_fp16_tokens must be >= 0")
    if args.value_4bit_layers is not None:
        try:
            args.value_4bit_layers = parse_layer_ranges(args.value_4bit_layers)
        except ValueError as e:
            parser.error(f"--value_4bit_layers: {e}")
    return args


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
    parser.add_argument("--kv_bits", type=kv_bits_arg, default=16, choices=[16, 8, 4, 2, "mixed"],
                        help="16: FP16 eviction (original). 8 / 4 / 2: store selected past tokens at that bit width and "
                             "the recent frames in FP16; block_size / compress_frame_num become FP16-equivalent "
                             "byte budgets before / after compression. mixed: INT path with a bit width per KV "
                             "head from --head_bits (4: KIVI, 2: OSCAR; docs/headmix.md)")
    parser.add_argument("--head_bits", type=str, default=None,
                        help="With --kv_bits mixed: .json ([layers][kv heads] list, or {\"head_bits\": ...}) or .npy "
                             "with 4 (KIVI, --kivi_group_size / --kivi_residual) or 2 (OSCAR, --oscar_rotation_dir) "
                             "per KV head. Do not pass --kv_quantizer with it")
    parser.add_argument("--layer_bits", type=str, default=None,
                        help="With --kv_bits mixed, instead of --head_bits: .json with one bit width (4 / 2) per "
                             "decoder layer ([layers] list, {\"layer_bits\": [...]} or {\"high_bit_layers\": "
                             "[...], \"high_bits\": 4, \"low_bits\": 2}); every KV head of a layer gets it "
                             "(docs/layermix.md, configs/layermix/)")
    parser.add_argument("--high_bit_layers", type=str, default=None,
                        help="With --kv_bits mixed: comma-separated layers at --high_bits, the rest at --low_bits "
                             "(same as a --layer_bits file with high_bit_layers)")
    parser.add_argument("--layer_bits_adaptive", type=str, default=None, choices=list(ADAPTIVE_METHODS),
                        help="With --kv_bits mixed, instead of --layer_bits: decide the 2-bit layers per video at its "
                             "first compression (docs/adaptive_layer_bits.md). probe_topk: the K layers whose trial "
                             "compression loses less attention-output accuracy at 2 than at 4 bits; probe_cap: every "
                             "such layer with a positive gain, at most K; dist_topk: the K layers with the longest "
                             "sink-removed attention distance")
    parser.add_argument("--adaptive_budget_low_layers", type=int, default=None, metavar="K",
                        help="With --layer_bits_adaptive: 2-bit layers per video (exactly K; probe_cap: at most K). "
                             "14 = mean 3.0 bits (red4_blue2 etc.), 4 = mean 3.714 bits (long4lo etc.)")
    parser.add_argument("--high_bits", type=int, default=4, choices=[4, 2], help="Bits of --high_bit_layers")
    parser.add_argument("--low_bits", type=int, default=2, choices=[4, 2], help="Bits of the other layers")
    parser.add_argument("--mixed_2bit_quantizer", type=str, default="oscar", choices=list(MIXED_2BIT_QUANTIZERS),
                        help="With --kv_bits mixed: INT format of the 2-bit heads / layers. oscar (default, "
                             "headmix; needs --oscar_rotation_dir) or kivi (all heads KIVI, --kivi_group_size)")
    parser.add_argument("--kept_kv_bits", type=int, default=16, choices=[16, 4, 2],
                        help="16: FP16 (original). 4 / 2: InfiniPot-V's FP16 eviction keeps the same tokens, but "
                             "they are stored in INT4 / INT2 (the last block too, before the question); "
                             "use with --kv_bits 16")
    parser.add_argument("--kv_quantizer", type=str, default=None, choices=list(QUANTIZERS),
                        help="INT format: minmax (default; groups of 64, key channel norm), oscar (OSCAR rotation "
                             "+ clip) or kivi (KIVI: K per channel / V per token, groups of --kivi_group_size, "
                             ">= --kivi_residual recent tokens FP16). Not with --kv_bits mixed (fixed per head)")
    parser.add_argument("--oscar_rotation_dir", type=str, default=None,
                        help=f"Directory with {OSCAR_K_ROTATION} / {OSCAR_V_ROTATION} (scripts/calibration/oscar_calibrate.py)")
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
                             "(ablation; docs/ablation_notes.md)")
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
                        help="Recent frames kept in FP16 with --kv_bits 4/2 (default: int(query_ratio * block_size))")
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
                             "<output>/positions for scripts/analysis/kv_coverage.py")
    parser.add_argument("--dump_retained_tokens", action="store_true",
                        help="Save the (frame, row, col) of the vision tokens kept after prefill, per question, for "
                             "layers 0, L//2, L-1 x every KV head (FP16 / quantized apart) to "
                             "<output>/retained_tokens/<question_id>.npz; scripts/analysis/retained_token_summary.py")
    parser.add_argument("--dump_keep_steps", action="store_true",
                        help="With --dump_retained_tokens and --kv_bits 16: dump every layer and the keep mask of every "
                             "compression step, the reference for --force_keep_indices_from")
    parser.add_argument("--force_keep_indices_from", type=str, default=None,
                        help="Directory of the retained_tokens npz (or the run directory) of a --dump_keep_steps "
                             "reference run: every compression keeps exactly its tokens per layer and head (no TaR / "
                             "VaN / pooling); with --kv_bits 4 / 2 / mixed they are stored INT (mixed: each head in "
                             "its own format). A missing question or any "
                             "difference raises. Per question force_keep_ok and counts in the results")
    parser.add_argument("--sys_fp16_tokens", type=int, default=None,
                        help="Quantization-only ablation (docs/quantonly_ab.md), with --kv_bits 2 --kv_quantizer oscar "
                             "--force_keep_indices_from: keep only the first N system tokens FP16 (1: the first "
                             "token, position 0) and store the other system tokens INT2 OSCAR from the first "
                             "compression. Default: every system token FP16 (as before)")
    parser.add_argument("--value_4bit_layers", type=str, default=None,
                        help="Quantization-only ablation (docs/quantonly_ab.md), with --kv_bits 2 --kv_quantizer oscar "
                             "--force_keep_indices_from: these layers ('14-27' or '1,3,5-7') store their values in "
                             "KIVI INT4 (groups of --kivi_group_size along head_dim); keys stay INT2 OSCAR")
    parser.add_argument("--attn_sparsity_dir", type=str, default=None,
                        help="Save the attention sparsity (1 - k / N, k: fewest keys holding --attn_sparsity_mass of "
                             "the attention) of every decoding step, layer and query head to <dir>/<question_id>.npz "
                             "(docs/quantonly.md); per question attn_sparsity_time_s. Off by default")
    parser.add_argument("--attn_sparsity_mass", type=float, default=0.95,
                        help="Attention mass of --attn_sparsity_dir")
    parser.add_argument("--answer_mode", choices=ANSWER_MODES, default="letter",
                        help="letter (default): the dataset's prompt, answer = first option letter of the response. "
                             "reason (Video-MME only): ask for the letter first, then why; answer = the first "
                             "standalone option letter (use with --min_new_tokens, else Qwen2-VL stops after the "
                             "letter)")
    parser.add_argument("--max_new_tokens", type=int, default=OfflineVideoEval.MAX_GEN_TOKENS,
                        help="Generated tokens at most (default 300; reason answers need more than the 2 tokens of "
                             "a letter answer)")
    parser.add_argument("--min_new_tokens", type=int, default=0,
                        help="Generated tokens at least (default 0: unchanged): the stop tokens (EOS, <|im_end|>, "
                             "<|endoftext|>, <|im_start|>) are masked for the first N steps. The letter is still "
                             "the first token, so the scored answer is decided before any forced token")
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

    # Sharding (one process per GPU; merge with scripts/eval/merge_shards.py)
    parser.add_argument("--video_list", type=str, default=None,
                        help="File with one video_name (Video-MME: YouTube id) per line; only those videos' samples "
                             "are evaluated (applied before sharding)")
    parser.add_argument("--exclude_calibration_videos", type=int, default=0, metavar="N",
                        help="Leave out the questions of the first N OSCAR calibration videos (oscar_calibrate.py "
                             "pick_videos over the whole dataset; MLVU 8 videos: 2,174 -> 2,156 questions), checked "
                             "against calibration.json of --oscar_rotation_dir if it has one. Applied after "
                             "sharding, so every other video stays in its shard and order. 0: off")
    parser.add_argument("--durations", type=str, default=None,
                        help="Video-MME only: comma-separated durations to keep (short, medium, long), applied "
                             "before --video_list and sharding (e.g. --durations long --num_shards 4)")
    parser.add_argument("--question_list", type=str, default=None,
                        help="File with one question_id per line; only those questions are evaluated (after "
                             "--video_list, before sharding)")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Split the dataset by video into this many shards")
    parser.add_argument("--shard_index", type=int, default=0,
                        help="Shard evaluated by this process")
    parser.add_argument("--do_sample", action="store_true",
                        help="Sample answers instead of greedy decoding (repeat runs with --gen_seed)")
    parser.add_argument("--gen_seed", type=int, default=0, help="Base sampling seed (with --do_sample)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (with --do_sample)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus top-p (with --do_sample; 1: off)")
    parser.add_argument("--top_k", type=int, default=0, help="Top-k (with --do_sample; 0: off)")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Evaluate only the first N samples, in dataset order, after --video_list and sharding "
                             "(0: all; e.g. smoke runs)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error(f"--shard_index must be in [0, {args.num_shards})")
    if args.max_samples < 0:
        parser.error("--max_samples must be >= 0")
    resolve_kv_args(parser, args)
    if args.answer_mode != "letter" and args.dataset != "videomme":
        parser.error("--answer_mode reason is implemented for --dataset videomme only")
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be >= 1")
    if not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("--min_new_tokens must be in [0, --max_new_tokens]")
    if args.exclude_calibration_videos < 0:
        parser.error("--exclude_calibration_videos must be >= 0")
    # At start: the code that runs, not the tree when results are saved
    repo = git_repo_state()
    provenance = {"git_commit": repo["commit"], "git_dirty": repo["dirty"], "args": vars(args)}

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
        head_bits=args.head_bits,
        layer_bits=args.layer_bits,
        mixed_2bit_quantizer=args.mixed_2bit_quantizer,
        dump_retained_tokens=args.dump_retained_tokens,
        dump_keep_steps=args.dump_keep_steps,
        force_keep_indices_from=args.force_keep_indices_from,
        attn_sparsity_dir=args.attn_sparsity_dir,
        attn_sparsity_mass=args.attn_sparsity_mass,
        answer_mode=args.answer_mode,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        sys_fp16_tokens=args.sys_fp16_tokens,
        value_4bit_layers=args.value_4bit_layers,
        layer_bits_adaptive=args.layer_bits_adaptive,
        adaptive_budget_low_layers=args.adaptive_budget_low_layers,
    )
    evaluator.sampling = (dict(seed=args.gen_seed, temperature=args.temperature, top_p=args.top_p,
                               top_k=args.top_k) if args.do_sample else None)

    # Load dataset
    dataset = evaluator.load_dataset(args.dataset, args.data_path)
    excluded = None
    if args.exclude_calibration_videos:
        # Picked from the whole dataset, so every shard (and --video_list) leaves out the same videos
        excluded, n_questions = calibration_exclusion(dataset.data, args.exclude_calibration_videos,
                                                      args.oscar_rotation_dir)
        evaluator.excluded = {"exclude_calibration_videos": args.exclude_calibration_videos,
                              "excluded_videos": excluded, "excluded_questions": n_questions}
        print(f"Excluding {n_questions} questions of the {len(excluded)} calibration videos: {', '.join(excluded)}")
    if args.durations:
        total = len(dataset)
        dataset.data = [item for item in dataset.data if item.get("duration") in args.durations]
        evaluator.duration_filter = list(args.durations)
        print(f"Durations {','.join(args.durations)}: {len(dataset)} of {total} samples")
        if not dataset.data:
            raise SystemExit(f"--durations {','.join(args.durations)} matches no sample of {args.dataset}")
    if args.video_list:
        total = len(dataset)
        dataset.data, missing = filter_by_video_list(dataset.data, read_video_list(args.video_list))
        print(f"Video list {args.video_list}: {len(dataset)} of {total} samples "
              f"({len({item['video_name'] for item in dataset.data})} videos; {len(missing)} listed videos not in "
              f"the dataset{': ' + ', '.join(missing[:10]) if missing else ''})")
        if not dataset.data:
            raise SystemExit(f"--video_list {args.video_list} matches no sample of {args.dataset}")
    if args.question_list:
        total = len(dataset)
        dataset.data, missing = filter_by_question_list(dataset.data, read_video_list(args.question_list))
        print(f"Question list {args.question_list}: {len(dataset)} of {total} samples ({len(missing)} listed "
              f"questions not found{': ' + ', '.join(missing[:10]) if missing else ''})")
        if not dataset.data:
            raise SystemExit(f"--question_list {args.question_list} matches no sample of {args.dataset}")
    shard_tag = None
    if args.num_shards > 1:
        total = len(dataset)
        dataset.data = shard_by_video(dataset.data, args.num_shards, args.shard_index)
        shard_tag = f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
        print(f"Shard {args.shard_index}/{args.num_shards}: {len(dataset)} of {total} samples")
    if excluded:
        total = len(dataset)
        dataset.data = exclude_videos(dataset.data, excluded)
        print(f"Calibration videos excluded: {len(dataset)} of {total} samples left")
    if args.max_samples > 0:
        total = len(dataset)
        dataset.data = dataset.data[:args.max_samples]
        print(f"Max samples {args.max_samples}: the first {len(dataset)} of {total} samples")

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
        shard_tag=shard_tag,
        provenance=provenance,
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
