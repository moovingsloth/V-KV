"""
Stage 1 of head-wise mixed precision (docs/headmix.md): how much each KV head suffers from INT2

    python scripts/headmix_sensitivity.py --model_path <Qwen2-VL-7B-Instruct> --data_path <MLVU> \
        --oscar_rotation_dir <.../mlvu_v8_t4096> --shard_index 0 --num_shards 16 [--dump_evict_scores]

Settings are the 6K pooling-on InfiniPot-V baselines (block 46, compress 34, 768 frames, video_total_pixels 19267584,
video_max_pixels 0, query_ratio 0.125, tar_ratio 0.5, adaptive pooling) through the real INT path
(--kv_bits mixed): the baseline has all KV heads 4-bit KIVI (group 64); variant h has KV head h (flat index
layer * num_kv_heads + kv_head) 2-bit OSCAR and every other head 4-bit.

Videos: the 8 MLVU videos of the OSCAR calibration (calibration.json of --oscar_rotation_dir, else
oscar_calibrate.pick_videos with --num_videos 8; --video_list overrides), one question each: the first question of
the video in dataset order (what pick_videos takes). For each video: one streaming prefill per configuration, then a
single forward over the tokens after the video (<|vision_end|>, the question, the assistant prefix) against the
compressed cache; no generation. Per (video, head):
  attn_out_mse      mean squared difference of the attention module output (after o_proj, the term added to the
                    residual stream) of the head's layer, baseline vs variant, over those tokens and hidden units
  attn_out_rel      the same squared difference / the baseline's squared norm
  attn_head_mse     the same before o_proj, over the query heads of the KV head (GQA group)
  last_hidden_mse   the same for the last layer's hidden state (after the final norm)
  kl_full           KL(p_base || p_var) over the full vocabulary at the first answer position
  kl_options        the same over the option letters only (softmax of their logits)
  argmax_changed / answer_changed: the full-vocabulary argmax / the best option letter changed
  kept_tokens_head, kv_bytes ...: the variant cache (cache.stats())
The layers before the head's layer see identical caches in both runs, so attn_out_mse isolates the head's cache.

Outputs (resume-safe: finished (video, head) pairs are skipped; the baseline is recomputed per task, it is
deterministic): <out_dir>/shards/<tag>.jsonl (one row per baseline and variant) and <tag>.json (meta);
--dump_evict_scores (baseline pass only, once per video): <out_dir>/evict_dump/<video>.npz (EvictionRecorder).
Merge with scripts/headmix_aggregate.py.
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Callable, Optional

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_utils import format_question  # noqa: E402
from qwen_inference_ovu import OfflineVideoEval, git_repo_state, read_video_list  # noqa: E402

DEFAULT_OUT_DIR = "/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity"
METRICS = ("attn_out_mse", "attn_out_rel", "attn_head_mse", "last_hidden_mse", "kl_full", "kl_options",
           "argmax_changed", "answer_changed")


# ---------------------------------------------------------------------------
# Heads and videos
# ---------------------------------------------------------------------------

def head_range(num_heads: int, head_start: Optional[int] = None, head_end: Optional[int] = None,
               shard_index: Optional[int] = None, num_shards: Optional[int] = None) -> list:
    """Flat KV head indices of this task: [head_start, head_end), or contiguous shard_index of num_shards"""
    if num_shards is not None:
        if not 0 <= (shard_index or 0) < num_shards:
            raise ValueError(f"shard_index must be in [0, {num_shards})")
        per = math.ceil(num_heads / num_shards)
        return list(range(min(num_heads, shard_index * per), min(num_heads, (shard_index + 1) * per)))
    start = 0 if head_start is None else head_start
    end = num_heads if head_end is None else head_end
    if not 0 <= start < end <= num_heads:
        raise ValueError(f"head range [{start}, {end}) is not within [0, {num_heads})")
    return list(range(start, end))


def variant_bits(num_layers: int, num_kv_heads: int, flat: Optional[int]) -> torch.Tensor:
    """All heads 4-bit; KV head `flat` (layer * num_kv_heads + kv_head) 2-bit; None = the all-4 baseline"""
    bits = torch.full((num_layers, num_kv_heads), 4, dtype=torch.int64)
    if flat is not None:
        bits[flat // num_kv_heads, flat % num_kv_heads] = 2
    return bits


def first_question(dataset, video_name: str, task_type: Optional[str] = None):
    for item in dataset.data:
        if str(item["video_name"]) == video_name and (task_type is None or item["task_type"] == task_type):
            return item
    return None


def select_videos(dataset, rotation_dir: Optional[str], video_list: Optional[str], num_videos: int):
    """(items: the first question of each video, source label). --video_list > calibration.json > pick_videos"""
    if video_list:
        names = read_video_list(video_list)
        items = [first_question(dataset, name) for name in names]
        missing = [n for n, it in zip(names, items) if it is None]
        if missing:
            raise SystemExit(f"--video_list {video_list}: not in the dataset: {', '.join(missing)}")
        return items, f"video_list:{os.path.abspath(video_list)}"
    calib = os.path.join(rotation_dir, "calibration.json") if rotation_dir else None
    if calib and os.path.exists(calib):
        with open(calib) as f:
            listed = json.load(f).get("videos", [])
        if listed:
            items = [first_question(dataset, os.path.basename(v["video"]), v.get("task_type")) for v in listed]
            missing = [v["video"] for v, it in zip(listed, items) if it is None]
            if missing:
                raise SystemExit(f"{calib}: videos not in the dataset: {', '.join(missing)}")
            return items[:num_videos], f"calibration.json:{os.path.abspath(calib)}"
    from oscar_calibrate import pick_videos
    return pick_videos(dataset, num_videos), f"oscar_calibrate.pick_videos({num_videos})"


def option_letter_ids(tokenizer, n_options: int) -> list:
    """Token id of each option letter A, B, ... (single tokens in the Qwen2 tokenizer)"""
    ids = []
    for i in range(n_options):
        tok = tokenizer.encode(chr(ord("A") + i), add_special_tokens=False)
        if len(tok) != 1:
            raise ValueError(f"option letter {chr(ord('A') + i)} is not a single token: {tok}")
        ids.append(tok[0])
    return ids


# ---------------------------------------------------------------------------
# Answer-prefix forward with captures
# ---------------------------------------------------------------------------

class Capture:
    """Forward hooks: attention output (after o_proj) and o_proj input of some layers, last hidden state (after
    the final norm), during the answer-prefix forward only"""

    def __init__(self, model, layers):
        lm = model.model.language_model
        self.handles = []
        self.attn_out, self.pre_o = {}, {}
        self.last_hidden = None
        for l in sorted(set(layers)):
            attn = lm.layers[l].self_attn
            self.handles.append(attn.register_forward_hook(self._out_hook(l)))
            self.handles.append(attn.o_proj.register_forward_pre_hook(self._pre_hook(l)))
        self.handles.append(lm.norm.register_forward_hook(self._norm_hook))

    def _out_hook(self, l):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            self.attn_out[l] = out[0].float().cpu()
        return hook

    def _pre_hook(self, l):
        def hook(module, args):
            self.pre_o[l] = args[0][0].float().cpu()
        return hook

    def _norm_hook(self, module, args, output):
        self.last_hidden = output[0].float().cpu()

    def remove(self):
        for h in self.handles:
            h.remove()


def stream_dims(ev, inputs):
    """(system_size, token_per_frame, total_frames) as in OfflineVideoEval.block_process"""
    input_ids = inputs["input_ids"]
    video_token_id = ev.model.config.video_token_id
    frames = int(inputs["video_grid_thw"][0, 0].item())
    mask = (input_ids[0] == video_token_id).nonzero(as_tuple=True)[0]
    system_size = input_ids[0, :mask[0] - 1].shape[-1] + 1
    token_per_frame = int((input_ids == video_token_id).sum() // frames)
    return system_size, token_per_frame, frames


def answer_forward(ev, inputs, cache, position_ids_full, layers):
    """
    The first forward of OfflineVideoEval._generation_stage (every token after the video) against `cache`, with
    captures at `layers`. Returns (logits at the last position [vocab] fp32, Capture)
    """
    input_ids = inputs["input_ids"]
    mask = (input_ids[0] == ev.model.config.video_token_id).nonzero(as_tuple=True)[0]
    post = input_ids[:, mask[-1] + 1:]
    pos = torch.arange(post.shape[1], device=post.device) + position_ids_full[0, 0, -1] + 1
    pos = pos.view(1, 1, -1).expand(3, 1, -1)
    capture = Capture(ev.model, layers)
    try:
        with torch.inference_mode():
            logits = ev.model(post, past_key_values=cache, position_ids=pos).logits[0, -1].float().cpu()
    finally:
        capture.remove()
    return logits, capture


def compare(base: dict, var: dict, layer: int, kv_head: int, n_rep: int, letter_ids: list) -> dict:
    """Metrics of a variant vs the baseline; base / var: {"logits", "attn_out", "pre_o", "last_hidden"} (CPU fp32)"""
    a_b, a_v = base["attn_out"][layer], var["attn_out"][layer]
    out = {
        "attn_out_mse": float((a_v - a_b).pow(2).mean()),
        "attn_out_rel": float((a_v - a_b).pow(2).sum() / a_b.pow(2).sum().clamp_min(1e-30)),
        "last_hidden_mse": float((var["last_hidden"] - base["last_hidden"]).pow(2).mean()),
    }
    # o_proj input [tokens, query heads * head_dim]; query heads kv_head * n_rep .. + n_rep - 1 read this KV head
    S, D = base["pre_o"][layer].shape[0], base["head_dim"]
    heads = slice(kv_head * n_rep, (kv_head + 1) * n_rep)
    p_b = base["pre_o"][layer].view(S, -1, D)[:, heads]
    p_v = var["pre_o"][layer].view(S, -1, D)[:, heads]
    out["attn_head_mse"] = float((p_v - p_b).pow(2).mean())
    lp_b = torch.log_softmax(base["logits"].double(), -1)
    lp_v = torch.log_softmax(var["logits"].double(), -1)
    out["kl_full"] = float((lp_b.exp() * (lp_b - lp_v)).sum())
    ids = torch.tensor(letter_ids)
    lo_b = torch.log_softmax(base["logits"][ids].double(), -1)
    lo_v = torch.log_softmax(var["logits"][ids].double(), -1)
    out["kl_options"] = float((lo_b.exp() * (lo_b - lo_v)).sum())
    out["argmax_base"], out["argmax_var"] = int(base["logits"].argmax()), int(var["logits"].argmax())
    out["argmax_changed"] = out["argmax_base"] != out["argmax_var"]
    out["answer_base"] = chr(ord("A") + int(lo_b.argmax()))
    out["answer_var"] = chr(ord("A") + int(lo_v.argmax()))
    out["answer_changed"] = out["answer_base"] != out["answer_var"]
    return out


# ---------------------------------------------------------------------------
# One video
# ---------------------------------------------------------------------------

def _run_config(ev, inputs, head_bits, layers, dump: bool = False):
    """Prefill with head_bits and the answer-prefix forward -> (captures dict, cache stats, prefill seconds, dump)"""
    system_size, T, frames = stream_dims(ev, inputs)
    ev.set_head_bits(head_bits)
    ev.dump_evict = dump
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    try:
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], system_size, T, frames)
    finally:
        ev.dump_evict = False
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_s = time.time() - start
    logits, cap = answer_forward(ev, inputs, cache, pos_full, layers)
    stats = cache.stats()
    stats.update(num_compressions=sum(e["compressed"] for e in ev.last_block_log),
                 max_kv_bytes_before_compress=max(e["bytes_after_insert"] for e in ev.last_block_log))
    text_config = getattr(ev.model.config, "text_config", ev.model.config)
    head_dim = text_config.hidden_size // text_config.num_attention_heads
    out = {"logits": logits, "attn_out": cap.attn_out, "pre_o": cap.pre_o, "last_hidden": cap.last_hidden,
           "head_dim": head_dim}
    evict = ev.last_evict_dump if dump else None
    ev.last_evict_dump = None
    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, stats, prefill_s, evict


def save_evict_dump(path: str, dump: dict, meta: dict) -> dict:
    """np.savez_compressed via a temporary file; returns raw and file sizes"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = dict(dump)
    arrays["meta"] = np.array(json.dumps({**json.loads(str(dump["meta"])), **meta}))
    raw = sum(a.nbytes for a in arrays.values())
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return {"evict_dump_raw_bytes": int(raw), "evict_dump_file_bytes": os.path.getsize(path)}


def run_video(ev, item: dict, inputs, heads: list, letter_ids: list, done: set, emit: Callable[[dict], None],
              dump_path: Optional[str] = None) -> int:
    """Baseline + one variant per unfinished head of `heads`; emit(row) per configuration. Returns variants run"""
    num_layers, num_kv_heads, _ = ev._kv_shape()
    text_config = getattr(ev.model.config, "text_config", ev.model.config)
    n_rep = text_config.num_attention_heads // num_kv_heads
    todo = [h for h in heads if (str(item["video_name"]), h) not in done]
    dump = dump_path is not None and not os.path.exists(dump_path)
    if not todo and not dump:
        return 0
    key = {"video": str(item["video_name"]), "task_type": item.get("task_type"), "question_id": item.get("question_id"),
           "ground_truth": item.get("answer")}
    layers = [h // num_kv_heads for h in todo]
    base, stats, prefill_s, evict = _run_config(ev, inputs, variant_bits(num_layers, num_kv_heads, None), layers,
                                                dump)
    system_size, T, frames = stream_dims(ev, inputs)
    lo = torch.log_softmax(base["logits"][torch.tensor(letter_ids)].double(), -1)
    row = {"kind": "baseline", **key, "answer": chr(ord("A") + int(lo.argmax())), "argmax": int(base["logits"].argmax()),
           "option_logprobs": [round(float(x), 6) for x in lo], "frames": frames, "token_per_frame": T,
           "system_tokens": system_size, "n_vision_tokens": frames * T, "prefill_s": prefill_s,
           "kv_bytes": stats["kv_bytes"], "retained_vision_tokens_per_head": stats["retained_vision_tokens_per_head"],
           "num_compressions": stats["num_compressions"]}
    row["correct"] = row["answer"] == item.get("answer")
    if evict is not None:
        row.update(save_evict_dump(dump_path, evict, {**key, "head_bits": "all 4-bit KIVI (baseline)",
                                                      "frames": frames}))
        print(f"  eviction dump {dump_path}: {row['evict_dump_raw_bytes'] / 2**20:.1f} MiB raw, "
              f"{row['evict_dump_file_bytes'] / 2**20:.1f} MiB compressed", flush=True)
    emit(row)
    for flat in todo:
        layer, kv_head = divmod(flat, num_kv_heads)
        var, vstats, vprefill, _ = _run_config(ev, inputs, variant_bits(num_layers, num_kv_heads, flat), [layer])
        kept = vstats["retained_vision_tokens_per_kv_head"]
        others = [kept[layer][h] for h in range(num_kv_heads) if h != kv_head]
        metrics = compare(base, var, layer, kv_head, n_rep, letter_ids)
        emit({"kind": "variant", **key, "flat_head": flat, "layer": layer, "kv_head": kv_head, **metrics,
              "kept_tokens_head": kept[layer][kv_head],
              "kept_tokens_layer_others_mean": sum(others) / len(others) if others else None,
              "kept_tokens_base": stats["retained_vision_tokens_per_kv_head"][layer][kv_head],
              "kv_bytes": vstats["kv_bytes"], "kv_bytes_2bit": vstats["kv_bytes_2bit"],
              "kv_bytes_base": stats["kv_bytes"], "prefill_s": vprefill})
        print(f"  head {flat} (layer {layer}, kv {kv_head}): KL {metrics['kl_full']:.3e}, attn MSE "
              f"{metrics['attn_out_mse']:.3e}, kept {kept[layer][kv_head]} vs "
              f"{stats['retained_vision_tokens_per_kv_head'][layer][kv_head]} at 4-bit", flush=True)
    return len(todo)


class JsonlWriter:
    """emit(row): append one JSON line and flush it to disk (resume-safe)"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, row: dict):
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def finished_pairs(path: str) -> set:
    """(video, flat_head) of the variant rows already in a shard's jsonl"""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get("kind") == "variant":
                        done.add((row["video"], row["flat_head"]))
    return done


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset", default="mlvu")
    p.add_argument("--data_path", default=None)
    p.add_argument("--oscar_rotation_dir", required=True, help="OSCAR rotations of the 2-bit heads (mlvu_v8_t4096)")
    p.add_argument("--out_dir", default=None, help=f"default: $OUT_DIR or {DEFAULT_OUT_DIR}")
    p.add_argument("--video_list", default=None, help="video_name per line (overrides calibration.json)")
    p.add_argument("--num_videos", type=int, default=8)
    p.add_argument("--head_start", type=int, default=None)
    p.add_argument("--head_end", type=int, default=None)
    p.add_argument("--shard_index", type=int, default=None)
    p.add_argument("--num_shards", type=int, default=None)
    p.add_argument("--dump_evict_scores", action="store_true",
                   help="Baseline pass only: save every vision token's eviction score per layer / KV head "
                        "(<out_dir>/evict_dump/<video>.npz, ~tens of MB per video)")
    p.add_argument("--kivi_group_size", type=int, default=64)
    p.add_argument("--max_frames_num", type=int, default=768)
    p.add_argument("--block_size", type=int, default=46)
    p.add_argument("--compress_frame_num", type=int, default=34)
    p.add_argument("--query_ratio", type=float, default=0.125)
    p.add_argument("--tar_ratio", type=float, default=0.5)
    p.add_argument("--video_max_pixels", type=int, default=0)
    p.add_argument("--video_total_pixels", type=int, default=19267584)
    p.add_argument("--no_load_dumped", action="store_true", help="Do not use the preprocessed video dumps")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if (args.num_shards is None) != (args.shard_index is None):
        parser.error("--shard_index and --num_shards go together")
    if args.num_shards is not None and (args.head_start is not None or args.head_end is not None):
        parser.error("use either --shard_index / --num_shards or --head_start / --head_end")
    out_dir = args.out_dir or os.environ.get("OUT_DIR") or DEFAULT_OUT_DIR

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model_path)
    text_config = getattr(config, "text_config", config)
    num_layers, num_kv_heads = text_config.num_hidden_layers, text_config.num_key_value_heads
    heads = head_range(num_layers * num_kv_heads, args.head_start, args.head_end, args.shard_index, args.num_shards)
    if args.num_shards is not None:
        tag = f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
    else:
        tag = f"heads_{heads[0]:03d}_{heads[-1] + 1:03d}"
    jsonl = os.path.join(out_dir, "shards", f"{tag}.jsonl")
    meta_path = os.path.join(out_dir, "shards", f"{tag}.json")

    ev = OfflineVideoEval(
        model_path=args.model_path, max_frames_num=args.max_frames_num, block_size=args.block_size,
        compress_frame_num=args.compress_frame_num, compression_method="infinipot-v", tar_ratio=args.tar_ratio,
        query_ratio=args.query_ratio, adaptive_pooling=True, load_dumped=not args.no_load_dumped,
        video_max_pixels=args.video_max_pixels, video_total_pixels=args.video_total_pixels, kv_bits="mixed",
        head_bits=variant_bits(num_layers, num_kv_heads, None), kivi_group_size=args.kivi_group_size,
        oscar_rotation_dir=args.oscar_rotation_dir,
    )
    ev._load_oscar_rotations()  # fail before the first video if the rotations are unusable
    dataset = ev.load_dataset(args.dataset, args.data_path)
    videos, source = select_videos(dataset, args.oscar_rotation_dir, args.video_list, args.num_videos)
    done = finished_pairs(jsonl)
    emit = JsonlWriter(jsonl)
    meta = {"tag": tag, "heads": heads, "videos": [str(v["video_name"]) for v in videos],
            "video_tasks": [v["task_type"] for v in videos], "video_source": source, "args": vars(args),
            "out_dir": out_dir, "num_layers": num_layers, "num_kv_heads": num_kv_heads, "metrics": list(METRICS),
            "git": git_repo_state(), "settings": ev.experiment_config(args.dataset), "started": time.time()}
    print(f"{tag}: heads {heads[0]}..{heads[-1]}, {len(videos)} videos ({source}), {len(done)} pairs done, "
          f"out {out_dir}", flush=True)
    t0 = time.time()
    for i, item in enumerate(videos):
        dump_path = (os.path.join(out_dir, "evict_dump", f"{str(item['video_name']).replace(os.sep, '_')}.npz")
                     if args.dump_evict_scores else None)
        pending = [h for h in heads if (str(item["video_name"]), h) not in done]
        if not pending and (dump_path is None or os.path.exists(dump_path)):
            print(f"[{i + 1}/{len(videos)}] {item['video_name']}: done", flush=True)
            continue
        start = time.time()
        inputs = ev.prepare_video_input(item["video"], format_question(item, args.dataset), i == 0)
        letters = option_letter_ids(ev.processor.tokenizer, len(item["choices"]))
        n = run_video(ev, item, inputs, heads, letters, done, emit, dump_path)
        print(f"[{i + 1}/{len(videos)}] {item['task_type']} {item['video_name']}: {n} variants in "
              f"{time.time() - start:.0f}s", flush=True)
        del inputs
        meta.update(finished_pairs=len(finished_pairs(jsonl)), elapsed_s=time.time() - t0)
        with open(meta_path + ".tmp", "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_path + ".tmp", meta_path)
    meta.update(finished_pairs=len(finished_pairs(jsonl)), elapsed_s=time.time() - t0, finished=time.time())
    with open(meta_path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    expected = len(heads) * len(videos)
    print(f"{tag}: {meta['finished_pairs']}/{expected} (video, head) pairs in {jsonl}", flush=True)
    if meta["finished_pairs"] < expected:
        sys.exit(1)


if __name__ == "__main__":
    main()
