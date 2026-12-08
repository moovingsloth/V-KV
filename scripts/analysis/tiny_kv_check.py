"""
Tiny 1-GPU checks of the INT KV path on a few Video-MME dev questions, one model load (scripts/analysis/tiny_kv_check.sbatch).
Settings of the dev queue (scripts/eval/submit_dev_queue.sh: paper sampling, query_ratio 0.125, infinipot-v) at
--block_size / --compress_frame_num (3k = 23 / 17).

  tar: INT4 KIVI g64 at each --tar_ratios value. Per question: retained tokens, kv_bytes, the TaR share and target of
       every compression, answer; the Jaccard overlap of the kept (layer, head, position) sets between the first two
       ratios (all kept tokens, and the tokens older than the last FP16 frames)
  eqb: INT4 KIVI g64 and INT2 OSCAR without / with --equal_bytes. Per question kv_bytes vs the FP16 run's
       (--fp16_results results.json of the same budget), retained tokens, fp16_fill_frames, answer

    python scripts/analysis/tiny_kv_check.py tar --model_path M --first_videos 2 --out results/tiny_checks/tar.json
    python scripts/analysis/tiny_kv_check.py eqb --model_path M --question_ids 138-1,562-1 --oscar_rotation_dir R \
        --fp16_results results/ovu/Qwen2-VL-7B-Instruct/dev_fp16_3k_c9c7/results.json --out results/tiny_checks/eqb.json
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)

import vkv.quant_kv as quant_kv  # noqa: E402
from vkv.dataset_utils import extract_answer, format_question  # noqa: E402
from vkv.qwen_inference_ovu import OfflineVideoEval, filter_by_video_list, git_repo_state, read_video_list  # noqa: E402

DEV_LIST = "/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt"
PAPER = dict(video_max_pixels=0, video_total_pixels=19267584, query_ratio=0.125)
KIVI_G64 = dict(kv_bits=4, kv_quantizer="kivi", kivi_group_size=64)


def kept_mask(positions):
    """Bool [L, H, seen] of the vision positions each layer / head keeps, and [L, H, seen] of the stored (INT) ones"""
    sys_len, seen, fp_len = positions["sys_len"], positions["seen"], positions["fp_len"]
    L = len(positions["pos"])
    H = next(p.shape[0] for p in positions["pos"] if p is not None)
    stored = torch.zeros(L, H, seen, dtype=torch.bool)
    for l, pos in enumerate(positions["pos"]):
        if pos is not None:
            stored[l].scatter_(1, pos.long(), True)
    kept = stored.clone()
    kept[:, :, seen - (fp_len - sys_len):] = True  # FP16 part after the system tokens: the most recent tokens
    # fp_len may differ per layer with KIVI's carry; positions() reports layer 0's, the recent frames are shared
    return kept, stored


def jaccard(a, b):
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 1.0


class Recorder:
    """Records (target_bytes, recent_frames, tar_share, compressed) of every QuantizedKVCache.compress call"""

    def __init__(self):
        self.calls = []
        self._orig = quant_kv.QuantizedKVCache.compress

    def __enter__(self):
        orig, calls = self._orig, self.calls

        def compress(cache, target_bytes, token_per_frame, recent_frames, method="infinipot-v", tar_share=0.25):
            done = orig(cache, target_bytes, token_per_frame, recent_frames, method, tar_share)
            calls.append(dict(target_bytes=int(target_bytes), recent_frames=int(recent_frames),
                              tar_share=float(tar_share), compressed=bool(done), bytes_after=int(cache.nbytes())))
            return done

        quant_kv.QuantizedKVCache.compress = compress
        return self

    def __exit__(self, *exc):
        quant_kv.QuantizedKVCache.compress = self._orig


def pick_questions(dataset, args):
    data = dataset.data
    if args.question_ids:
        wanted = args.question_ids.split(",")
        by_id = {str(item.get("question_id")): item for item in data}
        missing = [q for q in wanted if q not in by_id]
        if missing:
            raise SystemExit(f"question ids not in the video list: {missing}")
        return [by_id[q] for q in wanted]
    picked, videos = [], set()
    for item in data:  # first question of each of the first N videos, dataset order
        if item["video_name"] not in videos:
            videos.add(item["video_name"])
            picked.append(item)
        if len(picked) == args.first_videos:
            break
    return picked


def run_question(ev, item, positions=False):
    torch.cuda.reset_peak_memory_stats()
    inputs = ev.prepare_video_input(item["video"], format_question(item, "videomme"))
    ev.last_stats, ev.last_positions = {}, None
    start = time.time()
    with Recorder() as rec:
        response = ev.block_process(inputs)
    stats = ev.last_stats
    out = {
        "question_id": item.get("question_id"), "video_name": item["video_name"], "duration": item.get("duration"),
        "total_frames": stats["total_frames"], "token_per_frame": stats["token_per_frame"],
        "retained_vision_tokens_per_head": stats["retained_vision_tokens_per_head"],
        "quant_tokens_per_head": stats.get("quant_tokens_per_head"), "fp16_tokens": stats.get("fp16_tokens"),
        "kv_bytes": stats["kv_bytes"], "kv_budget_before_compress": stats.get("kv_budget_before_compress"),
        "num_compressions": stats.get("num_compressions"), "fp16_fill_frames": stats.get("fp16_fill_frames"),
        "predicted_answer": extract_answer(response, "videomme"), "ground_truth": item["answer"],
        "seconds": time.time() - start, "peak_mem_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "compress_calls": rec.calls,
    }
    shares = sorted({round(c["tar_share"], 6) for c in rec.calls})
    out["tar_shares"] = shares
    return out, (ev.last_positions if positions else None)


def make_eval(base, **kw):
    """An evaluator over base's model (no reload)"""
    cfg = dict(max_frames_num=768, block_size=base.block_size, compress_frame_num=base.compress_frame_num,
               compression_method="infinipot-v", load_dumped=True, model=base.model, processor=base.processor,
               **PAPER)
    cfg.update(kw)
    return OfflineVideoEval(base.model_path, **cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["tar", "eqb"])
    p.add_argument("--model_path", required=True)
    p.add_argument("--video_list", default=DEV_LIST)
    p.add_argument("--first_videos", type=int, default=2)
    p.add_argument("--question_ids", default=None, help="Comma-separated question ids (instead of --first_videos)")
    p.add_argument("--block_size", type=int, default=23)
    p.add_argument("--compress_frame_num", type=int, default=17)
    p.add_argument("--tar_ratios", type=float, nargs="+", default=[0.25, 0.75])
    p.add_argument("--oscar_rotation_dir", default=None)
    p.add_argument("--fp16_results", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    base = OfflineVideoEval(args.model_path, max_frames_num=768, block_size=args.block_size,
                            compress_frame_num=args.compress_frame_num, compression_method="infinipot-v",
                            load_dumped=True, kv_bits=16, **PAPER)
    dataset = base.load_dataset("videomme", None)
    dataset.data, _ = filter_by_video_list(dataset.data, read_video_list(args.video_list))
    items = pick_questions(dataset, args)
    print("questions:", [(i.get("question_id"), i["video_name"]) for i in items], flush=True)
    report = {"mode": args.mode, "git": git_repo_state(), "block_size": args.block_size,
              "compress_frame_num": args.compress_frame_num, "runs": {}}

    if args.mode == "tar":
        masks = {}
        for ratio in args.tar_ratios:
            ev = make_eval(base, tar_ratio=ratio, dump_positions=1, **KIVI_G64)
            rows = []
            for item in items:
                row, pos = run_question(ev, item, positions=True)
                masks[(ratio, row["question_id"])] = kept_mask(pos)
                rows.append(row)
                print(f"tar {ratio} {row['question_id']}: frames {row['total_frames']} x {row['token_per_frame']}, "
                      f"retained {row['retained_vision_tokens_per_head']}, kv_bytes {row['kv_bytes']}, "
                      f"tar_shares {row['tar_shares']}, compressions {row['num_compressions']}, "
                      f"pred {row['predicted_answer']} (gt {row['ground_truth']})", flush=True)
            report["runs"][f"tar{ratio}"] = rows
        a, b = args.tar_ratios[:2]
        report["jaccard"] = {}
        for item in items:
            q = str(item.get("question_id"))
            (ka, sa), (kb, sb) = masks[(a, item.get("question_id"))], masks[(b, item.get("question_id"))]
            j = {"kept": jaccard(ka, kb), "stored": jaccard(sa, sb),
                 "kept_per_layer_mean": sum(jaccard(ka[l], kb[l]) for l in range(ka.shape[0])) / ka.shape[0],
                 "kept_tokens_a": int(ka.sum()), "kept_tokens_b": int(kb.sum())}
            report["jaccard"][q] = j
            print(f"Jaccard tar {a} vs {b} {q}: kept {j['kept']:.4f} (per-layer mean {j['kept_per_layer_mean']:.4f}), "
                  f"stored (INT) only {j['stored']:.4f}; kept (layer, head, pos) {j['kept_tokens_a']} vs "
                  f"{j['kept_tokens_b']}", flush=True)
    else:
        fp16 = {}
        if args.fp16_results:
            with open(args.fp16_results) as f:
                fp16 = {str(r["question_id"]): r["kv_bytes"] for r in json.load(f)["results"]}
        modes = {"int4_kivi_g64": KIVI_G64,
                 "int2_oscar": dict(kv_bits=2, kv_quantizer="oscar", oscar_rotation_dir=args.oscar_rotation_dir)}
        for name, kw in modes.items():
            for equal in (False, True):
                ev = make_eval(base, tar_ratio=0.5, equal_bytes=equal, **kw)
                rows = []
                for item in items:
                    row, _ = run_question(ev, item)
                    row["fp16_kv_bytes"] = fp16.get(str(row["question_id"]))
                    rows.append(row)
                    ratio = row["kv_bytes"] / row["fp16_kv_bytes"] if row["fp16_kv_bytes"] else float("nan")
                    print(f"{name} equal_bytes={equal} {row['question_id']}: frames {row['total_frames']} x "
                          f"{row['token_per_frame']}, kv_bytes {row['kv_bytes']} vs FP16 {row['fp16_kv_bytes']} "
                          f"({ratio:.4f}), retained {row['retained_vision_tokens_per_head']}, fill frames "
                          f"{row['fp16_fill_frames']}, pred {row['predicted_answer']} (gt {row['ground_truth']})",
                          flush=True)
                mean = sum(r["kv_bytes"] for r in rows) / len(rows)
                target = (sum(r["fp16_kv_bytes"] for r in rows) / len(rows)
                          if all(r["fp16_kv_bytes"] for r in rows) else None)
                report["runs"][f"{name}{'_eqb' if equal else ''}"] = {"rows": rows, "mean_kv_bytes": mean,
                                                                      "mean_fp16_kv_bytes": target}
                print(f"MEAN {name} equal_bytes={equal}: kv_bytes {mean:.1f} vs FP16 {target} "
                      f"({mean / target:.4f})" if target else f"MEAN {name}: {mean:.1f}", flush=True)
            del ev
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
