"""
Per-question statistics of the vision tokens kept after prefill (qwen_inference_ovu.py --dump_retained_tokens)

    python scripts/analysis/retained_token_summary.py <run_dir> [<run_dir> ...] [--per_head]

Reads <run_dir>/retained_tokens/*.npz (and <run_dir>/shards/*/retained_tokens/*.npz) and writes
<run_dir>/retained_token_summary.csv (--per_head: retained_token_summary_per_head.csv), one row per question and
dumped layer (and KV head). FP16 and quantized kept tokens count together. Per head:
    retained_count      kept vision tokens (fp_count + quant_count)
    temporal_coverage   frames with >= 1 kept token / total_frames
    frame_kept_*        mean / std (population) / min / max / Gini of the kept count of every frame (0 for empty
                        frames)
    spatial_entropy     entropy of the (row, col) histogram of the kept tokens over all frames, divided by
                        log(grid_h * grid_w): 1 = spread evenly over the frame's positions, 0 = one position
Without --per_head every metric is the mean over the KV heads. A "frame" is a temporal grid step of the
vision encoder (2 sampled frames for Qwen2-VL).
"""

import argparse
import csv
import glob
import os

import numpy as np

METRICS = ["retained_count", "temporal_coverage", "frame_kept_mean", "frame_kept_std", "frame_kept_min",
           "frame_kept_max", "frame_kept_gini", "spatial_entropy", "fp_count", "quant_count"]


def gini(x):
    """Gini coefficient of non-negative values (0: all equal; 0 if they sum to 0)"""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * total) - (n + 1) / n)


def normalized_entropy(counts):
    """Entropy of a histogram over log(number of bins); nan for an empty histogram"""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total == 0 or len(counts) < 2:
        return float("nan") if total == 0 else 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def head_metrics(frame, row, col, fp_count, total_frames, grid_h, grid_w):
    """Metrics of one head's kept tokens (frame / row / col of all of them)"""
    per_frame = np.bincount(frame, minlength=total_frames)
    if len(per_frame) != total_frames:
        raise ValueError(f"kept frame {frame.max()} is past the {total_frames} frames")
    spatial = np.bincount(row.astype(np.int64) * grid_w + col, minlength=grid_h * grid_w)
    return {
        "retained_count": len(frame),
        "temporal_coverage": float((per_frame > 0).sum() / total_frames),
        "frame_kept_mean": float(per_frame.mean()),
        "frame_kept_std": float(per_frame.std()),
        "frame_kept_min": int(per_frame.min()),
        "frame_kept_max": int(per_frame.max()),
        "frame_kept_gini": gini(per_frame),
        "spatial_entropy": normalized_entropy(spatial),
        "fp_count": fp_count,
        "quant_count": len(frame) - fp_count,
    }


def question_rows(path, per_head):
    with np.load(path) as f:
        d = dict(f)
    total_frames, grid_h, grid_w = int(d["total_frames"]), int(d["grid_h"]), int(d["grid_w"])
    heads = int(d["num_kv_heads"])
    base = {"question_id": str(d["question_id"]), "duration": str(d["duration"]), "correct": int(bool(d["correct"]))}
    extra = {"video_name": str(d["video_name"]), "total_frames": total_frames}
    rows = []
    for layer in d["layers"].tolist():
        per = []
        for h in range(heads):
            k = f"L{layer}_H{h}"
            grid = [np.concatenate([d[f"{k}_fp_{n}"], d[f"{k}_quant_{n}"]]).astype(np.int64)
                    for n in ("frame", "row", "col")]
            per.append(head_metrics(*grid, len(d[f"{k}_fp_frame"]), total_frames, grid_h, grid_w))
        if per_head:
            rows += [{**base, "layer": layer, "head": h, **m, **extra} for h, m in enumerate(per)]
        else:
            mean = {m: float(np.mean([p[m] for p in per])) for m in METRICS}
            rows.append({**base, "layer": layer, **mean, **extra})
    return rows


def summarize_run(run_dir, per_head):
    paths = sorted(glob.glob(os.path.join(run_dir, "retained_tokens", "*.npz"))
                   + glob.glob(os.path.join(run_dir, "shards", "*", "retained_tokens", "*.npz")))
    if not paths:
        raise SystemExit(f"No retained_tokens/*.npz under {run_dir}")
    rows = [row for path in paths for row in question_rows(path, per_head)]
    rows.sort(key=lambda r: (r["question_id"], r["layer"], r.get("head", 0)))
    fields = ["question_id", "duration", "correct", "layer"] + (["head"] if per_head else []) + METRICS + \
             ["video_name", "total_frames"]
    out = os.path.join(run_dir, "retained_token_summary_per_head.csv" if per_head else "retained_token_summary.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out}: {len(paths)} questions, {len(rows)} rows")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--per_head", action="store_true", help="One row per KV head instead of the head mean")
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        summarize_run(run_dir, args.per_head)


if __name__ == "__main__":
    main()
