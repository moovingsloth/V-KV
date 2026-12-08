"""
Per-query-head average attention distance table for the "longdist" head-wise mixed-precision rule

    python scripts/calibration/headmix_dist_table.py --npy <dir>/avg_attn_dist_heads_slot00_mlvu.npy ... \
        --out data/headmix/avg_attn_dist_qheads_20261117.csv

Input: avg_attn_dist_heads_<video>.npy of the 2026-11-17 attention-position figures (one per video), float32 of shape
(layers, query heads, position bins) = (28, 28, 256) for Qwen2-VL-7B: element [l, h, i] is the average attention
distance (in tokens, sum over keys of p(key) * max(query - key, 0)) of query head h of layer l for the queries in
position bin i (256 equal bins of the full-KV sequence, attention probabilities of map2d of attn_kv_1116/<video>/fullkv).
Each video's value of a head is the mean over the position bins (as in the 11/17 layer x head grid figure); the
table's dist_mean is the plain mean over the videos (in tokens, not normalised by the sequence length).

Writes <out> (one row per layer x query head: layer, q_head, kv_head, dist_<video> ..., dist_mean; kv_head =
q_head // (query heads / --num_kv_heads), the GQA grouping of repeat_kv) and <out>.meta.json (input files, their
sha256, shapes, axis order).
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def video_label(path: str) -> str:
    m = re.match(r"avg_attn_dist_heads_(.+)\.npy$", os.path.basename(path))
    if not m:
        sys.exit(f"{path}: expected a file named avg_attn_dist_heads_<video>.npy")
    return m.group(1)


def build_table(arrays: dict, num_kv_heads: int) -> list:
    """arrays: video label -> (layers, query heads, bins) array. Rows sorted by (layer, q_head)"""
    shapes = {a.shape for a in arrays.values()}
    if len(shapes) != 1:
        sys.exit(f"the arrays have different shapes: {sorted(shapes)}")
    shape = shapes.pop()
    if len(shape) != 3:
        sys.exit(f"expected (layers, query heads, position bins), got shape {shape}")
    num_layers, num_q_heads, _ = shape
    if num_q_heads % num_kv_heads:
        sys.exit(f"{num_q_heads} query heads are not a multiple of {num_kv_heads} KV heads")
    group = num_q_heads // num_kv_heads
    per_video = {}
    for label, a in arrays.items():
        a = np.asarray(a, dtype=np.float64)
        if not np.isfinite(a).all():
            sys.exit(f"{label}: non-finite values")
        per_video[label] = a.mean(-1)
    mean = np.mean(np.stack(list(per_video.values())), axis=0)
    rows = []
    for layer in range(num_layers):
        for q in range(num_q_heads):
            row = {"layer": layer, "q_head": q, "kv_head": q // group}
            row.update({f"dist_{label}": float(v[layer, q]) for label, v in per_video.items()})
            row["dist_mean"] = float(mean[layer, q])
            rows.append(row)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npy", nargs="+", required=True, help="avg_attn_dist_heads_<video>.npy files (one per video)")
    p.add_argument("--out", required=True, help="output CSV")
    p.add_argument("--num_kv_heads", type=int, default=4, help="KV heads per layer (Qwen2-VL-7B: 4)")
    args = p.parse_args(argv)
    labels = [video_label(f) for f in args.npy]
    if len(set(labels)) != len(labels):
        sys.exit(f"duplicate videos: {labels}")
    arrays = {label: np.load(f, allow_pickle=False) for label, f in zip(labels, args.npy)}
    rows = build_table(arrays, args.num_kv_heads)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    meta = {"axes": ["layer", "query_head", "position_bin"], "value": "average attention distance in tokens",
            "per_video_reduction": "mean over position bins", "dist_mean": "mean over the videos (unnormalised)",
            "num_kv_heads": args.num_kv_heads,
            "inputs": [{"video": label, "file": os.path.basename(f), "sha256": sha256(f),
                        "shape": list(arrays[label].shape), "dtype": str(arrays[label].dtype)}
                       for label, f in zip(labels, args.npy)]}
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    print(f"{len(rows)} rows ({len(labels)} videos) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
