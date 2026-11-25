"""
KVTuner layer-wise KV precision search (arXiv 2502.04420, official code cmd2001/KVTuner@96dd05e) rerun on Qwen2-VL-7B
with our two quantizers (KV4 = KIVI g64, KV2 = OSCAR), see PLAN.md. CPU only (csv + numpy), deterministic.

1. Layer sensitivity s_l = sum over the 4 KV heads of attn_out_rel_mean (KV2-vs-KV4 relative attention-output error)
   from the headmix sensitivity table (28 layers x 4 KV heads, one KV head at 2-bit OSCAR per row).
2. Intra-layer Pareto pruning over {KV4, KV2}: KV4 (error 0) and KV2 (error s_l > 0) are both on the frontier.
3. Inter-layer clustering: DBSCAN (eps 0.05, min_samples 2, App. D.1.2) on min-max normalized s_l; each noise point is
   its own group.
4. Deviation from App. D.3 (optuna MOEA/D, 200 trials on calibration accuracy; not feasible by the deadline): the exact
   minimum of summed s_l over cluster-respecting assignments with exactly n_low KV2 layers (whole groups, at most one
   group split, taking its least-sensitive members; ties -> lexicographically smallest layer list).

Writes a configs/layermix-format json (--layer_bits of qwen_inference_ovu.py) and prints a markdown table.

    python scripts/kvtuner_search.py --csv <sensitivity_table.csv> --out configs/kvtuner/kvtuner_3p71.json
"""

import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import os
import sys

import numpy as np

log = logging.getLogger("kvtuner_search")
NUM_LAYERS = 28
NUM_KV_HEADS = 4
HIGH_BITS, LOW_BITS = 4, 2
METRIC = "attn_out_rel_mean"


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def layer_sensitivity(path, num_layers=NUM_LAYERS, num_kv_heads=NUM_KV_HEADS):
    """s_l = sum over KV heads of attn_out_rel_mean; fails unless exactly num_layers x num_kv_heads finite rows"""
    vals = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["layer"]), int(row["kv_head"]))
            if key in vals:
                raise ValueError(f"{path}: duplicate row layer={key[0]} kv_head={key[1]}")
            v = float(row[METRIC])
            if not math.isfinite(v):
                raise ValueError(f"{path}: non-finite {METRIC} at layer={key[0]} kv_head={key[1]}")
            vals[key] = v
    expected = {(ly, h) for ly in range(num_layers) for h in range(num_kv_heads)}
    if set(vals) != expected:
        raise ValueError(f"{path}: need {num_layers} x {num_kv_heads} (layer, kv_head) rows, got {len(vals)} "
                         f"(missing {sorted(expected - set(vals))[:5]}, extra {sorted(set(vals) - expected)[:5]})")
    return [math.fsum(vals[(ly, h)] for h in range(num_kv_heads)) for ly in range(num_layers)]


def pareto_check(sens):
    """KV4 = (4 bits, error 0), KV2 = (2 bits, error s_l): both non-dominated iff s_l > 0 for every layer"""
    bad = [ly for ly, s in enumerate(sens) if not s > 0]
    if bad:
        raise ValueError(f"KV2 error is not > 0 at layers {bad}: KV4 would be dominated, frontier check fails")
    log.info("intra-layer Pareto frontier: {KV4, KV2} both kept for all %d layers", len(sens))


def dbscan_1d(x, eps, min_samples):
    """sklearn DBSCAN semantics on 1-D points (Euclidean, neighbor iff |x_i - x_j| <= eps incl. itself, core iff
    >= min_samples neighbors, noise = -1), clusters numbered in order of their first core point by index"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    neigh = [np.flatnonzero(np.abs(x - x[i]) <= eps).tolist() for i in range(n)]
    core = [len(nb) >= min_samples for nb in neigh]
    labels = [-1] * n
    label = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = label
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for k in neigh[j]:
                if labels[k] == -1:
                    labels[k] = label
                    stack.append(k)
        label += 1
    return labels


def groups_of(labels):
    """clusters (label order) then each noise point as its own group; each group a sorted layer list"""
    clusters = sorted({lab for lab in labels if lab >= 0})
    groups = [[i for i, lab in enumerate(labels) if lab == c] for c in clusters]
    return groups + [[i] for i, lab in enumerate(labels) if lab < 0]


def select_low_layers(sens, labels, n_low):
    """
    Minimal summed s_l with exactly n_low layers: a set of whole groups plus at most one group that does not fit
    whole, from which the least-sensitive members (ties by layer index) fill the rest. Ties in cost -> the
    lexicographically smallest sorted layer list. Returns (layers, split group index into groups_of or None)
    """
    groups = groups_of(labels)
    if not 0 < n_low <= len(sens):
        raise ValueError(f"n_low must be in 1..{len(sens)}, got {n_low}")
    best = None
    for r in range(len(groups) + 1):
        for combo in itertools.combinations(range(len(groups)), r):
            size = sum(len(groups[g]) for g in combo)
            if size > n_low:
                continue
            whole = [ly for g in combo for ly in groups[g]]
            options = [(whole, None)] if size == n_low else []
            for g in range(len(groups)):
                if g not in combo and len(groups[g]) > n_low - size > 0:
                    part = sorted(groups[g], key=lambda ly: (sens[ly], ly))[:n_low - size]
                    options.append((whole + part, g))
            for layers, split in options:
                layers = sorted(layers)
                key = (math.fsum(sens[ly] for ly in layers), layers)
                if best is None or key < best[0]:
                    best = (key, split)
    if best is None:
        raise ValueError(f"no assignment with exactly {n_low} low-bit layers")
    return best[0][1], best[1]


def search(csv_path, n_low=4, eps=0.05, min_samples=2):
    sens = layer_sensitivity(csv_path)
    pareto_check(sens)
    s = np.asarray(sens, dtype=np.float64)
    if s.max() == s.min():
        raise ValueError("all layer sensitivities are equal: min-max normalization undefined")
    norm = ((s - s.min()) / (s.max() - s.min())).tolist()
    labels = dbscan_1d(norm, eps, min_samples)
    low, split = select_low_layers(sens, labels, n_low)
    split_cluster = None if split is None else labels[groups_of(labels)[split][0]]
    bits = [LOW_BITS if ly in low else HIGH_BITS for ly in range(len(sens))]
    avg = sum(bits) / len(bits)
    cfg = {
        "layer_bits": bits,
        "high_bit_layers": [ly for ly in range(len(bits)) if bits[ly] == HIGH_BITS],
        "low_bit_layers": low,
        "high_bits": HIGH_BITS,
        "low_bits": LOW_BITS,
        "avg_bits": round(avg, 4),
        "model": f"Qwen2-VL-7B-Instruct ({len(bits)} layers)",
        "description": (
            f"KVTuner (arXiv 2502.04420) layer-wise search reproduced on Qwen2-VL-7B: {n_low} layers at 2-bit OSCAR "
            f"(KV2), other {len(bits) - n_low} at 4-bit KIVI g64 (KV4). Layer sensitivity = sum over KV heads of "
            f"{METRIC} (8 MLVU OSCAR-calibration videos, 6K pooling on); intra-layer Pareto pruning over {{KV4, KV2}}; "
            f"inter-layer DBSCAN eps={eps} min_samples={min_samples} on min-max normalized sensitivity. DEVIATION: the "
            f"optuna MOEA/D 200-trial accuracy search (App. D.3) is replaced by the exact minimum of summed layer "
            f"sensitivity over cluster-respecting assignments with exactly {n_low} KV2 layers (at most one cluster "
            f"split, least-sensitive members first) because each trial needs video prefills."),
        "source": "kvtuner",
        "sensitivity": sens,
        "sensitivity_normalized": norm,
        "cluster_labels": labels,
        "split_cluster": split_cluster,
        "input_csv": os.path.abspath(csv_path),
        "input_csv_sha256": sha256_of(csv_path),
        "eps": eps,
        "min_samples": min_samples,
    }
    return cfg


def table_md(cfg):
    lines = [f"KVTuner search: input {cfg['input_csv']} (sha256 {cfg['input_csv_sha256']})",
             f"eps={cfg['eps']} min_samples={cfg['min_samples']} low layers {cfg['low_bit_layers']} "
             f"split_cluster={cfg['split_cluster']} avg_bits={cfg['avg_bits']}", "",
             "| layer | s_l | s_l normalized | cluster | bits |", "|---|---|---|---|---|"]
    for ly, b in enumerate(cfg["layer_bits"]):
        lines.append(f"| {ly} | {cfg['sensitivity'][ly]:.6e} | {cfg['sensitivity_normalized'][ly]:.4f} | "
                     f"{cfg['cluster_labels'][ly]} | {b} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="headmix sensitivity_table.csv")
    parser.add_argument("--out", required=True, help="output config json")
    parser.add_argument("--n_low", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.05)
    parser.add_argument("--min_samples", type=int, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s", stream=sys.stderr)
    cfg = search(args.csv, args.n_low, args.eps, args.min_samples)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")
    log.info("wrote %s", args.out)
    sys.stdout.write(table_md(cfg))


if __name__ == "__main__":
    main()
