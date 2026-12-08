#!/usr/bin/env python3
"""
Head-wise counterpart of the 4-layer / 14-layer layermix conditions (Dongwon 2026-11-18 22:57, approved 23:02).

Same KV budget and the same number of 4-bit KV heads as the layer conditions: 16 KV heads (= 4 layers x 4 KV heads,
mean 2.2857 bits) and 56 KV heads (= 14 layers, mean 3.0 bits) of the 112 KV heads of Qwen2-VL-7B (28 layers x 4)
at 4-bit KIVI g64, the rest 2-bit OSCAR. Three selections per count:
  long<N>       the N KV heads with the longest average attention distance
  short<N>      the N KV heads with the shortest (bottom of the same ranking)
  rand<N>_seed0 numpy.random.default_rng(0).choice(112, N, replace=False) over flat index layer*4 + kv_head

Ranking source = the layer conditions' source: dist_slot01_mlvu (MLVU needle video, avg_attn_dist_heads_slot01_mlvu.npy,
mean over the 256 position bins) of data/headmix/avg_attn_dist_qheads_20261117.csv (from headmix-longdist 06cf066).
A KV head's score is the mean over its 7 query heads (q_head // 7, GQA order of repeat_kv); descending, ties by flat
index ascending. The per-layer mean of the same column ranks layers 4,5,7,6 first and 27,15,18,16 last, i.e. exactly
the long4 / short4 layers of configs/layermix, and its top 14 are the red4_blue2 layers.

    python3 scripts/calibration/headmix_matched_assign.py [--dist_table ...] [--column dist_slot01_mlvu] [--out_dir configs/headmix_matched]

Writes <out_dir>/{long16,short16,rand16_seed0,long56,short56,rand56_seed0}.json ({"head_bits": [28][4], ...}, loadable by
quant_kv.load_head_bits) and <out_dir>/rank_<column>.csv (all 112 KV heads in rank order). Pure stdlib + numpy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

NUM_LAYERS = 28
NUM_KV_HEADS = 4
Q_PER_KV = 7
COUNTS = (16, 56)
HIGH, LOW = 4, 2


def kv_head_scores(table: str, column: str) -> dict[tuple[int, int], float]:
    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    with open(table) as f:
        for r in csv.DictReader(f):
            layer, q = int(r["layer"]), int(r["q_head"])
            kv = q // Q_PER_KV
            if "kv_head" in r and r["kv_head"] != "" and int(r["kv_head"]) != kv:
                raise ValueError(f"kv_head mismatch at layer {layer} q_head {q}")
            acc[(layer, kv)].append(float(r[column]))
    if len(acc) != NUM_LAYERS * NUM_KV_HEADS or any(len(v) != Q_PER_KV for v in acc.values()):
        raise ValueError(f"{table}: expected {NUM_LAYERS}x{NUM_KV_HEADS} KV heads with {Q_PER_KV} query heads each")
    return {k: sum(v) / len(v) for k, v in acc.items()}


def ranking(scores: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    return sorted(scores, key=lambda k: (-scores[k], k[0] * NUM_KV_HEADS + k[1]))


def selections(rank: list[tuple[int, int]]) -> dict[str, list[tuple[int, int]]]:
    n_total = NUM_LAYERS * NUM_KV_HEADS
    out = {}
    for n in COUNTS:
        out[f"long{n}"] = sorted(rank[:n])
        out[f"short{n}"] = sorted(rank[-n:])
        flat = np.random.default_rng(0).choice(n_total, n, replace=False)
        out[f"rand{n}_seed0"] = sorted((int(i) // NUM_KV_HEADS, int(i) % NUM_KV_HEADS) for i in flat)
    return out


def head_bits_of(heads: list[tuple[int, int]]) -> list[list[int]]:
    bits = [[LOW] * NUM_KV_HEADS for _ in range(NUM_LAYERS)]
    for layer, kv in heads:
        bits[layer][kv] = HIGH
    return bits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist_table", default="data/headmix/avg_attn_dist_qheads_20261117.csv")
    ap.add_argument("--column", default="dist_slot01_mlvu")
    ap.add_argument("--out_dir", default="configs/headmix_matched")
    args = ap.parse_args()
    with open(args.dist_table, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    scores = kv_head_scores(args.dist_table, args.column)
    rank = ranking(scores)
    os.makedirs(args.out_dir, exist_ok=True)
    rank_path = os.path.join(args.out_dir, f"rank_{args.column}.csv")
    sels = selections(rank)
    with open(rank_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "layer", "kv_head", "flat_index", "score"] + list(sels))
        for i, (layer, kv) in enumerate(rank):
            w.writerow([i + 1, layer, kv, layer * NUM_KV_HEADS + kv, f"{scores[(layer, kv)]:.4f}"]
                       + [int((layer, kv) in sels[c]) for c in sels])
    for cond, heads in sels.items():
        n = len(heads)
        rule = "rand" if cond.startswith("rand") else cond.rstrip("0123456789")
        doc = {
            "head_bits": head_bits_of(heads),
            "high_bit_heads": [[layer, kv] for layer, kv in heads],
            "n_heads_4bit": n,
            "n_heads_2bit": NUM_LAYERS * NUM_KV_HEADS - n,
            "avg_bits": round((HIGH * n + LOW * (NUM_LAYERS * NUM_KV_HEADS - n)) / (NUM_LAYERS * NUM_KV_HEADS), 4),
            "rule": rule,
            "matched_layer_condition": {16: "4 layers (long4/short4/first4/last4)", 56: "14 layers (red4_blue2/blue4_red2/rand4_seed0)"}[n],
            "source_dist_table": args.dist_table,
            "source_dist_table_sha256": sha,
            "score": f"mean of {args.column} over the {Q_PER_KV} query heads of each KV head (q_head // {Q_PER_KV})",
            "rank_file": rank_path,
            "random": "numpy.random.default_rng(0).choice(112, N, replace=False), flat = layer*4 + kv_head" if rule == "rand" else None,
            "model": "Qwen2-VL-7B-Instruct (28 layers x 4 KV heads)",
            "description": f"{n} KV heads 4-bit KIVI g64 ({rule}), other {112 - n} 2-bit OSCAR (Dongwon 2026-11-18 22:57 / 23:02)",
        }
        with open(os.path.join(args.out_dir, f"{cond}.json"), "w") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print(cond, n, doc["avg_bits"], heads)


if __name__ == "__main__":
    main()
