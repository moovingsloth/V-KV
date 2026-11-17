"""
Bit assignments for head-wise mixed precision from the stage-1 sensitivity table

    python scripts/headmix_assign.py --table <sens_dir>/sensitivity_table.csv --out_dir <assign_dir>

Writes six --head_bits files and assign_summary.csv:
  headmix_top{25,50,75}.json   the most sensitive 25 / 50 / 75 % of the KV heads (28 / 56 / 84 of 112) 4-bit, the
                               rest 2-bit. Sensitivity: --metric (default kl_full_mean, the mean answer-logit KL over
                               the videos), ties broken by --tiebreak (default attn_out_mse_mean), then by flat index
  headmix_rand{25,50,75}.json  the same counts chosen uniformly at random: rng = numpy.random.default_rng(--seed,
                               default 0), then rng.choice(num_heads, n, replace=False) for 25, 50, 75 % in that
                               order. One generator, three draws: the three sets are independent (not nested)
Each file: head_bits [layers][kv heads], avg_kv_bits, n_heads_4bit, n_heads_2bit, ratio, rule, heads_4bit (flat
indices = layer * num_kv_heads + kv_head), metric / tiebreak or seed, source table path and sha256.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

RATIOS = (0.25, 0.5, 0.75)


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_table(path: str):
    """(rows sorted by flat_head, num_layers, num_kv_heads)"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows")
    for r in rows:
        r["layer"], r["kv_head"], r["flat_head"] = int(r["layer"]), int(r["kv_head"]), int(r["flat_head"])
    rows.sort(key=lambda r: r["flat_head"])
    num_layers = max(r["layer"] for r in rows) + 1
    num_kv_heads = max(r["kv_head"] for r in rows) + 1
    if [r["flat_head"] for r in rows] != list(range(num_layers * num_kv_heads)):
        sys.exit(f"{path}: expected flat heads 0..{num_layers * num_kv_heads - 1} once each")
    for r in rows:
        if r["flat_head"] != r["layer"] * num_kv_heads + r["kv_head"]:
            sys.exit(f"{path}: flat_head {r['flat_head']} != layer * {num_kv_heads} + kv_head")
    return rows, num_layers, num_kv_heads


def _value(row: dict, column: str) -> float:
    if column not in row:
        sys.exit(f"sensitivity table has no column {column}")
    v = row[column]
    if v in ("", "None", "nan"):
        sys.exit(f"head {row['flat_head']}: no {column} value (missing stage-1 pairs?)")
    return float(v)


def rank_heads(rows: list, metric: str, tiebreak: str) -> list:
    """Flat heads, most sensitive first: metric descending, then tiebreak descending, then flat index ascending"""
    return [r["flat_head"] for r in sorted(rows, key=lambda r: (-_value(r, metric), -_value(r, tiebreak),
                                                                r["flat_head"]))]


def bits_matrix(heads_4bit, num_layers: int, num_kv_heads: int) -> list:
    bits = np.full((num_layers, num_kv_heads), 2, dtype=np.int64)
    for h in heads_4bit:
        bits[h // num_kv_heads, h % num_kv_heads] = 4
    return bits.tolist()


def assignments(rows: list, num_layers: int, num_kv_heads: int, metric: str, tiebreak: str, seed: int) -> dict:
    """name -> assignment dict (without the source fields)"""
    n = num_layers * num_kv_heads
    order = rank_heads(rows, metric, tiebreak)
    rng = np.random.default_rng(seed)
    out = {}
    for ratio in RATIOS:
        k = round(n * ratio)
        pct = round(ratio * 100)
        top = sorted(order[:k])
        out[f"top{pct}"] = {"rule": "top", "metric": metric, "tiebreak": tiebreak, "heads_4bit": top}
    for ratio in RATIOS:  # one generator, drawn in this order
        k = round(n * ratio)
        pct = round(ratio * 100)
        pick = sorted(int(h) for h in rng.choice(n, size=k, replace=False))
        out[f"rand{pct}"] = {"rule": "random", "seed": seed, "draw": f"default_rng({seed}).choice({n}, {k}, "
                             f"replace=False), draw {RATIOS.index(ratio) + 1} of 3", "heads_4bit": pick}
    for name, a in out.items():
        a["ratio"] = len(a["heads_4bit"]) / n
        a["head_bits"] = bits_matrix(a["heads_4bit"], num_layers, num_kv_heads)
        a["n_heads_4bit"] = len(a["heads_4bit"])
        a["n_heads_2bit"] = n - a["n_heads_4bit"]
        a["avg_kv_bits"] = (4 * a["n_heads_4bit"] + 2 * a["n_heads_2bit"]) / n
        a["name"] = name
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="sensitivity_table.csv of scripts/headmix_aggregate.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--metric", default="kl_full_mean")
    p.add_argument("--tiebreak", default="attn_out_mse_mean")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    rows, num_layers, num_kv_heads = read_table(args.table)
    if any(math.isnan(_value(r, args.metric)) for r in rows):
        sys.exit(f"{args.table}: NaN in {args.metric}")
    os.makedirs(args.out_dir, exist_ok=True)
    source = {"source_table": os.path.abspath(args.table), "source_table_sha256": sha256(args.table)}
    summary = []
    for name, a in assignments(rows, num_layers, num_kv_heads, args.metric, args.tiebreak, args.seed).items():
        path = os.path.join(args.out_dir, f"headmix_{name}.json")
        with open(path, "w") as f:
            json.dump({**a, **source}, f, indent=1)
        summary.append({"name": name, "file": path, "rule": a["rule"], "ratio": a["ratio"],
                        "n_heads_4bit": a["n_heads_4bit"], "n_heads_2bit": a["n_heads_2bit"],
                        "avg_kv_bits": a["avg_kv_bits"], "metric": a.get("metric", ""),
                        "tiebreak": a.get("tiebreak", ""), "seed": a.get("seed", ""),
                        "heads_4bit": " ".join(map(str, a["heads_4bit"])), "file_sha256": sha256(path),
                        **source})
        print(f"{name}: {a['n_heads_4bit']} heads 4-bit, avg {a['avg_kv_bits']:.2f} bits -> {path}")
    with open(os.path.join(args.out_dir, "assign_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
