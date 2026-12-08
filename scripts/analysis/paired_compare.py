"""
Paired comparison of two Video-MME runs (results.json of each) on the same questions

    python scripts/analysis/paired_compare.py <baseline run dir> <run dir> [<run dir> ...]

For every run against the baseline: accuracy (overall, short / medium / long), questions fixed / broken, exact
two-sided McNemar p-value, and means over questions of retained vision tokens per head, KV MB, prefill / decode s.
"""

import argparse
import json
import math
import os


def load(run_dir):
    with open(os.path.join(run_dir, "results.json")) as f:
        res = json.load(f)
    return {(r["video_path"], r["question"]): r for r in res["results"]}


def mcnemar_p(b, c):
    """Exact two-sided McNemar test (binomial on the discordant pairs)"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mean(rows, key, scale=1.0):
    values = [r[key] for r in rows if r.get(key) is not None]
    return sum(values) / len(values) * scale if values else float("nan")


def acc(rows):
    return 100 * sum(r["is_correct"] for r in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()

    base = load(args.baseline)
    print("| Run | Short | Medium | Long | Avg | Δ | fixed / broken | p | vision tok/head | KV MB | prefill s | decode s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for path in [args.baseline] + args.runs:
        run = load(path)
        keys = sorted(base.keys() & run.keys())
        if len(keys) != len(base) or len(keys) != len(run):
            print(f"warning: {path}: {len(keys)} common questions ({len(base)} baseline, {len(run)} run)")
        rows = [run[k] for k in keys]
        split = {d: [r for r in rows if r.get("duration") == d] for d in ("short", "medium", "long")}
        fixed = sum(run[k]["is_correct"] and not base[k]["is_correct"] for k in keys)
        broken = sum(base[k]["is_correct"] and not run[k]["is_correct"] for k in keys)
        delta = acc(rows) - acc([base[k] for k in keys])
        print(f"| {os.path.basename(os.path.normpath(path))} | "
              + " | ".join(f"{acc(split[d]):.1f}" for d in split)
              + f" | {acc(rows):.1f} | {delta:+.1f} | {fixed} / {broken} | {mcnemar_p(fixed, broken):.2g} | "
              f"{mean(rows, 'retained_vision_tokens_per_head') / 1e3:.1f}K | {mean(rows, 'kv_bytes', 1e-6):.0f} | "
              f"{mean(rows, 'prefill_time'):.1f} | {mean(rows, 'decode_time'):.2f} |")


if __name__ == "__main__":
    main()
