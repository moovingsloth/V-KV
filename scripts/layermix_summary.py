"""
Summary of the layer-wise mixed-precision runs (docs/layermix.md): merges every complete run under
<output_dir>/Qwen2-VL-7B-Instruct/layermix_* / kvtuner_* that has no results.json yet (scripts/merge_shards.py), then
one row per (condition, split; a non-6k run gets _<budget>, e.g. kvtuner_3p71_12k): questions, accuracy, latency
(mean inference_time per question = prefill + decode, s), mean prefill_time, peak GPU memory (max
peak_mem_allocated_gib / reserved over the questions), decode throughput (decode_tok_per_s_total), questions per
GPU-hour (questions / summed inference_time) and kv_mib (mean per-question kv_bytes / 2^20). Uniform baselines are
given as --baseline <label>=<run dir or results.json> (rows filtered to the same durations, e.g. the INT4 KIVI g64 6K
pooling-on run of job 117397). Writes <output_dir>/summary.md and summary.csv.

    python scripts/layermix_summary.py <output_dir> [--baseline all4=<run dir>] [--no_merge]
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["condition", "split", "n", "accuracy", "latency_s", "prefill_s", "peak_alloc_gib", "peak_reserved_gib",
          "decode_tok_per_s", "questions_per_gpu_hour", "kv_mib", "kv_quantizer", "high_bit_layers", "source"]


def merge_complete(run_dir):
    """Run merge_shards.py on run_dir if every shard has results.json and the run has none; True if merged now"""
    if os.path.exists(os.path.join(run_dir, "results.json")):
        return False
    paths = glob.glob(os.path.join(run_dir, "shards", "shard_*_of_*", "results.json"))
    if not paths:
        return False
    n = int(re.search(r"_of_(\d+)", paths[0]).group(1))
    if len(paths) != n:
        print(f"{run_dir}: {len(paths)}/{n} shards done, not merged")
        return False
    subprocess.run([sys.executable, os.path.join(HERE, "merge_shards.py"), run_dir], check=True)
    return True


def rows_of(results_path, condition, splits=None):
    with open(results_path) as f:
        res = json.load(f)
    config = res.get("experiment_config", {})
    out = []
    by_split = {}
    for r in res["results"]:
        by_split.setdefault(r.get("duration"), []).append(r)
    for split, rs in sorted(by_split.items(), key=lambda kv: str(kv[0])):
        if splits and split not in splits:
            continue
        inf = [r["inference_time"] for r in rs if r.get("inference_time") is not None]
        pre = [r["prefill_time"] for r in rs if r.get("prefill_time") is not None]
        pa = [r["peak_mem_allocated_gib"] for r in rs if r.get("peak_mem_allocated_gib") is not None]
        pr = [r["peak_mem_reserved_gib"] for r in rs if r.get("peak_mem_reserved_gib") is not None]
        tok = [(r["decode_timed_tokens"], r["decode_time_s"]) for r in rs
               if r.get("decode_timed_tokens") is not None and r.get("decode_time_s")]
        kvb = [r["kv_bytes"] for r in rs if r.get("kv_bytes") is not None]
        out.append({
            "condition": condition, "split": split, "n": len(rs),
            "accuracy": sum(bool(r["is_correct"]) for r in rs) / len(rs),
            "latency_s": sum(inf) / len(inf) if inf else None,
            "prefill_s": sum(pre) / len(pre) if pre else None,
            "peak_alloc_gib": max(pa) if pa else None, "peak_reserved_gib": max(pr) if pr else None,
            "decode_tok_per_s": sum(n for n, _ in tok) / sum(t for _, t in tok) if tok else None,
            "questions_per_gpu_hour": len(inf) * 3600 / sum(inf) if inf else None,
            "kv_mib": sum(kvb) / len(kvb) / 2**20 if kvb else None,
            "kv_quantizer": config.get("kv_quantizer"), "high_bit_layers": config.get("high_bit_layers"),
            "source": results_path,
        })
    return out


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else str(v)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir")
    parser.add_argument("--baseline", action="append", default=[], help="label=<run dir or results.json>")
    parser.add_argument("--splits", default="long,short")
    parser.add_argument("--no_merge", action="store_true")
    args = parser.parse_args()
    splits = args.splits.split(",")
    rows = []
    for label_path in args.baseline:
        label, _, path = label_path.partition("=")
        if os.path.isdir(path):
            path = os.path.join(path, "results.json")
        rows += rows_of(path, label, splits)
    run_dirs = [d for pat in ("layermix_*", "kvtuner_*") for d in glob.glob(os.path.join(args.output_dir, "*", pat))]
    for run_dir in sorted(run_dirs):
        if not args.no_merge:
            merge_complete(run_dir)
        path = os.path.join(run_dir, "results.json")
        if not os.path.exists(path):
            continue
        m = re.match(r"(?:layermix|kvtuner)_(.+)_vmme(?:long|short|medium)_(\d+k)_", os.path.basename(run_dir))
        cond = (m.group(1) + ("" if m.group(2) == "6k" else f"_{m.group(2)}")) if m else os.path.basename(run_dir)
        rows += rows_of(path, cond, splits)
    rows.sort(key=lambda r: (splits.index(r["split"]) if r["split"] in splits else 9, r["condition"]))
    with open(os.path.join(args.output_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    lines = ["| " + " | ".join(FIELDS[:-1]) + " |", "|" + "---|" * (len(FIELDS) - 1)]
    lines += ["| " + " | ".join(fmt(r[k]) for k in FIELDS[:-1]) + " |" for r in rows]
    with open(os.path.join(args.output_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n\nSources:\n" + "\n".join(f"- {r['condition']} {r['split']}: {r['source']}"
                                                                for r in rows) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
