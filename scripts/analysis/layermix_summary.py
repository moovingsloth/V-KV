"""
Summary of the layer-wise mixed-precision runs (docs/layermix.md): merges every complete run under
<output_dir>/Qwen2-VL-7B-Instruct/layermix_* that has no results.json yet (scripts/eval/merge_shards.py), then one row per
(condition, split): questions, accuracy, latency (mean inference_time per question = prefill + decode, s), mean
prefill_time, peak GPU memory (max peak_mem_allocated_gib / reserved over the questions), decode throughput
(decode_tok_per_s_total) and questions per GPU-hour (questions / summed inference_time). Uniform baselines are given
as --baseline <label>=<run dir or results.json> (rows filtered to the same durations, e.g. the INT4 KIVI g64 6K
pooling-on run of job 117397). Writes <output_dir>/summary.md and summary.csv.
Splits: Video-MME short / medium / long (the question's duration) and mlvu (MLVU runs, whose rows have no duration).
Per row also the 2-bit layers per question (mean / min / max over the questions whose bits were decided, and the
number undecided = no compression in the video; adaptive runs, docs/adaptive_layer_bits.md, else from layer_bits /
high_bit_layers) and the mean retained vision tokens per head (all layers, 4-bit layers, 2-bit layers).

    python scripts/analysis/layermix_summary.py <output_dir> [--baseline all4=<run dir>] [--no_merge]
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
          "decode_tok_per_s", "questions_per_gpu_hour", "n_2bit_layers_mean", "n_2bit_layers_min",
          "n_2bit_layers_max", "n_undecided", "retained_vision_tokens", "retained_vision_tokens_4bit",
          "retained_vision_tokens_2bit", "kv_quantizer", "high_bit_layers", "source"]
RUN_RE = re.compile(r"(?:layermix|headmatch)_(.+)_(?:vmme(?:long|short|medium)|mlvu)_")


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def n_2bit_of(row, config):
    """2-bit layers of a question: logged per question (adaptive), else from the run's fixed layer bits"""
    if "n_2bit_layers" in row:
        return row["n_2bit_layers"]
    if config.get("layer_bits") is not None:
        return sum(b == 2 for b in config["layer_bits"])
    return None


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
        split = r.get("duration") or ("mlvu" if config.get("dataset") == "mlvu" else None)
        by_split.setdefault(split, []).append(r)
    for split, rs in sorted(by_split.items(), key=lambda kv: str(kv[0])):
        if splits and split not in splits:
            continue
        inf = [r["inference_time"] for r in rs if r.get("inference_time") is not None]
        pre = [r["prefill_time"] for r in rs if r.get("prefill_time") is not None]
        pa = [r["peak_mem_allocated_gib"] for r in rs if r.get("peak_mem_allocated_gib") is not None]
        pr = [r["peak_mem_reserved_gib"] for r in rs if r.get("peak_mem_reserved_gib") is not None]
        tok = [(r["decode_timed_tokens"], r["decode_time_s"]) for r in rs
               if r.get("decode_timed_tokens") is not None and r.get("decode_time_s")]
        n2 = [n_2bit_of(r, config) for r in rs]
        decided = [n for n in n2 if n is not None]
        out.append({
            "condition": condition, "split": split, "n": len(rs),
            "accuracy": sum(bool(r["is_correct"]) for r in rs) / len(rs),
            "latency_s": sum(inf) / len(inf) if inf else None,
            "prefill_s": sum(pre) / len(pre) if pre else None,
            "peak_alloc_gib": max(pa) if pa else None, "peak_reserved_gib": max(pr) if pr else None,
            "decode_tok_per_s": sum(n for n, _ in tok) / sum(t for _, t in tok) if tok else None,
            "questions_per_gpu_hour": len(inf) * 3600 / sum(inf) if inf else None,
            "n_2bit_layers_mean": mean(decided), "n_2bit_layers_min": min(decided) if decided else None,
            "n_2bit_layers_max": max(decided) if decided else None,
            "n_undecided": len(n2) - len(decided) if any("n_2bit_layers" in r for r in rs) else None,
            "retained_vision_tokens": mean([r.get("retained_vision_tokens_per_head") for r in rs]),
            "retained_vision_tokens_4bit": mean([r.get("retained_vision_tokens_per_head_4bit") for r in rs]),
            "retained_vision_tokens_2bit": mean([r.get("retained_vision_tokens_per_head_2bit") for r in rs]),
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
    parser.add_argument("--splits", default="short,medium,long,mlvu")
    parser.add_argument("--no_merge", action="store_true")
    args = parser.parse_args()
    splits = args.splits.split(",")
    rows = []
    for label_path in args.baseline:
        label, _, path = label_path.partition("=")
        if os.path.isdir(path):
            path = os.path.join(path, "results.json")
        rows += rows_of(path, label, splits)
    for run_dir in sorted(glob.glob(os.path.join(args.output_dir, "*", "layermix_*"))):
        if not args.no_merge:
            merge_complete(run_dir)
        path = os.path.join(run_dir, "results.json")
        if not os.path.exists(path):
            continue
        m = RUN_RE.match(os.path.basename(run_dir))
        rows += rows_of(path, m.group(1) if m else os.path.basename(run_dir), splits)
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
