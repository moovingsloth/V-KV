"""
Compare runs of different --kv_bits settings (one results.json per run) in a Markdown table

    python scripts/analysis/summarize_kv_modes.py results/kv_modes/Qwen2.5-VL-7B-Instruct/{fp16,fp16_lowmem,int4,int2}[...]

Accuracy is overall and per VideoMME duration. Memory is the max over samples of torch.cuda.max_memory_allocated
(weights, inputs, KV cache and its metadata, temporaries), measured in each run's own process. Tokens and times are
means over block-processed samples. The first run is the reference for the memory check.
"""

import argparse
import json
import os
import sys


def load(run_dir):
    with open(os.path.join(run_dir, "results.json")) as f:
        return json.load(f)


def run_name(run_dir):
    """<exp_tag> of <...>/<exp_tag> or <...>/<exp_tag>/shards/<shard>"""
    parts = os.path.normpath(run_dir).split(os.sep)
    return parts[parts.index("shards") - 1] if "shards" in parts else parts[-1]


def block_mean(results, key):
    values = [r[key] for r in results if r.get("block_processing") and r.get(key) is not None]
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--output", default=None, help="Also write the table to this Markdown file")
    args = parser.parse_args()

    runs = [(run_name(d), load(d)) for d in args.run_dirs]
    ref_peak = runs[0][1]["efficiency"]["overall"].get("peak_mem_allocated_gib")
    durations = [d for d in ("short", "medium", "long")
                 if any(d in r["accuracy_statistics"].get("duration_accuracy", {}) for _, r in runs)]

    header = (["run", "kv_bits", "low_mem", "questions", "acc"] + [f"acc {d}" for d in durations]
              + ["retained vision tok/head", "INT tok/head", "KV MiB", "peak alloc GiB", "peak reserved GiB",
                 "<= ref peak", "prefill s", "decode s", "compress s"])
    rows = []
    for name, res in runs:
        cfg, acc, eff = res["experiment_config"], res["accuracy_statistics"], res["efficiency"]["overall"]
        results = res["results"]
        peak = eff.get("peak_mem_allocated_gib", float("nan"))
        rows.append([
            name, cfg.get("kv_bits", 16), cfg.get("low_mem_prefill", False), acc["total_questions"],
            f"{acc['overall_accuracy'] * 100:.2f}",
            *[f"{acc['duration_accuracy'][d] * 100:.2f}" if d in acc.get("duration_accuracy", {}) else "-"
              for d in durations],
            f"{block_mean(results, 'retained_vision_tokens_per_head'):.0f}",
            f"{block_mean(results, 'quant_tokens_per_head'):.0f}",
            f"{block_mean(results, 'kv_bytes') / 2 ** 20:.1f}",
            f"{peak:.3f}", f"{eff.get('peak_mem_reserved_gib', float('nan')):.3f}",
            "ref" if ref_peak is None or name == runs[0][0] else ("yes" if peak <= ref_peak else "NO"),
            f"{block_mean(results, 'prefill_time'):.2f}", f"{block_mean(results, 'decode_time'):.2f}",
            f"{block_mean(results, 'compress_time'):.2f}" if any("compress_time" in r for r in results) else "-",
        ])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    table = "\n".join(lines)
    print(table)
    budget_failures = [(name, r["video_name"]) for name, res in runs for r in res["results"]
                       if r.get("kv_budget_ok") is False]
    if budget_failures:
        print(f"\nKV budget exceeded in: {budget_failures}")
    if args.output:
        with open(args.output, "w") as f:
            f.write(table + "\n")
    return 1 if budget_failures else 0


if __name__ == "__main__":
    sys.exit(main())
