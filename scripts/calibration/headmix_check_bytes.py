"""
Same memory = same stored bytes: check that the INT KV runs (head-wise mixed precision in particular) never held
more KV bytes than the FP16 cap of the 6K baselines

    python scripts/calibration/headmix_check_bytes.py <run dir | results.json> [--baseline <run dir | results.json>]

The cap of a question is the FP16 cache of the original setting right before a compression: system tokens +
block_size frames, i.e. (system_tokens + block_size x token_per_frame) x layers x 2 (K, V) x KV heads x head_dim x
2 bytes, recomputed here from the model shape (default Qwen2-VL-7B: 28 x 4 x 128, FP16) and the run's block_size.
For every question with an INT KV cache (kv_budget_before_compress in its row) it fails if
  - the cap the run used (kv_budget_before_compress) is not that FP16 cap,
  - the largest cache of the prefill (max_kv_bytes_before_compress, the real tensor bytes: codes, scales, zeros,
    key means / stds, KIVI key group ids, positions, FP16 system and recent tokens) or the final cache (kv_bytes)
    exceeds it, or kv_budget_ok is false,
  - kv_bits mixed: kv_bytes_4bit + kv_bytes_2bit != kv_bytes.
--baseline: the same questions (video_path, question_id / question) of another run (a uniform INT4 / INT2 run, or
the FP16 run, whose cap is the same formula over its own system_tokens / token_per_frame) must have the same cap.
Prints one JSON summary; exit 1 on any violation or if no question was checked.
"""

import argparse
import glob
import json
import os
import sys
from typing import Optional


def load_run(path: str) -> tuple:
    """(rows, experiment_config) of a results.json, a run dir's merged results.json, or its shards' results.json"""
    if os.path.isdir(path):
        merged = os.path.join(path, "results.json")
        files = [merged] if os.path.exists(merged) else sorted(
            glob.glob(os.path.join(path, "shards", "shard_*_of_*", "results.json")))
    else:
        files = [path]
    if not files:
        raise SystemExit(f"no results.json under {path}")
    rows, config = [], {}
    for f in files:
        with open(f) as fh:
            res = json.load(fh)
        rows.extend(res["results"])
        config = config or res.get("experiment_config", {})
    return rows, config


def fp16_cap(row: dict, block_size: int, num_layers: int, num_kv_heads: int, head_dim: int, fp_bytes: int) -> int:
    """FP16 bytes of system + block_size frames, the KV cap of the baselines"""
    return (row["system_tokens"] + block_size * row["token_per_frame"]) * num_layers * 2 * num_kv_heads * head_dim \
        * fp_bytes


def question_key(row: dict) -> tuple:
    return (row.get("video_path"), str(row.get("question_id", row.get("question"))))


def check(rows: list, config: dict, shape: dict, baseline: Optional[tuple] = None) -> dict:
    """Summary dict with "violations" (list of strings) and per-run byte statistics"""
    block = config["block_size"]
    base_caps = {}
    if baseline is not None:
        base_rows, base_config = baseline
        for r in base_rows:
            if "system_tokens" in r and "token_per_frame" in r:
                base_caps[question_key(r)] = r.get("kv_budget_before_compress") or fp16_cap(
                    r, base_config["block_size"], **shape)
    violations, ratios, eff, checked, compared = [], [], [], 0, 0
    for r in rows:
        if r.get("kv_budget_before_compress") is None:
            continue
        checked += 1
        name = f"{r.get('video_path')} q={r.get('question_id', r.get('question'))}"
        cap = fp16_cap(r, block, **shape)
        if r["kv_budget_before_compress"] != cap:
            violations.append(f"{name}: cap {r['kv_budget_before_compress']} B != FP16 cap {cap} B")
        for key in ("max_kv_bytes_before_compress", "kv_bytes"):
            if r[key] > cap:
                violations.append(f"{name}: {key} {r[key]} B > cap {cap} B")
        if not r.get("kv_budget_ok", False):
            violations.append(f"{name}: kv_budget_ok is false")
        if r.get("kv_bits") == "mixed" and r["kv_bytes_4bit"] + r["kv_bytes_2bit"] != r["kv_bytes"]:
            violations.append(f"{name}: kv_bytes_4bit + kv_bytes_2bit != kv_bytes")
        if baseline is not None and question_key(r) in base_caps:
            compared += 1
            if base_caps[question_key(r)] != cap:
                violations.append(f"{name}: cap {cap} B != baseline cap {base_caps[question_key(r)]} B")
        ratios.append(r["max_kv_bytes_before_compress"] / cap)
        if r.get("effective_kv_bits") is not None:
            eff.append(r["effective_kv_bits"])
    if not checked:
        violations.append("no question with an INT KV cache (kv_budget_before_compress) to check")
    return {
        "questions": len(rows), "checked": checked, "compared_with_baseline": compared,
        "kv_bits": config.get("kv_bits"), "avg_kv_bits": config.get("avg_kv_bits"),
        "max_kv_bytes_over_cap": max(ratios) if ratios else None,
        "mean_kv_bytes_over_cap": sum(ratios) / len(ratios) if ratios else None,
        "mean_effective_kv_bits": sum(eff) / len(eff) if eff else None,
        "violations": violations,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run dir (results.json or shards/*/results.json) or a results.json")
    p.add_argument("--baseline", default=None, help="run whose caps must match, question by question")
    p.add_argument("--num_layers", type=int, default=28)
    p.add_argument("--num_kv_heads", type=int, default=4)
    p.add_argument("--head_dim", type=int, default=128)
    p.add_argument("--fp_bytes", type=int, default=2, help="bytes per FP16 / BF16 element")
    args = p.parse_args(argv)
    shape = {"num_layers": args.num_layers, "num_kv_heads": args.num_kv_heads, "head_dim": args.head_dim,
             "fp_bytes": args.fp_bytes}
    rows, config = load_run(args.run)
    out = check(rows, config, shape, load_run(args.baseline) if args.baseline else None)
    out["violations_total"] = len(out["violations"])
    out["violations"] = out["violations"][:20]
    print(json.dumps(out, indent=2))
    return 1 if out["violations_total"] else 0


if __name__ == "__main__":
    sys.exit(main())
