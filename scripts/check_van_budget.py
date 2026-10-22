#!/usr/bin/env python3
"""Fail closed on missing/mismatched VaN metadata or an exceeded per-question KV budget."""
import argparse
import json
import math
import sys


def check_results(data, granularity, segment_frames=1, agg="mean", expected_rows=5):
    expected = {"van_granularity": granularity, "van_segment_frames": segment_frames, "van_agg": agg}
    config = data["experiment_config"]
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"experiment_config {key}: expected {value!r}, got {config.get(key)!r}")
    rows = data["results"]
    if not rows or (expected_rows and len(rows) != expected_rows):
        raise ValueError(f"expected {expected_rows} rows, got {len(rows)}")
    for i, row in enumerate(rows):
        if row.get("kv_budget_ok") is not True:
            raise ValueError(f"row {i}: kv_budget_ok is not true")
        for key in ("kv_bytes", "kv_budget_before_compress", "max_kv_bytes_before_compress",
                    "prefill_time", "decode_time", "decode_time_s", "compress_time_s"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"row {i}: invalid or missing {key}")
        budget = row["kv_budget_before_compress"]
        if row["kv_bytes"] > budget or row["max_kv_bytes_before_compress"] > budget:
            raise ValueError(f"row {i}: KV bytes exceed budget {budget}")
        for key, value in expected.items():
            if granularity != "token" or key in row:
                if row.get(key) != value:
                    raise ValueError(f"row {i}: {key} does not match {value!r}")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_json")
    parser.add_argument("--granularity", required=True, choices=("token", "frame", "segment"))
    parser.add_argument("--segment-frames", type=int, default=1)
    parser.add_argument("--agg", choices=("mean", "max", "sum"), default="mean")
    parser.add_argument("--expected-rows", type=int, default=5, help="0: any nonempty result set")
    args = parser.parse_args()
    try:
        if args.segment_frames < 1 or args.expected_rows < 0:
            raise ValueError("segment-frames must be >= 1 and expected-rows >= 0")
        with open(args.results_json) as f:
            count = check_results(json.load(f), args.granularity, args.segment_frames, args.agg, args.expected_rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"check_van_budget: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {count} {args.granularity} rows within KV budgets ({args.results_json})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
