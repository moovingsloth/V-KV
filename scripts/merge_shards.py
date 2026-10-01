"""
Merge <run_dir>/shards/shard_XX_of_NN/results.json into <run_dir>/{results,accuracy}.json.

    python scripts/merge_shards.py results/ovu/Qwen2.5-VL-7B-Instruct/<exp_tag>
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qwen_inference_ovu import build_final_results, save_results  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    args = parser.parse_args()

    shard_files = sorted(glob.glob(os.path.join(args.run_dir, "shards", "shard_*_of_*", "results.json")))
    if not shard_files:
        sys.exit(f"No shard results under {args.run_dir}/shards")
    num_shards = {int(re.search(r"_of_(\d+)", f).group(1)) for f in shard_files}
    if len(num_shards) != 1:
        sys.exit(f"Shards from different splits: {sorted(num_shards)}")
    expected = num_shards.pop()
    if len(shard_files) != expected:
        sys.exit(f"{len(shard_files)} of {expected} shards finished")

    results, configs = [], []
    for path in shard_files:
        with open(path) as f:
            shard = json.load(f)
        results.extend(shard["results"])
        configs.append(shard["experiment_config"])
    if any(c != configs[0] for c in configs):
        sys.exit("Shards were run with different experiment configs")

    config = {**configs[0], "num_shards": expected}
    final_results = build_final_results(results, config["dataset"], config)
    save_results(final_results, config["dataset"], args.run_dir)

    stats = final_results["accuracy_statistics"]
    print(f"Merged {expected} shards: {stats['total_correct']}/{stats['total_questions']} = {stats['overall_accuracy']:.4f}")
    with open(os.path.join(args.run_dir, "accuracy.json")) as f:
        print(f.read())


if __name__ == "__main__":
    main()
