"""
Merge <run_dir>/shards/shard_XX_of_NN/results.json into <run_dir>/{results,accuracy,efficiency}.json

    python scripts/merge_shards.py results/ovu/Qwen2.5-VL-7B-Instruct/<exp_tag>
"""

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qwen_inference_ovu import save_results, summarize_results  # noqa: E402

# Differ between shards without meaning a different experiment
PER_PROCESS_KEYS = {"weights_mem_gib"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.run_dir, "shards", "shard_*_of_*", "results.json")))
    if not paths:
        sys.exit(f"No shard results under {args.run_dir}/shards")
    splits = {int(re.search(r"_of_(\d+)", p).group(1)) for p in paths}
    if len(splits) != 1:
        sys.exit(f"Shards from different splits: {sorted(splits)}")
    num_shards = splits.pop()
    if len(paths) != num_shards:
        sys.exit(f"Only {len(paths)} of {num_shards} shards have finished")

    results, configs, provenances = [], [], []
    for path in paths:
        with open(path) as f:
            shard = json.load(f)
        results.extend(shard["results"])
        configs.append({k: v for k, v in shard["experiment_config"].items() if k not in PER_PROCESS_KEYS})
        provenances.append(shard.get("provenance"))
    if any(c != configs[0] for c in configs):
        sys.exit("Shards were run with different experiment configs")

    config = {**configs[0], "num_shards": num_shards}
    final_results = summarize_results(results, config["dataset"], config)
    if any(provenances):
        # Shards differ in --shard_index only; dirty if any shard ran from a dirty tree
        known = [p for p in provenances if p]
        args0 = {k: v for k, v in known[0]["args"].items() if k != "shard_index"}
        final_results = {"provenance": {
            "git_commit": known[0]["git_commit"] if len({p["git_commit"] for p in known}) == 1 else None,
            "git_dirty": any(p["git_dirty"] for p in known),
            "args": args0,
            "shards": provenances,
        }, **final_results}
    save_results(final_results, config["dataset"], args.run_dir)
    stats = final_results["accuracy_statistics"]
    print(f"Merged {num_shards} shards: {stats['total_correct']}/{stats['total_questions']} "
          f"= {stats['overall_accuracy']:.4f}")


if __name__ == "__main__":
    main()
