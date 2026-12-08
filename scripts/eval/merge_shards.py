"""
Merge <run_dir>/shards/shard_XX_of_NN/results.json into <run_dir>/{results,accuracy,efficiency}.json
Merge retained_tokens/*.npz from the shards by hard link, falling back to a copy.

    python scripts/eval/merge_shards.py results/ovu/Qwen2.5-VL-7B-Instruct/<exp_tag>
"""

import argparse
import filecmp
import glob
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from vkv.qwen_inference_ovu import save_results, summarize_results  # noqa: E402

# Differ between shards without meaning a different experiment.
# weights_mem_gib: measured per process, dropped from the merged config.
# attn_sparsity_dir: each shard writes .../attn_sparsity/shard_XX (submit_quantonly_eval.sh);
# the merged experiment_config keeps those paths as a list, in shard order.
PER_PROCESS_KEYS = {"weights_mem_gib"}
PER_SHARD_PATH_KEYS = {"attn_sparsity_dir"}
COMPARE_SKIP_KEYS = PER_PROCESS_KEYS | PER_SHARD_PATH_KEYS


def check_retained_tokens_match(source, target):
    if not filecmp.cmp(source, target, shallow=False):
        sys.exit(f"Conflicting retained_tokens files: {source} and {target}")


def merge_retained_tokens(paths, run_dir, shard_results):
    """Merge shard dumps without overwriting existing files."""
    directories = [os.path.join(os.path.dirname(path), "retained_tokens") for path in paths]
    present = [os.path.isdir(directory) for directory in directories]
    if not any(present):
        return
    expected_names = set()
    for path, directory, exists, rows in zip(paths, directories, present, shard_results):
        if not exists and rows:
            sys.exit(f"Missing retained_tokens directory for finished shard: {directory}")
        for index, row in enumerate(rows):
            if row.get("question_id") is None:
                sys.exit(f"Missing question_id in result row {index} for finished shard: {path}")
            expected_names.add(str(row["question_id"]).replace(os.sep, "_"))

    dumps = [path for directory in directories for path in sorted(glob.glob(os.path.join(directory, "*.npz")))]
    destination = os.path.join(run_dir, "retained_tokens")
    os.makedirs(destination, exist_ok=True)
    for source in dumps:
        target = os.path.join(destination, os.path.basename(source))
        if os.path.lexists(target):
            check_retained_tokens_match(source, target)
            continue
        try:
            os.link(source, target)
        except FileExistsError:
            check_retained_tokens_match(source, target)
        except OSError:
            fd, temporary = tempfile.mkstemp(dir=destination, prefix=".tmp-", suffix=".npz")
            try:
                os.close(fd)
                shutil.copy2(source, temporary)
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    check_retained_tokens_match(source, target)
            finally:
                os.unlink(temporary)

    names = {os.path.basename(path)[:-4] for path in glob.glob(os.path.join(destination, "*.npz"))}
    missing, extra = expected_names - names, names - expected_names
    if missing or extra:
        sys.exit(f"retained_tokens name mismatch in {destination}: "
                 f"missing {len(missing)} {sorted(missing)[:5]}, extra {len(extra)} {sorted(extra)[:5]}")
    count = len(names)
    if count != len(dumps):
        sys.exit(f"retained_tokens count mismatch in {destination}: {count} distinct npz names, "
                 f"expected {len(dumps)} files from {len(paths)} shards")
    print(f"Merged retained_tokens: {count} files from {len(paths)} shards")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--skip_retained_tokens", action="store_true", help="Skip merging retained-token dumps")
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

    results, configs, provenances, shard_results, raw_configs = [], [], [], [], []
    for path in paths:
        with open(path) as f:
            shard = json.load(f)
        results.extend(shard["results"])
        shard_results.append(shard["results"])
        raw = shard["experiment_config"]
        raw_configs.append(raw)
        configs.append({k: v for k, v in raw.items() if k not in COMPARE_SKIP_KEYS})
        provenances.append(shard.get("provenance"))
    if any(c != configs[0] for c in configs):
        sys.exit("Shards were run with different experiment configs")

    config = {**configs[0], "num_shards": num_shards}
    for key in sorted(PER_SHARD_PATH_KEYS):
        values = [raw.get(key) for raw in raw_configs]
        if any(value is not None for value in values):
            config[key] = values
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
    if not args.skip_retained_tokens:
        merge_retained_tokens(paths, args.run_dir, shard_results)
    save_results(final_results, config["dataset"], args.run_dir)
    stats = final_results["accuracy_statistics"]
    print(f"Merged {num_shards} shards: {stats['total_correct']}/{stats['total_questions']} "
          f"= {stats['overall_accuracy']:.4f}")


if __name__ == "__main__":
    main()
