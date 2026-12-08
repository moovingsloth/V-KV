"""
List the Video-MME shards of scripts/eval/submit_layermix_eval.sh: per split (--durations) and shard count, the videos
dealt round-robin to each shard (qwen_inference_ovu.shard_by_video over the split's videos in dataset order: shard i
gets split-video positions i, i + N, i + 2N, ...), and their question count and first / last question_id.

    python scripts/eval/layermix_shards.py [--data_path <videomme dir>] [--long_shards 4] [--short_shards 2] [--json out]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def shard_table(data, splits):
    from vkv.qwen_inference_ovu import shard_by_video
    rows = []
    for split, n in splits:
        part = [item for item in data if item.get("duration") == split]
        n_videos = len({item["video"] for item in part})
        for i in range(n):
            items = shard_by_video(part, n, i)
            qids = [str(item.get("question_id")) for item in items]
            rows.append({"split": split, "shard": f"shard_{i:02d}_of_{n:02d}",
                         "videos": len({x["video"] for x in items}), "questions": len(items),
                         "first_question_id": qids[0] if qids else None,
                         "last_question_id": qids[-1] if qids else None,
                         "rule": f"{split} video positions {i}, {i + n}, ... of {n_videos} (round-robin)"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--long_shards", type=int, default=4)
    parser.add_argument("--short_shards", type=int, default=2)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    from vkv.dataset_utils import EvalDataset, get_default_data_path
    data = EvalDataset(args.data_path or get_default_data_path("videomme"), "videomme").data
    rows = shard_table(data, [("long", args.long_shards), ("short", args.short_shards)])
    for r in rows:
        print(f"{r['split']:6s} {r['shard']}  videos {r['videos']:3d}  questions {r['questions']:3d}  "
              f"{r['first_question_id']} .. {r['last_question_id']}  ({r['rule']})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
