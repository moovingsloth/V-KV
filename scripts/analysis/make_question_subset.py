"""
Stratified question subset of a Video-MME video list: n questions per duration, whole videos first

    python scripts/analysis/make_question_subset.py --dev_csv <dev>.csv --per_duration 40 --seed 0 \
        --out_prefix results/dev_subset/videomme_tokdump120_seed0

Per duration (short, medium, long), the dev videos (sorted by videoID) are shuffled with random.Random(seed) (one
generator, durations in that order) and taken in that order with all their questions until n is reached; the last
video contributes a random sample of the questions still needed. Writes
    <out_prefix>.txt             video ids, for --video_list
    <out_prefix>.csv             videoID,yt,duration of those videos (the dev csv format)
    <out_prefix>_questions.txt   question ids, for --question_list (exactly n per duration)
"""

import argparse
import csv
import os
import random
from collections import defaultdict

import pandas as pd

DURATIONS = ("short", "medium", "long")
DEFAULT_PARQUET = "/data/dlehddnjs245/datasets/InfiniPot-V/videomme/videomme/test-00000-of-00001.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev_csv", required=True, help="videoID,yt,duration of the dev videos")
    parser.add_argument("--parquet", default=DEFAULT_PARQUET, help="Video-MME test parquet")
    parser.add_argument("--per_duration", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    with open(args.dev_csv) as f:
        dev = list(csv.DictReader(f))
    qa = pd.read_parquet(args.parquet)
    qa["yt"] = qa["url"].str.split("watch?v=", regex=False).str[-1]
    questions = defaultdict(list)
    for yt, qid in zip(qa["yt"], qa["question_id"]):
        questions[yt].append(str(qid))

    rng = random.Random(args.seed)
    videos, qids = [], []
    for duration in DURATIONS:
        pool = sorted((row for row in dev if row["duration"] == duration), key=lambda r: r["videoID"])
        rng.shuffle(pool)
        need = args.per_duration
        for row in pool:
            if need == 0:
                break
            qs = sorted(questions[row["yt"]])
            if not qs:
                raise SystemExit(f"no questions for {row['yt']}")
            take = qs if len(qs) <= need else sorted(rng.sample(qs, need))
            videos.append(row)
            qids += take
            need -= len(take)
        if need:
            raise SystemExit(f"{duration}: only {args.per_duration - need} questions in the dev list")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    with open(args.out_prefix + ".txt", "w") as f:
        f.writelines(row["yt"] + "\n" for row in videos)
    with open(args.out_prefix + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["videoID", "yt", "duration"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(videos)
    with open(args.out_prefix + "_questions.txt", "w") as f:
        f.writelines(qid + "\n" for qid in qids)
    counts = {d: sum(r["duration"] == d for r in videos) for d in DURATIONS}
    print(f"{len(videos)} videos {counts}, {len(qids)} questions -> {args.out_prefix}.{{txt,csv}}, _questions.txt")


if __name__ == "__main__":
    main()
