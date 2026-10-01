"""
Re-lay out the downloaded benchmarks into the directory structure dataset_utils.EvalDataset expects.

Videos are symlinked, never copied. Only metadata (JSON) is written.

    <out>/MLVU/json/{1_plotQA,...,7_topic_reasoning}.json   <out>/MLVU/video/<task>/<video>.mp4
    <out>/videomme/videomme/test-*.parquet                   <out>/videomme/video/<youtube id>.mp4
    <out>/egoschema/{questions,subset_answers}.json          <out>/egoschema/video/<q_uid>.mp4

Sources are the HF snapshots from /data/dlehddnjs245/datasets/download_*.sh
(sy1998/MLVU_dev, lmms-lab/Video-MME, lmms-lab/egoschema Subset).
"""

import argparse
import json
import os

import pandas as pd

# Official MLVU dev multiple-choice task numbering (sample/json/6_anomaly_reco.json follows it).
MLVU_TASKS = ["plotQA", "needle", "ego", "count", "order", "anomaly_reco", "topic_reasoning"]


def symlink(src, dst):
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    if os.path.islink(dst):
        if os.readlink(dst) == src:
            return
        os.remove(dst)
    os.symlink(src, dst)


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def prepare_mlvu(src, out):
    df = pd.read_parquet(os.path.join(src, "mlvu", "test-00000-of-00001.parquet"))
    assert set(df.task_type) == set(MLVU_TASKS), sorted(set(df.task_type))
    os.makedirs(os.path.join(out, "json"), exist_ok=True)
    for num, task in enumerate(MLVU_TASKS, start=1):
        name = f"{num}_{task}"
        video_dir = os.path.join(out, "video", name)
        os.makedirs(video_dir, exist_ok=True)
        items = []
        for row in df[df.task_type == task].itertuples():
            candidates = list(row.candidates)
            # The parquet appends "(A) ...\n(B) ..." to the question; dataset_utils rebuilds the options itself.
            question = row.question.split("\n(A)")[0].strip()
            items.append({
                "video": row.video_name,
                "duration": float(row.duration),
                "question": question,
                "candidates": candidates,
                "answer": candidates[ord(row.answer) - ord("A")],
                "question_type": task,
                "question_id": row.question_id,
            })
            symlink(os.path.join(src, row.video_name), os.path.join(video_dir, row.video_name))
        write_json(items, os.path.join(out, "json", f"{name}.json"))
        print(f"MLVU {name}: {len(items)} questions")


def prepare_videomme(src, out):
    os.makedirs(out, exist_ok=True)
    symlink(os.path.join(src, "videomme"), os.path.join(out, "videomme"))
    symlink(os.path.join(src, "subtitle"), os.path.join(out, "subtitle"))
    video_dir = os.path.join(out, "video")
    os.makedirs(video_dir, exist_ok=True)
    df = pd.read_parquet(os.path.join(src, "videomme", "test-00000-of-00001.parquet"))
    for vid in df.videoID.unique():
        symlink(os.path.join(src, "data", f"{vid}.mp4"), os.path.join(video_dir, f"{vid}.mp4"))
    print(f"Video-MME: {len(df)} questions, {df.videoID.nunique()} videos")


def prepare_egoschema(src, out):
    df = pd.read_parquet(os.path.join(src, "Subset", "test-00000-of-00001.parquet"))
    video_dir = os.path.join(out, "video")
    os.makedirs(video_dir, exist_ok=True)
    questions, answers = [], {}
    for row in df.itertuples():
        q = {"q_uid": row.video_idx, "question": row.question}
        for i, option in enumerate(row.option):
            prefix = f"{chr(ord('A') + i)}. "
            assert option.startswith(prefix), option
            q[f"option {i}"] = option[len(prefix):]
        questions.append(q)
        answers[row.video_idx] = int(row.answer)
        symlink(os.path.join(src, "videos", f"{row.video_idx}.mp4"), os.path.join(video_dir, f"{row.video_idx}.mp4"))
    write_json(questions, os.path.join(out, "questions.json"))
    write_json(answers, os.path.join(out, "subset_answers.json"))
    print(f"EgoSchema subset: {len(questions)} questions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="/data/dlehddnjs245/datasets")
    parser.add_argument("--out", default=os.environ.get("INFINIPOT_DATA", "/data/dlehddnjs245/datasets/InfiniPot-V"))
    parser.add_argument("--datasets", nargs="+", default=["mlvu", "videomme", "egoschema"],
                        choices=["mlvu", "videomme", "egoschema"])
    args = parser.parse_args()

    if "mlvu" in args.datasets:
        # _get_dump_path keys on "/MLVU/video/", so the directory must be named MLVU.
        prepare_mlvu(os.path.join(args.src, "MLVU"), os.path.join(args.out, "MLVU"))
    if "videomme" in args.datasets:
        prepare_videomme(os.path.join(args.src, "Video-MME"), os.path.join(args.out, "videomme"))
    if "egoschema" in args.datasets:
        prepare_egoschema(os.path.join(args.src, "EgoSchema"), os.path.join(args.out, "egoschema"))


if __name__ == "__main__":
    main()
