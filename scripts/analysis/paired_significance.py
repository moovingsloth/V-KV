"""
Paired significance of Video-MME accuracy differences between runs (same 2700 questions, 900 videos x 3)

    python3 scripts/analysis/paired_significance.py [--root ROOT]

Reads every run's shards/shard_*_of_*/partial.jsonl and deduplicates by question_id, or (video_name, question) for runs
without it. Occurrences are ordered by (partial.jsonl mtime, line number) and the latest wins: a rerun shard rewrites or
appends to its partial.jsonl after the original, so its file is newer and its rows come later. Duplicates whose
predicted_answer or benchmark metadata differs are rejected. Checks n = 2700, 900 questions per duration,
3 questions per video, and that the integer correct
count equals round(fraction * n) from the run's accuracy.json (average_acc, short, medium, long), where fraction * n
must itself be an integer. Then for each pair X vs Y (diff = X - Y), overall and per short / medium / long: accuracies,
b (only X correct), c (only Y correct), exact two-sided McNemar p, its Holm-adjusted p (one family of the 7 pairs per
split), and a 95% video-clustered paired bootstrap CI of the difference (videos resampled with replacement with all
their questions, 10000 resamples, random.Random(0) per row).
Writes <root>/results/significance/paired_significance.{md,csv}. Standard library only.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import re

N_QUESTIONS = 2700
Q_PER_VIDEO = 3
N_BOOT = 10000
SEED = 0
SPLITS = ("overall", "short", "medium", "long")

ABL = ".claude/worktrees/abl-1014/results/ovu/Qwen2-VL-7B-Instruct/gen_vmme_int4_kivi_pool_b46_abl_"
CMP = ".claude/worktrees/videomme-paper-repro/results/ovu/Qwen2-VL-7B-Instruct/"
RUNS = {
    "abl_base": ABL + "base",
    "abl_tar": ABL + "tar",
    "abl_van": ABL + "van",
    "abl_uniform": ABL + "uniform",
    "cmp_int4_6kf": CMP + "cmp_int4_6kf",
    "cmp_int4_3kf": CMP + "cmp_int4_3kf",
    "cmp_fp16_nopool_6kf": CMP + "cmp_fp16_nopool_6kf",
    "cmp_fp16_nopool_3kf": CMP + "cmp_fp16_nopool_3kf",
    "cmp_fp16_nopool_eqtok": CMP + "cmp_fp16_nopool_eqtok",
    "cmp_int4_randextra_6kf": CMP + "cmp_int4_randextra_6kf",
}
PAIRS = [
    ("abl_base", "abl_tar"),
    ("abl_base", "abl_van"),
    ("abl_base", "abl_uniform"),
    ("cmp_int4_6kf", "cmp_fp16_nopool_6kf"),
    ("cmp_int4_3kf", "cmp_fp16_nopool_3kf"),
    ("cmp_int4_6kf", "cmp_fp16_nopool_eqtok"),
    ("cmp_int4_6kf", "cmp_int4_randextra_6kf"),
]


def job_ids(run_dir):
    """Slurm job id per shard, from logs/job-<id>-worker-*.out or logs/slurm-<id>*.out ("Shard k/N" line)"""
    jobs = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "*.out"))):
        m = re.match(r"(?:job-|slurm-)(\d+)", os.path.basename(path))
        if not m:
            continue
        with open(path, errors="replace") as f:
            shards = sorted(set(re.findall(r"^Shard (\d+)/\d+:", f.read(), re.M)), key=int)
        for s in shards or ["?"]:
            jobs.setdefault(m.group(1), set()).add(s)
    return ", ".join(f"{j} (shard {','.join(sorted(s))})" for j, s in sorted(jobs.items())) or "?"


def check_count(name, split, n_correct, n, fraction):
    """accuracy.json stores correct / n as a float; it must correspond to exactly n_correct"""
    scaled = fraction * n
    logged = round(scaled)
    if abs(scaled - logged) > 1e-6:
        raise ValueError(f"{name}: {split} accuracy.json {fraction!r} * n={n} = {scaled!r} is not an integer count")
    if logged != n_correct:
        raise ValueError(f"{name}: {split} correct = {n_correct}/{n}, accuracy.json implies {logged}/{n}")


def load_run(name, run_dir):
    # Oldest file first, so rows from a rerun shard (newer partial.jsonl) come later and win
    paths = sorted(glob.glob(os.path.join(run_dir, "shards", "shard_*_of_*", "partial.jsonl")),
                   key=lambda p: (os.path.getmtime(p), p))
    if not paths:
        raise FileNotFoundError(f"{name}: no partial.jsonl under {run_dir}")
    rows, n_lines = {}, 0
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    # cmp_* runs predate the question_id field; (video_name, question) is unique on Video-MME
                    qid = r.get("question_id")
                    q = ("id", str(qid)) if qid is not None and qid != "" else (
                        "text", r["video_name"], r["question"])
                    if q in rows:
                        fields = ("predicted_answer", "ground_truth", "duration", "video_name", "videoID")
                        if any(rows[q].get(k) != r.get(k) for k in fields):
                            raise ValueError(f"{name}: conflicting duplicate question {q!r}")
                    rows[q] = r  # latest (file mtime, line) wins
                    n_lines += 1
    if len(rows) != N_QUESTIONS:
        raise ValueError(f"{name}: {len(rows)} unique questions, expected {N_QUESTIONS}")
    conflicts = 0  # Conflicting rows fail validation above, before publishing a table.
    # Same rule as qwen_inference_ovu.py: is_correct = pred_answer == ground_truth (no normalization)
    correct = {q: r["predicted_answer"] == r["ground_truth"] for q, r in rows.items()}
    if any(correct[q] != bool(r["is_correct"]) for q, r in rows.items()):
        raise ValueError(f"{name}: is_correct disagrees with predicted_answer == ground_truth")
    duration = {q: r["duration"] for q, r in rows.items()}
    if set(duration.values()) != set(SPLITS[1:]):
        raise ValueError(f"{name}: durations {set(duration.values())}")
    for split in SPLITS[1:]:
        n_split = sum(d == split for d in duration.values())
        if n_split != N_QUESTIONS // 3:
            raise ValueError(f"{name}: {split} has {n_split} questions, expected {N_QUESTIONS // 3}")
    video = {q: r.get("videoID") or r["video_name"] for q, r in rows.items()}
    per_video = {}
    for q, v in video.items():
        per_video.setdefault(v, []).append(q)
    for v, qs in per_video.items():
        if len(qs) != Q_PER_VIDEO or len({duration[q] for q in qs}) != 1:
            raise ValueError(f"{name}: video {v} has {len(qs)} questions, durations {({duration[q] for q in qs})}")

    with open(os.path.join(run_dir, "accuracy.json")) as f:
        ref = json.load(f)  # fractions in [0, 1]: average_acc, short, medium, long
    acc = {}
    for split, key in zip(SPLITS, ("average_acc",) + SPLITS[1:]):
        qs = [q for q in correct if split == "overall" or duration[q] == split]
        k = sum(correct[q] for q in qs)
        check_count(name, split, k, len(qs), ref[key])
        acc[split] = 100 * k / len(qs)
    return {"name": name, "dir": run_dir, "jobs": job_ids(run_dir), "shard_files": len(paths),
            "lines": n_lines, "dups": n_lines - len(rows), "conflicts": conflicts, "correct": correct,
            "duration": duration, "video": video, "acc": acc, "ref_acc": 100 * ref["average_acc"]}


def mcnemar_p(b, c):
    """Exact two-sided McNemar test: min(1, 2 * P(Binom(b + c, 0.5) <= min(b, c)))"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    """Holm step-down adjusted p-values, in input order"""
    m = len(ps)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: ps[i])):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def percentile(sorted_values, q):
    """Linear interpolation, same as numpy.percentile's default"""
    pos = q / 100 * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def cluster_bootstrap_ci(clusters):
    """95% percentile CI (pp) of sum(d) / n over N_BOOT resamples of videos with replacement.
    clusters: per video (sum of d_i, number of questions), d_i = correct_X - correct_Y."""
    if not clusters or any(n <= 0 for _, n in clusters):
        raise ValueError("bootstrap requires nonempty video clusters with positive question counts")
    rng = random.Random(SEED)
    k = len(clusters)
    means = []
    for _ in range(N_BOOT):
        sample = rng.choices(clusters, k=k)
        means.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    means.sort()
    return 100 * percentile(means, 2.5), 100 * percentile(means, 97.5)


def compare(x, y):
    if x["correct"].keys() != y["correct"].keys():
        raise ValueError(f"{x['name']} / {y['name']}: different question sets")
    if x["duration"] != y["duration"] or x["video"] != y["video"]:
        raise ValueError(f"{x['name']} / {y['name']}: durations or videos disagree")
    rows = []
    for split in SPLITS:
        qs = sorted(q for q in x["correct"] if split == "overall" or x["duration"][q] == split)
        cx = [x["correct"][q] for q in qs]
        cy = [y["correct"][q] for q in qs]
        n = len(qs)
        b = sum(a and not o for a, o in zip(cx, cy))
        c = sum(o and not a for a, o in zip(cx, cy))
        per_video = {}
        for q, a, o in zip(qs, cx, cy):
            s, m = per_video.get(x["video"][q], (0, 0))
            per_video[x["video"][q]] = (s + int(a) - int(o), m + 1)
        lo, hi = cluster_bootstrap_ci([per_video[v] for v in sorted(per_video)])
        rows.append({"x": x["name"], "y": y["name"], "x_jobs": x["jobs"], "y_jobs": y["jobs"],
                     "x_dups": x["dups"], "x_conflicts": x["conflicts"],
                     "y_dups": y["dups"], "y_conflicts": y["conflicts"], "split": split,
                     "n": n, "n_videos": len(per_video), "acc_x": 100 * sum(cx) / n, "acc_y": 100 * sum(cy) / n,
                     "diff_pp": 100 * (b - c) / n, "b": b, "c": c, "mcnemar_p": mcnemar_p(b, c),
                     "holm_p": None, "ci_lo_pp": lo, "ci_hi_pp": hi})
    return rows


def fmt_p(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="/data/dlehddnjs245/projects/InfiniPot-V")
    args = parser.parse_args()

    runs = {name: load_run(name, os.path.join(args.root, rel)) for name, rel in RUNS.items()}
    results = [r for x, y in PAIRS for r in compare(runs[x], runs[y])]
    for split in SPLITS:  # one Holm family per split: the McNemar p-values of all pairs
        family = [r for r in results if r["split"] == split]
        for r, p in zip(family, holm([r["mcnemar_p"] for r in family])):
            r["holm_p"] = p

    out_dir = os.path.join(args.root, "results", "significance")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paired_significance.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        for r in results:
            writer.writerow({k: f"{v:.6g}" if k in ("mcnemar_p", "holm_p") else
                             f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})

    lines = [
        "# Paired significance, Video-MME (Qwen2-VL-7B-Instruct)",
        "",
        "diff = X − Y in pp. b = only X correct, c = only Y correct. Correct = `predicted_answer == ground_truth` "
        "(as in accuracy.json).",
        "",
        "- McNemar p: exact two-sided question-level McNemar test (binomial on b vs c), raw. "
        "This test does not account for dependence among questions of the same video; the CI below does.",
        f"- Holm p: Holm step-down correction of the McNemar p-values over the {len(PAIRS)} pairs, applied "
        f"separately to each split (overall, short, medium, long are four families of {len(PAIRS)} tests).",
        f"- 95% CI: video-clustered paired bootstrap percentile interval. Each resample draws the split's videos "
        f"with replacement (keyed by `videoID`, falling back to `video_name`) and keeps all {Q_PER_VIDEO} "
        f"questions of each drawn video; "
        f"{N_BOOT} resamples, Python `random.Random({SEED})` seeded per row.",
        "- Questions are keyed by `question_id`, or by `(video_name, question)` in cmp_* runs that lack it. Duplicate "
        "keys keep the occurrence from the newest partial.jsonl (file mtime; a rerun shard writes after the "
        "original), and the later line within one file. dup rows = identical rows dropped; conflicting predictions "
        "or benchmark metadata cause validation to fail before publishing.",
        "- Each run's integer correct count (overall and per split) equals `round(fraction × n)` from its "
        "accuracy.json exactly, and `fraction × n` is an integer to within 1e-6.",
        "",
        "## Runs",
        "",
        "| Run | Slurm jobs | shard files | rows | dup rows | conflicts | n | Acc (%) | accuracy.json (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs.values():
        lines.append(f"| {r['name']} | {r['jobs']} | {r['shard_files']} | {r['lines']} | {r['dups']} | "
                     f"{r['conflicts']} | {len(r['correct'])} | {r['acc']['overall']:.2f} | {r['ref_acc']:.2f} |")
    lines += ["", f"Run directories are under `{args.root}`: abl_* = `{ABL}*`, cmp_* = `{CMP}cmp_*`.", ""]
    for x, y in PAIRS:
        lines += [f"## {x} vs {y}", "",
                  "| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            if r["x"] == x and r["y"] == y:
                lines.append(f"| {r['split']} | {r['n']} | {r['n_videos']} | {r['acc_x']:.2f} | {r['acc_y']:.2f} | "
                             f"{r['diff_pp']:+.2f} | [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | "
                             f"{r['b']} | {r['c']} | {fmt_p(r['mcnemar_p'])} | {fmt_p(r['holm_p'])} |")
        lines.append("")
    md = "\n".join(lines)
    with open(os.path.join(out_dir, "paired_significance.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
