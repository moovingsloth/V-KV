"""
Paired significance of Video-MME accuracy differences between runs (same 2700 questions)

    python3 scripts/paired_significance.py [--root ROOT] [--no-numpy]

Reads every run's shards/shard_*_of_*/partial.jsonl, deduplicates by question_id, or (video_name, question) for runs
without it (last occurrence wins), checks
n = 2700 and that accuracy matches the run's accuracy.json, then for each pair X vs Y (diff = X - Y), overall and per
short / medium / long: accuracies, b (only X correct), c (only Y correct), exact two-sided McNemar p, and a 95% paired
bootstrap CI of the difference (questions resampled jointly within the split, 10000 resamples, seed 0).
Writes <root>/results/significance/paired_significance.{md,csv}. Standard library only; numpy is used if importable.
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
ACC_TOL_PP = 0.05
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


def load_run(name, run_dir):
    paths = sorted(glob.glob(os.path.join(run_dir, "shards", "shard_*_of_*", "partial.jsonl")))
    assert paths, f"{name}: no partial.jsonl under {run_dir}"
    rows, n_lines = {}, 0
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    # cmp_* runs predate the question_id field; (video_name, question) is unique on Video-MME
                    rows[r.get("question_id") or (r["video_name"], r["question"])] = r  # last occurrence wins
                    n_lines += 1
    assert len(rows) == N_QUESTIONS, f"{name}: {len(rows)} unique questions, expected {N_QUESTIONS}"
    # Same rule as qwen_inference_ovu.py: is_correct = pred_answer == ground_truth (no normalization)
    correct = {q: r["predicted_answer"] == r["ground_truth"] for q, r in rows.items()}
    assert all(correct[q] == bool(r["is_correct"]) for q, r in rows.items()), f"{name}: is_correct disagrees"
    duration = {q: r["duration"] for q, r in rows.items()}
    assert set(duration.values()) == set(SPLITS[1:]), f"{name}: durations {set(duration.values())}"

    with open(os.path.join(run_dir, "accuracy.json")) as f:
        ref = json.load(f)  # fractions in [0, 1]: average_acc, short, medium, long
    acc = {"overall": 100 * sum(correct.values()) / len(correct)}
    for d in SPLITS[1:]:
        qs = [q for q in correct if duration[q] == d]
        acc[d] = 100 * sum(correct[q] for q in qs) / len(qs)
    for split, key in zip(SPLITS, ("average_acc",) + SPLITS[1:]):
        assert abs(acc[split] - 100 * ref[key]) <= ACC_TOL_PP, \
            f"{name}: {split} acc {acc[split]:.3f} vs accuracy.json {100 * ref[key]:.3f}"
    return {"name": name, "dir": run_dir, "jobs": job_ids(run_dir), "shard_files": len(paths),
            "lines": n_lines, "dups": n_lines - len(rows), "correct": correct, "duration": duration,
            "acc": acc, "ref_acc": 100 * ref["average_acc"]}


def mcnemar_p(b, c):
    """Exact two-sided McNemar test: min(1, 2 * P(Binom(b + c, 0.5) <= min(b, c)))"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def percentile(sorted_values, q):
    """Linear interpolation, same as numpy.percentile's default"""
    pos = q / 100 * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(d, np=None):
    """95% percentile CI (pp) of mean(d) over N_BOOT resamples of the questions, d_i = correct_X - correct_Y"""
    n = len(d)
    if np is not None:
        rng = np.random.default_rng(SEED)
        darr = np.asarray(d, dtype=np.int64)
        means = np.concatenate([darr[rng.integers(0, n, size=(1000, n))].mean(axis=1)
                                for _ in range(N_BOOT // 1000)])
        lo, hi = np.percentile(means, [2.5, 97.5])
        return 100 * float(lo), 100 * float(hi)
    rng = random.Random(SEED)
    population = range(n)
    means = sorted(sum(map(d.__getitem__, rng.choices(population, k=n))) / n for _ in range(N_BOOT))
    return 100 * percentile(means, 2.5), 100 * percentile(means, 97.5)


def compare(x, y, np=None):
    assert x["correct"].keys() == y["correct"].keys(), f"{x['name']} / {y['name']}: different question sets"
    assert x["duration"] == y["duration"], f"{x['name']} / {y['name']}: durations disagree"
    rows = []
    for split in SPLITS:
        qs = sorted(q for q in x["correct"] if split == "overall" or x["duration"][q] == split)
        cx = [x["correct"][q] for q in qs]
        cy = [y["correct"][q] for q in qs]
        n = len(qs)
        b = sum(a and not o for a, o in zip(cx, cy))
        c = sum(o and not a for a, o in zip(cx, cy))
        lo, hi = bootstrap_ci([int(a) - int(o) for a, o in zip(cx, cy)], np)
        rows.append({"x": x["name"], "y": y["name"], "x_jobs": x["jobs"], "y_jobs": y["jobs"], "split": split,
                     "n": n, "acc_x": 100 * sum(cx) / n, "acc_y": 100 * sum(cy) / n,
                     "diff_pp": 100 * (b - c) / n, "b": b, "c": c, "mcnemar_p": mcnemar_p(b, c),
                     "ci_lo_pp": lo, "ci_hi_pp": hi})
    return rows


def fmt_p(p):
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="/data/dlehddnjs245/projects/InfiniPot-V")
    parser.add_argument("--no-numpy", action="store_true", help="use the standard-library bootstrap")
    args = parser.parse_args()

    np = None
    if not args.no_numpy:
        try:
            import numpy as np
        except ImportError:
            pass
    backend = f"numpy {np.__version__} default_rng" if np is not None else "stdlib random.Random"

    runs = {name: load_run(name, os.path.join(args.root, rel)) for name, rel in RUNS.items()}
    results = [r for x, y in PAIRS for r in compare(runs[x], runs[y], np)]

    out_dir = os.path.join(args.root, "results", "significance")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "paired_significance.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        for r in results:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) and k != "mcnemar_p" else
                             f"{v:.6g}" if k == "mcnemar_p" else v for k, v in r.items()})

    lines = [
        "# Paired significance, Video-MME (Qwen2-VL-7B-Instruct)",
        "",
        f"diff = X − Y in pp. b = only X correct, c = only Y correct. p: exact two-sided McNemar "
        f"(binomial on b vs c). 95% CI: paired bootstrap, {N_BOOT} resamples of questions within the split, "
        f"seed {SEED} ({backend}). Correct = `predicted_answer == ground_truth` (as in accuracy.json). "
        f"Questions are keyed by `question_id`, or by `(video_name, question)` in cmp_* runs that lack it; "
        f"duplicates keep the last occurrence.",
        "",
        "## Runs",
        "",
        "| Run | Slurm jobs | shard files | rows | dup rows | n | Acc (%) | accuracy.json (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs.values():
        lines.append(f"| {r['name']} | {r['jobs']} | {r['shard_files']} | {r['lines']} | {r['dups']} | "
                     f"{len(r['correct'])} | {r['acc']['overall']:.2f} | {r['ref_acc']:.2f} |")
    lines += ["", f"Run directories are under `{args.root}`: abl_* = `{ABL}*`, cmp_* = `{CMP}cmp_*`.", ""]
    for x, y in PAIRS:
        lines += [f"## {x} vs {y}", "",
                  "| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            if r["x"] == x and r["y"] == y:
                lines.append(f"| {r['split']} | {r['n']} | {r['acc_x']:.2f} | {r['acc_y']:.2f} | "
                             f"{r['diff_pp']:+.2f} | [{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | "
                             f"{r['b']} | {r['c']} | {fmt_p(r['mcnemar_p'])} |")
        lines.append("")
    md = "\n".join(lines)
    with open(os.path.join(out_dir, "paired_significance.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
