"""
Bit assignments for head-wise mixed precision from the stage-1 sensitivity table

    python scripts/headmix_assign.py --table <sens_dir>/sensitivity_table.csv --out_dir <assign_dir>

Writes six --head_bits files and assign_summary.csv:
  headmix_top{25,50,75}.json   the most sensitive 25 / 50 / 75 % of the KV heads (28 / 56 / 84 of 112) 4-bit, the
                               rest 2-bit. Sensitivity: --metric (default kl_full_mean, the mean answer-logit KL over
                               the videos), ties broken by --tiebreak (default attn_out_mse_mean), then by flat index
  headmix_rand{25,50,75}.json  the same counts chosen uniformly at random: rng = numpy.random.default_rng(--seed,
                               default 0), then rng.choice(num_heads, n, replace=False) for 25, 50, 75 % in that
                               order. One generator, three draws: the three sets are independent (not nested)
Each file: head_bits [layers][kv heads], avg_kv_bits, n_heads_4bit, n_heads_2bit, ratio, rule, heads_4bit (flat
indices = layer * num_kv_heads + kv_head), metric / tiebreak or seed, source table path and sha256.

    python scripts/headmix_assign.py --rule entropy --ratio 0.25 --table <...>/sensitivity_table.csv --out_dir <...>

Entropy rule (from the calibration-video columns cal_* of headmix_aggregate.py, measured in the stage-1 baseline):
candidates = KV heads whose video attention share is >= --vis_share_min (0.20) on every calibration video
(--vis_share_rule all, the default; "mean": the mean over the videos instead) and whose normalized temporal entropy is
defined on every video; ranked by the mean entropy over the videos, descending (ties: flat index ascending). The
first round(ratio x heads) candidates (28 of 112 at 0.25) are the selected heads: 4-bit, the rest 2-bit
(--selected_bits 2: the selected heads 2-bit, i.e. more tokens, the rest 4-bit). The random control is
headmix_rand<pct>.json of the default rule (same count, seed 0). Writes headmix_<name>.json and <name>_report.json,
name = entropy<pct> (entropy<pct>_sel2bit with --selected_bits 2); the report lists candidates and exclusions and,
with status "ok", the rule settings, source table sha256 and the assignment's sha256. An earlier headmix_<name>.json
is first renamed to .stale, so a run that does not succeed leaves none: with fewer candidates than needed nothing is
padded, only the report is written (status "shortfall") and the exit code is 3 (EXIT_SHORTFALL); any failure (e.g. a
table without the calibration columns for all --num_videos videos: exit 1) writes a report with status "error".

    python scripts/headmix_assign.py --check_report <dir>/entropy25_report.json \
        --assignment <dir>/headmix_entropy25.json

exits 0 if the assignment may be used (status ok, same file sha256, rule settings and source table), else 1 with the
reason; scripts/submit_headmix_eval.sh runs it before the entropy25 wave.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

RATIOS = (0.25, 0.5, 0.75)
EXIT_SHORTFALL = 3  # --rule entropy: fewer candidates than heads needed (report written, no assignment)


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_table(path: str):
    """(rows sorted by flat_head, num_layers, num_kv_heads)"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows")
    for r in rows:
        r["layer"], r["kv_head"], r["flat_head"] = int(r["layer"]), int(r["kv_head"]), int(r["flat_head"])
    rows.sort(key=lambda r: r["flat_head"])
    num_layers = max(r["layer"] for r in rows) + 1
    num_kv_heads = max(r["kv_head"] for r in rows) + 1
    if [r["flat_head"] for r in rows] != list(range(num_layers * num_kv_heads)):
        sys.exit(f"{path}: expected flat heads 0..{num_layers * num_kv_heads - 1} once each")
    for r in rows:
        if r["flat_head"] != r["layer"] * num_kv_heads + r["kv_head"]:
            sys.exit(f"{path}: flat_head {r['flat_head']} != layer * {num_kv_heads} + kv_head")
    return rows, num_layers, num_kv_heads


def _value(row: dict, column: str) -> float:
    if column not in row:
        sys.exit(f"sensitivity table has no column {column}")
    v = row[column]
    if v in ("", "None", "nan"):
        sys.exit(f"head {row['flat_head']}: no {column} value (missing stage-1 pairs?)")
    return float(v)


def rank_heads(rows: list, metric: str, tiebreak: str) -> list:
    """Flat heads, most sensitive first: metric descending, then tiebreak descending, then flat index ascending"""
    return [r["flat_head"] for r in sorted(rows, key=lambda r: (-_value(r, metric), -_value(r, tiebreak),
                                                                r["flat_head"]))]


def bits_matrix(heads_4bit, num_layers: int, num_kv_heads: int) -> list:
    bits = np.full((num_layers, num_kv_heads), 2, dtype=np.int64)
    for h in heads_4bit:
        bits[h // num_kv_heads, h % num_kv_heads] = 4
    return bits.tolist()


def assignments(rows: list, num_layers: int, num_kv_heads: int, metric: str, tiebreak: str, seed: int) -> dict:
    """name -> assignment dict (without the source fields)"""
    n = num_layers * num_kv_heads
    order = rank_heads(rows, metric, tiebreak)
    rng = np.random.default_rng(seed)
    out = {}
    for ratio in RATIOS:
        k = round(n * ratio)
        pct = round(ratio * 100)
        top = sorted(order[:k])
        out[f"top{pct}"] = {"rule": "top", "metric": metric, "tiebreak": tiebreak, "heads_4bit": top}
    for ratio in RATIOS:  # one generator, drawn in this order
        k = round(n * ratio)
        pct = round(ratio * 100)
        pick = sorted(int(h) for h in rng.choice(n, size=k, replace=False))
        out[f"rand{pct}"] = {"rule": "random", "seed": seed, "draw": f"default_rng({seed}).choice({n}, {k}, "
                             f"replace=False), draw {RATIOS.index(ratio) + 1} of 3", "heads_4bit": pick}
    for name, a in out.items():
        a["ratio"] = len(a["heads_4bit"]) / n
        a["head_bits"] = bits_matrix(a["heads_4bit"], num_layers, num_kv_heads)
        a["n_heads_4bit"] = len(a["heads_4bit"])
        a["n_heads_2bit"] = n - a["n_heads_4bit"]
        a["avg_kv_bits"] = (4 * a["n_heads_4bit"] + 2 * a["n_heads_2bit"]) / n
        a["name"] = name
    return out


def _optional(row: dict, column: str):
    if column not in row:
        sys.exit(f"sensitivity table has no column {column} (aggregate a stage-1 run with video attention)")
    v = row[column]
    return None if v in ("", "None", "nan") else float(v)


def entropy_candidates(rows: list, vis_share_min: float, vis_share_rule: str, num_videos: int) -> tuple:
    """
    (candidates [{flat_head, layer, kv_head, cal_entropy_mean, cal_vis_share_min, cal_vis_share_mean}] ranked by
    mean entropy descending then flat index, exclusion counts)
    """
    share_col = {"all": "cal_vis_share_min", "mean": "cal_vis_share_mean"}[vis_share_rule]
    candidates, excluded = [], {"vis_share": 0, "entropy_undefined": 0}
    for r in rows:
        n = _optional(r, "cal_n_videos")
        if n is None or int(n) != num_videos:
            sys.exit(f"head {r['flat_head']}: calibration video attention on {0 if n is None else int(n)} of "
                     f"{num_videos} videos (stage-1 baseline rows without video_attention?)")
        share, n_def = _optional(r, share_col), int(_optional(r, "cal_entropy_n_defined"))
        if share < vis_share_min:
            excluded["vis_share"] += 1
        elif n_def != num_videos:
            excluded["entropy_undefined"] += 1
        else:
            candidates.append({"flat_head": r["flat_head"], "layer": r["layer"], "kv_head": r["kv_head"],
                               "cal_entropy_mean": _optional(r, "cal_entropy_mean"),
                               "cal_vis_share_min": _optional(r, "cal_vis_share_min"),
                               "cal_vis_share_mean": _optional(r, "cal_vis_share_mean")})
    candidates.sort(key=lambda c: (-c["cal_entropy_mean"], c["flat_head"]))
    return candidates, excluded


def write_json(path: str, obj: dict):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


# Fields that a successful report and its assignment must share (check_report)
REPORT_BINDING = ("rule", "ratio", "vis_share_min", "vis_share_rule", "selected_bits", "source_table_sha256")


def entropy_main(args) -> int:
    """
    --rule entropy. Before anything else an earlier headmix_<name>.json is renamed to .stale, so that only this run's
    result can be used: on success it writes the assignment and <name>_report.json with status "ok"; on a
    shortfall (EXIT_SHORTFALL) or any failure (re-raised) only the report, with status "shortfall" / "error"
    """
    pct = round(args.ratio * 100)
    name = f"entropy{pct}" + ("" if args.selected_bits == 4 else "_sel2bit")
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"headmix_{name}.json")
    report_path = os.path.join(args.out_dir, f"{name}_report.json")
    report = {"rule": "entropy", "name": name, "ratio": args.ratio, "vis_share_min": args.vis_share_min,
              "vis_share_rule": args.vis_share_rule, "num_videos": args.num_videos,
              "selected_bits": args.selected_bits, "source_table": os.path.abspath(args.table)}
    if os.path.exists(path):
        os.replace(path, path + ".stale")
        report["invalidated"] = path + ".stale"
        print(f"{name}: earlier {path} moved to {path}.stale")
    try:
        rows, num_layers, num_kv_heads = read_table(args.table)
        report["source_table_sha256"] = sha256(args.table)
        n = num_layers * num_kv_heads
        k = round(n * args.ratio)
        candidates, excluded = entropy_candidates(rows, args.vis_share_min, args.vis_share_rule, args.num_videos)
    except (Exception, SystemExit) as e:
        message = str(e.code) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
        write_json(report_path, {**report, "status": "error", "message": message})
        print(f"{name}: ERROR, no assignment -> {report_path}")
        raise
    report.update(needed=k, num_heads=n, n_candidates=len(candidates), excluded=excluded, candidates=candidates)
    if len(candidates) < k:
        report.update(status="shortfall", message=(
            f"only {len(candidates)} KV heads have video share >= {args.vis_share_min} "
            f"({'on every' if args.vis_share_rule == 'all' else 'mean over the'} {args.num_videos} calibration "
            f"videos) and a defined entropy on all of them; {k} needed for ratio {args.ratio}. Not padded: no "
            f"assignment written ({excluded['vis_share']} heads below the share, {excluded['entropy_undefined']} "
            f"with undefined entropy)"))
        write_json(report_path, report)
        print(f"{name}: SHORTFALL {report['message']} -> {report_path}")
        return EXIT_SHORTFALL
    selected = sorted(c["flat_head"] for c in candidates[:k])
    heads_4bit = selected if args.selected_bits == 4 else sorted(set(range(n)) - set(selected))
    a = {"name": name, "rule": "entropy", "ratio": args.ratio, "heads_selected": selected,
         "selected_bits": args.selected_bits, "heads_4bit": heads_4bit,
         "head_bits": bits_matrix(heads_4bit, num_layers, num_kv_heads), "n_heads_4bit": len(heads_4bit),
         "n_heads_2bit": n - len(heads_4bit), "vis_share_min": args.vis_share_min,
         "vis_share_rule": args.vis_share_rule, "random_control": f"headmix_rand{pct}.json",
         "source_table": report["source_table"], "source_table_sha256": report["source_table_sha256"]}
    a["avg_kv_bits"] = (4 * a["n_heads_4bit"] + 2 * a["n_heads_2bit"]) / n
    write_json(path, a)
    report.update(status="ok", assignment=path, assignment_sha256=sha256(path), heads_selected=selected)
    write_json(report_path, report)
    print(f"{name}: {len(candidates)} candidates, {k} selected ({args.selected_bits}-bit), avg "
          f"{a['avg_kv_bits']:.2f} bits -> {path}")
    return 0


def check_report(report_path: str, assignment_path: str) -> str:
    """
    Why the entropy-rule assignment must not be used ("" if it may): its report must say status "ok", name this
    file with its sha256, and agree with it on REPORT_BINDING (rule, ratio, share threshold / rule, selected bits,
    source table sha256)
    """
    if not os.path.exists(report_path):
        return f"no report {report_path}"
    try:
        with open(report_path) as f:
            report = json.load(f)
    except (OSError, ValueError) as e:
        return f"unreadable report {report_path}: {e}"
    if report.get("status") != "ok":
        return f"report {report_path} has status {report.get('status')}, no assignment is valid"
    if not os.path.exists(assignment_path):
        return f"no {assignment_path}"
    try:
        with open(assignment_path) as f:
            a = json.load(f)
    except (OSError, ValueError) as e:
        return f"unreadable assignment {assignment_path}: {e}"
    problems = []
    if os.path.basename(report.get("assignment", "")) != os.path.basename(assignment_path):
        problems.append(f"the report is about {report.get('assignment')}")
    if report.get("assignment_sha256") != sha256(assignment_path):
        problems.append("assignment_sha256 of the report != the file's")
    problems += [f"{k}: {a.get(k)!r} in the assignment, {report.get(k)!r} in the report" for k in REPORT_BINDING
                 if a.get(k) != report.get(k)]
    return "; ".join(problems)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", help="sensitivity_table.csv of scripts/headmix_aggregate.py (required)")
    p.add_argument("--out_dir", help="(required)")
    p.add_argument("--metric", default="kl_full_mean")
    p.add_argument("--tiebreak", default="attn_out_mse_mean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rule", default="sensitivity", choices=["sensitivity", "entropy"],
                   help="sensitivity: the six top / rand files (default); entropy: one file at --ratio")
    p.add_argument("--ratio", type=float, default=0.25, help="--rule entropy: fraction of the heads selected")
    p.add_argument("--vis_share_min", type=float, default=0.20)
    p.add_argument("--vis_share_rule", default="all", choices=["all", "mean"],
                   help="--rule entropy: share >= vis_share_min on every calibration video (all) or on their mean")
    p.add_argument("--num_videos", type=int, default=8, help="--rule entropy: calibration videos required")
    p.add_argument("--selected_bits", type=int, default=4, choices=[4, 2],
                   help="--rule entropy: bit width of the selected heads (the others get the other one)")
    p.add_argument("--check_report", metavar="REPORT",
                   help="only check that --assignment may be used: REPORT (<name>_report.json of --rule entropy) "
                        "has status ok and matches it; exit 0, or 1 with the reason")
    p.add_argument("--assignment", help="--check_report: the headmix_<name>.json to check")
    args = p.parse_args(argv)
    if args.check_report:
        if not args.assignment:
            p.error("--check_report needs --assignment")
        reason = check_report(args.check_report, args.assignment)
        if reason:
            print(reason)
            return 1
        return 0
    if not args.table or not args.out_dir:
        p.error("--table and --out_dir are required")
    if args.rule == "entropy":
        if not 0 < args.ratio < 1:
            p.error("--ratio must be in (0, 1)")
        return entropy_main(args)
    rows, num_layers, num_kv_heads = read_table(args.table)
    if any(math.isnan(_value(r, args.metric)) for r in rows):
        sys.exit(f"{args.table}: NaN in {args.metric}")
    os.makedirs(args.out_dir, exist_ok=True)
    source = {"source_table": os.path.abspath(args.table), "source_table_sha256": sha256(args.table)}
    summary = []
    for name, a in assignments(rows, num_layers, num_kv_heads, args.metric, args.tiebreak, args.seed).items():
        path = os.path.join(args.out_dir, f"headmix_{name}.json")
        with open(path, "w") as f:
            json.dump({**a, **source}, f, indent=1)
        summary.append({"name": name, "file": path, "rule": a["rule"], "ratio": a["ratio"],
                        "n_heads_4bit": a["n_heads_4bit"], "n_heads_2bit": a["n_heads_2bit"],
                        "avg_kv_bits": a["avg_kv_bits"], "metric": a.get("metric", ""),
                        "tiebreak": a.get("tiebreak", ""), "seed": a.get("seed", ""),
                        "heads_4bit": " ".join(map(str, a["heads_4bit"])), "file_sha256": sha256(path),
                        **source})
        print(f"{name}: {a['n_heads_4bit']} heads 4-bit, avg {a['avg_kv_bits']:.2f} bits -> {path}")
    with open(os.path.join(args.out_dir, "assign_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
