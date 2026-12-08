"""
Bit assignments for head-wise mixed precision from the stage-1 sensitivity table

    python scripts/calibration/headmix_assign.py --table <sens_dir>/sensitivity_table.csv --out_dir <assign_dir>

Writes six --head_bits files and assign_summary.csv:
  headmix_top{25,50,75}.json   the most sensitive 25 / 50 / 75 % of the KV heads (28 / 56 / 84 of 112) 4-bit, the
                               rest 2-bit. Sensitivity: --metric (default kl_full_mean, the mean answer-logit KL over
                               the videos), ties broken by --tiebreak (default attn_out_mse_mean), then by flat index
  headmix_rand{25,50,75}.json  the same counts chosen uniformly at random: rng = numpy.random.default_rng(--seed,
                               default 0), then rng.choice(num_heads, n, replace=False) for 25, 50, 75 % in that
                               order. One generator, three draws: the three sets are independent (not nested)
Each file: head_bits [layers][kv heads], avg_kv_bits, n_heads_4bit, n_heads_2bit, ratio, rule, heads_4bit (flat
indices = layer * num_kv_heads + kv_head), metric / tiebreak and the source table path and sha256 (top), or seed and
draw (rand: no table field, the draw does not depend on the table). A rand file that already exists is not rewritten
(queued eval jobs may read it): it is kept if it has the same heads, otherwise the script exits before writing
anything.

    python scripts/calibration/headmix_assign.py --rule random --out_dir <assign_dir> [--seed 0]

Writes only headmix_rand{25,50,75}.json, byte-identical to the files of the default rule with the same seed (one
function writes both), for a 28 x 4 model (--num_layers / --num_kv_heads). Needs no stage-1 table, so the random
controls can be evaluated before stage 1 has finished.

    python scripts/calibration/headmix_assign.py --rule entropy --ratio 0.25 --table <...>/sensitivity_table.csv --out_dir <...>

Entropy rule "entropy_nofilter" (from the calibration-video columns cal_* of headmix_aggregate.py, measured in the
stage-1 baseline on the --num_videos (8) calibration videos): ALL KV heads, no video share filter, ranked by
cal_entropy_mean (normalized temporal entropy, mean over the calibration videos where it is defined) descending, ties
by flat index ascending; heads whose entropy is undefined on every video rank last (by flat index), so they are
selected only if fewer than round(ratio x heads) heads have an entropy (counted in the report and warned about). The
first round(ratio x heads) heads (28 of 112 at 0.25) are the selected heads: 4-bit, the rest 2-bit (--selected_bits 2:
the selected heads 2-bit, i.e. more tokens, the rest 4-bit). The random control is headmix_rand<pct>.json of the
default rule (same count, seed 0). Writes, name = entropy<pct> (entropy<pct>_sel2bit with --selected_bits 2):
  headmix_<name>.json   the assignment, the same format as the other --head_bits files
  <name>_heads.csv      the selected heads in rank order: rank, flat_head, layer, kv_head, cal_entropy_mean,
                        cal_entropy_n_defined, cal_vis_share_mean
  <name>_report.json    status "ok", rule, ratio, selected_bits, num_videos, source table sha256, the assignment's
                        sha256, the selected heads (layer, kv_head, flat, cal_entropy_mean, n_defined) and counts
An earlier headmix_<name>.json / <name>_heads.csv is first renamed to .stale, so a run that does not succeed leaves
none; a failure (e.g. a table without the calibration columns, or with them for fewer than --num_videos videos: exit
1) writes the report with status "error". There is no shortfall any more (old reports may still say "shortfall").

    python scripts/calibration/headmix_assign.py --check_report <dir>/entropy25_report.json \
        --assignment <dir>/headmix_entropy25.json

exits 0 if the assignment may be used (status ok, same file sha256, rule settings and source table), else 1 with the
reason; scripts/eval/submit_headmix_eval.sh runs it before the entropy25 wave.

    python scripts/calibration/headmix_assign.py --rule longdist --dist_table data/headmix/avg_attn_dist_qheads_20261117.csv \
        --out_dir <assign_dir>

Long-distance rule "longdist" (Dongwon 11/18 11:00: protect the heads with long attention distance at the same
budget): the table of scripts/calibration/headmix_dist_table.py (per layer x query head average attention distance, dist_mean =
mean over the 4 videos of 11/17) is grouped per KV head (mean of dist_mean over the query heads sharing it,
q_head // 7 for Qwen2-VL-7B), the 112 KV heads ranked by it descending (ties: flat index ascending), and the first
round(ratio x 112) = 28 / 56 / 84 heads 4-bit (KIVI), the rest 2-bit (OSCAR), for 25 / 50 / 75 %: the budgets of
top / rand. Writes headmix_longdist{25,50,75}.json (same format; source_dist_table and its sha256),
longdist_rank.csv (all 112 KV heads in rank order with the per-video KV-head means and in_longdist<pct> flags) and
longdist_summary.json. Existing headmix_longdist<pct>.json files are never rewritten (queued eval jobs may read
them): kept if they select the same heads, otherwise the script exits before writing anything.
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


def _finish(a: dict, name: str, num_layers: int, num_kv_heads: int) -> dict:
    n = num_layers * num_kv_heads
    a["ratio"] = len(a["heads_4bit"]) / n
    a["head_bits"] = bits_matrix(a["heads_4bit"], num_layers, num_kv_heads)
    a["n_heads_4bit"] = len(a["heads_4bit"])
    a["n_heads_2bit"] = n - a["n_heads_4bit"]
    a["avg_kv_bits"] = (4 * a["n_heads_4bit"] + 2 * a["n_heads_2bit"]) / n
    a["name"] = name
    return a


def random_assignments(num_layers: int, num_kv_heads: int, seed: int) -> dict:
    """rand25 / rand50 / rand75: one default_rng(seed), drawn in RATIOS order. Independent of the sensitivity table"""
    n = num_layers * num_kv_heads
    rng = np.random.default_rng(seed)
    out = {}
    for i, ratio in enumerate(RATIOS):
        k = round(n * ratio)
        pick = sorted(int(h) for h in rng.choice(n, size=k, replace=False))
        a = {"rule": "random", "seed": seed, "draw": f"default_rng({seed}).choice({n}, {k}, replace=False), "
             f"draw {i + 1} of 3", "heads_4bit": pick}
        out[f"rand{round(ratio * 100)}"] = _finish(a, f"rand{round(ratio * 100)}", num_layers, num_kv_heads)
    return out


def assignments(rows: list, num_layers: int, num_kv_heads: int, metric: str, tiebreak: str, seed: int) -> dict:
    """name -> assignment dict (without the source fields): top25/50/75, then random_assignments"""
    n = num_layers * num_kv_heads
    order = rank_heads(rows, metric, tiebreak)
    out = {}
    for ratio in RATIOS:
        k = round(n * ratio)
        name = f"top{round(ratio * 100)}"
        a = {"rule": "top", "metric": metric, "tiebreak": tiebreak, "heads_4bit": sorted(order[:k])}
        out[name] = _finish(a, name, num_layers, num_kv_heads)
    out.update(random_assignments(num_layers, num_kv_heads, seed))
    return out


def write_random(out_dir: str, assigns: dict) -> dict:
    """
    Writes each rand assignment to <out_dir>/headmix_<name>.json (the same bytes from --rule random and --rule
    sensitivity: no table-dependent field). A file that already exists is never rewritten (queued eval jobs may read
    it): it is kept if it has the same heads (heads_4bit and head_bits), otherwise exits with the difference.
    Returns name -> "written" | "kept"
    """
    status = {}
    for name, a in assigns.items():
        path = os.path.join(out_dir, f"headmix_{name}.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    old = json.load(f)
            except (OSError, ValueError) as e:
                sys.exit(f"{path} exists but is unreadable ({e}); not overwritten")
            diff = [k for k in ("heads_4bit", "head_bits") if old.get(k) != a[k]]
            if diff:
                sys.exit(f"{path} exists with other {' / '.join(diff)} than seed {a['seed']} gives; not overwritten "
                         "(queued eval jobs may read it). Move it away or use the seed it was made with")
            status[name] = "kept"
        else:
            write_json(path, a)
            status[name] = "written"
        print(f"{name}: {a['n_heads_4bit']} heads 4-bit, avg {a['avg_kv_bits']:.2f} bits -> {path} ({status[name]})")
    return status


def _optional(row: dict, column: str):
    if column not in row:
        sys.exit(f"sensitivity table has no column {column} (aggregate a stage-1 run with video attention)")
    v = row[column]
    return None if v in ("", "None", "nan") else float(v)


def entropy_ranking(rows: list, num_videos: int) -> list:
    """
    Every KV head [{flat_head, layer, kv_head, cal_entropy_mean, cal_entropy_n_defined, cal_vis_share_mean}], ranked:
    heads with an entropy on at least one calibration video by cal_entropy_mean (mean over the videos where it is
    defined) descending, then flat index ascending; then the heads with no defined entropy, by flat index. No video
    share filter. Exits if a head lacks the calibration columns or has them for fewer than num_videos videos
    """
    ranked = []
    for r in rows:
        n = _optional(r, "cal_n_videos")
        if n is None or int(n) != num_videos:
            sys.exit(f"head {r['flat_head']}: calibration video attention on {0 if n is None else int(n)} of "
                     f"{num_videos} videos (stage-1 baseline rows without video_attention?)")
        n_def = _optional(r, "cal_entropy_n_defined")
        ent = _optional(r, "cal_entropy_mean")
        n_def = 0 if n_def is None else int(n_def)
        if (ent is None) != (n_def == 0):
            sys.exit(f"head {r['flat_head']}: cal_entropy_mean {ent} with cal_entropy_n_defined {n_def}")
        ranked.append({"flat_head": r["flat_head"], "layer": r["layer"], "kv_head": r["kv_head"],
                       "cal_entropy_mean": ent, "cal_entropy_n_defined": n_def,
                       "cal_vis_share_mean": _optional(r, "cal_vis_share_mean")})
    ranked.sort(key=lambda c: (c["cal_entropy_mean"] is None, -(c["cal_entropy_mean"] or 0.0), c["flat_head"]))
    return ranked


def write_json(path: str, obj: dict):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


HEADS_CSV_FIELDS = ("rank", "flat_head", "layer", "kv_head", "cal_entropy_mean", "cal_entropy_n_defined",
                    "cal_vis_share_mean")


def write_heads_csv(path: str, selected: list):
    """<name>_heads.csv: the selected heads in rank order (rank 1 = highest entropy)"""
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADS_CSV_FIELDS)
        for rank, c in enumerate(selected, 1):
            w.writerow([rank] + ["" if c[k] is None else c[k] for k in HEADS_CSV_FIELDS[1:]])
    os.replace(path + ".tmp", path)


# Fields that a successful report and its assignment must share (check_report)
REPORT_BINDING = ("rule", "ratio", "selected_bits", "num_videos", "source_table_sha256")
ENTROPY_RULE = "entropy_nofilter"


def entropy_main(args) -> int:
    """
    --rule entropy. Before anything else an earlier headmix_<name>.json (and <name>_heads.csv) is renamed to .stale,
    so that only this run's result can be used: on success it writes the assignment, <name>_heads.csv and
    <name>_report.json with status "ok"; on any failure (re-raised) only the report, with status "error"
    """
    pct = round(args.ratio * 100)
    name = f"entropy{pct}" + ("" if args.selected_bits == 4 else "_sel2bit")
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"headmix_{name}.json")
    heads_path = os.path.join(args.out_dir, f"{name}_heads.csv")
    report_path = os.path.join(args.out_dir, f"{name}_report.json")
    report = {"rule": ENTROPY_RULE, "name": name, "ratio": args.ratio, "num_videos": args.num_videos,
              "selected_bits": args.selected_bits, "source_table": os.path.abspath(args.table)}
    for old in (path, heads_path):
        if os.path.exists(old):
            os.replace(old, old + ".stale")
            report.setdefault("invalidated", []).append(old + ".stale")
            print(f"{name}: earlier {old} moved to {old}.stale")
    try:
        rows, num_layers, num_kv_heads = read_table(args.table)
        report["source_table_sha256"] = sha256(args.table)
        n = num_layers * num_kv_heads
        k = round(n * args.ratio)
        ranked = entropy_ranking(rows, args.num_videos)
    except (Exception, SystemExit) as e:
        message = str(e.code) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
        write_json(report_path, {**report, "status": "error", "message": message})
        print(f"{name}: ERROR, no assignment -> {report_path}")
        raise
    chosen = ranked[:k]
    selected = sorted(c["flat_head"] for c in chosen)
    heads_4bit = selected if args.selected_bits == 4 else sorted(set(range(n)) - set(selected))
    n_defined = sum(c["cal_entropy_mean"] is not None for c in ranked)
    counts = {"num_heads": n, "selected": k, "entropy_defined": n_defined, "entropy_undefined": n - n_defined,
              "entropy_defined_on_all_videos": sum(c["cal_entropy_n_defined"] == args.num_videos for c in ranked),
              "selected_without_entropy": sum(c["cal_entropy_mean"] is None for c in chosen)}
    a = {"name": name, "rule": ENTROPY_RULE, "ratio": args.ratio, "num_videos": args.num_videos,
         "heads_selected": selected, "selected_bits": args.selected_bits, "heads_4bit": heads_4bit,
         "head_bits": bits_matrix(heads_4bit, num_layers, num_kv_heads), "n_heads_4bit": len(heads_4bit),
         "n_heads_2bit": n - len(heads_4bit), "random_control": f"headmix_rand{pct}.json",
         "source_table": report["source_table"], "source_table_sha256": report["source_table_sha256"]}
    a["avg_kv_bits"] = (4 * a["n_heads_4bit"] + 2 * a["n_heads_2bit"]) / n
    write_json(path, a)
    write_heads_csv(heads_path, chosen)
    report.update(status="ok", assignment=path, assignment_sha256=sha256(path), heads_csv=heads_path,
                  heads_selected=selected, counts=counts,
                  selected=[{"rank": i, "layer": c["layer"], "kv_head": c["kv_head"], "flat_head": c["flat_head"],
                             "cal_entropy_mean": c["cal_entropy_mean"], "n_defined": c["cal_entropy_n_defined"]}
                            for i, c in enumerate(chosen, 1)])
    write_json(report_path, report)
    if counts["selected_without_entropy"]:
        print(f"{name}: WARNING only {n_defined} heads have a defined entropy; "
              f"{counts['selected_without_entropy']} selected without one (flat index order)")
    print(f"{name}: {k} of {n} heads selected by entropy ({args.selected_bits}-bit), avg "
          f"{a['avg_kv_bits']:.2f} bits -> {path}, {heads_path}")
    return 0


def check_report(report_path: str, assignment_path: str) -> str:
    """
    Why the entropy-rule assignment must not be used ("" if it may): its report must say status "ok", name this
    file with its sha256, and agree with it on REPORT_BINDING (rule, ratio, selected bits, number of calibration
    videos, source table sha256)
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


LONGDIST_RULE = "longdist"


def read_dist_table(path: str, num_kv_heads: int):
    """-> (kv-head means [layers, kv heads] of dist_mean, per-video kv-head means {video: [layers, kv heads]},
    query heads per KV head)"""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no rows")
    videos = [c[len("dist_"):] for c in rows[0] if c.startswith("dist_") and c != "dist_mean"]
    if "dist_mean" not in rows[0] or not videos:
        sys.exit(f"{path}: needs dist_<video> and dist_mean columns (scripts/calibration/headmix_dist_table.py)")
    num_layers = max(int(r["layer"]) for r in rows) + 1
    num_q = max(int(r["q_head"]) for r in rows) + 1
    if num_q % num_kv_heads:
        sys.exit(f"{path}: {num_q} query heads are not a multiple of {num_kv_heads} KV heads")
    group = num_q // num_kv_heads
    cols = ["dist_mean"] + [f"dist_{v}" for v in videos]
    q = {c: np.full((num_layers, num_q), np.nan) for c in cols}
    for r in rows:
        layer, h = int(r["layer"]), int(r["q_head"])
        if int(r["kv_head"]) != h // group:
            sys.exit(f"{path}: layer {layer} q_head {h} has kv_head {r['kv_head']}, expected {h // group}")
        for c in cols:
            q[c][layer, h] = float(r[c])
    if len(rows) != num_layers * num_q or any(np.isnan(a).any() for a in q.values()):
        sys.exit(f"{path}: expected every (layer, q_head) of {num_layers} x {num_q} exactly once")
    kv = {c: a.reshape(num_layers, num_kv_heads, group).mean(-1) for c, a in q.items()}
    return kv["dist_mean"], {v: kv[f"dist_{v}"] for v in videos}, group


def longdist_assignments(kv_mean, source: dict) -> tuple:
    """-> (name -> assignment, rank order of flat heads): longdist25/50/75 = the longest-distance KV heads 4-bit"""
    num_layers, num_kv_heads = kv_mean.shape
    n = num_layers * num_kv_heads
    flat = kv_mean.reshape(-1)
    order = sorted(range(n), key=lambda h: (-float(flat[h]), h))
    out = {}
    for ratio in RATIOS:
        k = round(n * ratio)
        name = f"longdist{round(ratio * 100)}"
        a = {"rule": LONGDIST_RULE, "metric": "kv_head_mean_avg_attn_dist", "heads_4bit": sorted(order[:k]), **source}
        out[name] = _finish(a, name, num_layers, num_kv_heads)
    return out, order


def longdist_main(args) -> int:
    kv_mean, per_video, group = read_dist_table(args.dist_table, args.num_kv_heads)
    if kv_mean.shape[0] != args.num_layers:
        sys.exit(f"{args.dist_table}: {kv_mean.shape[0]} layers, expected {args.num_layers}")
    source = {"source_dist_table": os.path.abspath(args.dist_table),
              "source_dist_table_sha256": sha256(args.dist_table), "videos": sorted(per_video),
              "q_heads_per_kv_head": group}
    assigns, order = longdist_assignments(kv_mean, source)
    os.makedirs(args.out_dir, exist_ok=True)
    # Existing files: keep if the same heads, else stop before writing anything
    todo = {}
    for name, a in assigns.items():
        path = os.path.join(args.out_dir, f"headmix_{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            if old.get("heads_4bit") != a["heads_4bit"] or old.get("head_bits") != a["head_bits"]:
                sys.exit(f"{path} exists with different heads (queued jobs may read it): not overwritten, "
                         "nothing written")
            print(f"{name}: kept {path}")
        else:
            todo[name] = (path, a)
    for name, (path, a) in todo.items():
        write_json(path, a)
        print(f"{name}: {a['n_heads_4bit']} heads 4-bit, avg {a['avg_kv_bits']:.2f} bits -> {path}")
    nk = kv_mean.shape[1]
    flat = kv_mean.reshape(-1)
    sets = {name: set(a["heads_4bit"]) for name, a in assigns.items()}
    videos = sorted(per_video)
    rank_path = os.path.join(args.out_dir, "longdist_rank.csv")
    with open(rank_path + ".tmp", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rank", "flat_head", "layer", "kv_head", "q_heads", "kv_dist_mean"]
                   + [f"kv_dist_{v}" for v in videos] + [f"in_{name}" for name in assigns])
        for i, h in enumerate(order):
            layer, kvh = divmod(h, nk)
            w.writerow([i + 1, h, layer, kvh, f"{kvh * group}-{kvh * group + group - 1}", f"{flat[h]:.4f}"]
                       + [f"{per_video[v][layer, kvh]:.4f}" for v in videos]
                       + [int(h in sets[name]) for name in assigns])
    os.replace(rank_path + ".tmp", rank_path)
    summary = {"rule": LONGDIST_RULE, **source, "rank_file": rank_path,
               "assignments": {name: {"file": os.path.join(args.out_dir, f"headmix_{name}.json"),
                                      "file_sha256": sha256(os.path.join(args.out_dir, f"headmix_{name}.json")),
                                      "n_heads_4bit": a["n_heads_4bit"], "avg_kv_bits": a["avg_kv_bits"],
                                      "heads_4bit_layer_kvhead": [[h // nk, h % nk] for h in a["heads_4bit"]],
                                      "n_4bit_per_layer": [int(sum(1 for h in a["heads_4bit"] if h // nk == L))
                                                           for L in range(kv_mean.shape[0])]}
                               for name, a in assigns.items()}}
    write_json(os.path.join(args.out_dir, "longdist_summary.json"), summary)
    print(f"rank -> {rank_path}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", help="sensitivity_table.csv of scripts/calibration/headmix_aggregate.py (required)")
    p.add_argument("--out_dir", help="(required)")
    p.add_argument("--metric", default="kl_full_mean")
    p.add_argument("--tiebreak", default="attn_out_mse_mean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rule", default="sensitivity", choices=["sensitivity", "entropy", "random", LONGDIST_RULE],
                   help="sensitivity: the six top / rand files (default); entropy: one file at --ratio; random: only "
                        "the three rand files, no table needed")
    p.add_argument("--dist_table", help="--rule longdist: CSV of scripts/calibration/headmix_dist_table.py")
    p.add_argument("--num_layers", type=int, default=28, help="--rule random: layers (Qwen2-VL-7B: 28)")
    p.add_argument("--num_kv_heads", type=int, default=4, help="--rule random: KV heads per layer (Qwen2-VL-7B: 4)")
    p.add_argument("--ratio", type=float, default=0.25, help="--rule entropy: fraction of the heads selected")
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
    if args.rule == LONGDIST_RULE:
        if not args.dist_table or not args.out_dir:
            p.error("--rule longdist needs --dist_table and --out_dir")
        return longdist_main(args)
    if args.rule == "random":
        if not args.out_dir:
            p.error("--rule random needs --out_dir")
        os.makedirs(args.out_dir, exist_ok=True)
        write_random(args.out_dir, random_assignments(args.num_layers, args.num_kv_heads, args.seed))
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
    assigns = assignments(rows, num_layers, num_kv_heads, args.metric, args.tiebreak, args.seed)
    rand = {name: a for name, a in assigns.items() if a["rule"] == "random"}
    write_random(args.out_dir, rand)  # first: a conflicting rand file stops the run before anything is written
    summary = []
    for name, a in assigns.items():
        path = os.path.join(args.out_dir, f"headmix_{name}.json")
        if name not in rand:
            write_json(path, {**a, **source})
            print(f"{name}: {a['n_heads_4bit']} heads 4-bit, avg {a['avg_kv_bits']:.2f} bits -> {path}")
        summary.append({"name": name, "file": path, "rule": a["rule"], "ratio": a["ratio"],
                        "n_heads_4bit": a["n_heads_4bit"], "n_heads_2bit": a["n_heads_2bit"],
                        "avg_kv_bits": a["avg_kv_bits"], "metric": a.get("metric", ""),
                        "tiebreak": a.get("tiebreak", ""), "seed": a.get("seed", ""),
                        "heads_4bit": " ".join(map(str, a["heads_4bit"])), "file_sha256": sha256(path),
                        **(source if name not in rand else dict.fromkeys(source, ""))})
    with open(os.path.join(args.out_dir, "assign_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    return 0

if __name__ == "__main__":
    sys.exit(main())
