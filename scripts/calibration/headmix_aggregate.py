"""
Merge the stage-1 sensitivity shards (scripts/calibration/headmix_sensitivity.py) into one row per KV head

    python scripts/calibration/headmix_aggregate.py --sens_dir <OUT_DIR> [--vis_share data/headmix/vis_share_kvhead_1116.csv]

Reads <sens_dir>/shards/*.jsonl (and the shards' .json meta for the video list and model shape). Writes to
--out_dir (default <sens_dir>):
  sensitivity_long.csv   one row per (video, KV head): every metric of the variant with that head 2-bit
  sensitivity_table.csv  one row per KV head: layer, kv_head, flat_head (= layer * num_kv_heads + kv_head),
                         n_videos, <metric>_mean / <metric>_median over the videos, and the video attention share
                         columns of --vis_share (vis_share_mean and per slot), joined on (layer, kv_head), then
                         the same measured on the calibration videos in the stage-1 baseline pass (all-4-bit,
                         compressed cache; the baseline rows' video_attention, definitions in
                         headmix_sensitivity.py): cal_vis_share_mean / _min over the videos, cal_entropy_mean (over
                         the videos where it is defined), cal_entropy_n_defined, cal_n_videos, and per video
                         cal_vis_share_<video>, cal_entropy_<video> (empty = undefined); last the head's
                         variant runs' measured cost, mean over the videos: variant_prefill_s_mean,
                         variant_total_s_mean, variant_peak_mem_alloc_mean, variant_peak_mem_reserved_mean (bytes;
                         empty for rows of older code or CPU runs)
  sensitivity_table.json the same rows plus meta: inputs, --vis_share path and sha256, missing pairs, baseline
                         answer per video with the largest difference between the shards' copies of its option and
                         top-k probabilities, which videos have the calibration attention and how much the shards'
                         copies differ, and baseline_cost (prefill_s, total_s, peak memory of the baseline runs,
                         per video and overall)
All num_layers x num_kv_heads heads x all videos must be present: missing pairs are listed and the exit code is 1
(the tables are still written; --allow_missing exits 0).
Shards must be consistent, otherwise the exit code is 2 (EXIT_REJECTED), no table is written and this script's
earlier outputs in --out_dir are removed: every shard has a meta with an intact experiment fingerprint
(headmix_sensitivity.py), every row carries its shard's fingerprint, and all shards share one experiment (settings,
code, OSCAR rotations, videos and questions; only the head range differs), and every shard's copy of a video's
baseline (each task recomputes it; its variants are measured against it) has the same answer letter and option
probabilities and full-vocabulary top-10 probabilities within --baseline_tol (1e-3, max absolute difference to the
first shard's copy; for a token in only one top-10 list, the lower bound p - the other list's smallest p).
A shard whose last record is incomplete (task killed during an append) is read without it, with a warning; the file
is not modified here (the resuming task repairs it). An invalid record elsewhere is an error.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import statistics
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DEFAULT_VIS_SHARE = os.path.join(ROOT, "data", "headmix", "vis_share_kvhead_1116.csv")
METRICS = ("attn_out_mse", "attn_out_rel", "attn_head_mse", "last_hidden_mse", "kl_full", "kl_options",
           "argmax_changed", "answer_changed", "kept_tokens_head", "kept_tokens_base", "kv_bytes", "kv_bytes_base")
LONG_FIELDS = ("video", "task_type", "question_id", "flat_head", "layer", "kv_head") + METRICS + (
    "kept_tokens_layer_others_mean", "answer_base", "answer_var", "argmax_base", "argmax_var", "prefill_s",
    "total_s", "peak_mem_alloc_bytes", "peak_mem_reserved_bytes", "cal_vis_share", "cal_entropy")
# Measured cost of a stage-1 run (headmix_sensitivity._run_config); absent in rows of older code -> None
COST_FIELDS = ("prefill_s", "total_s", "peak_mem_alloc_bytes", "peak_mem_reserved_bytes")
COST_COLUMNS = {"prefill_s": "variant_prefill_s_mean", "total_s": "variant_total_s_mean",
                "peak_mem_alloc_bytes": "variant_peak_mem_alloc_mean",
                "peak_mem_reserved_bytes": "variant_peak_mem_reserved_mean"}
ATTN_DEFINITION = ("stage-1 baseline (all 4-bit KIVI g64, compressed cache), question tokens = every token after the "
                   "video; non-causal softmax over the whole cache, mean over the question tokens, float16 per key "
                   "(as attn.npz query_mean of the 11/16 dump); video share = sum over video tokens; entropy = "
                   "entropy (bits) of the per-frame video weight / video share, / log2(frames); KV head = mean of "
                   "its query heads, undefined if any is")


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def canonical_sha256(obj) -> str:
    """sha256 of a JSON value with sorted keys and no whitespace (stage-1 experiment fingerprints)"""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def read_jsonl(path: str, repair: bool = False) -> list:
    """
    Rows of a stage-1 shard jsonl. A last line that is not valid JSON is the record a killed task was appending: it
    is dropped with a warning, and with `repair` the file is rewritten (atomically) without it and with a final
    newline, so the next append starts a new line. An invalid line anywhere else is corruption: ValueError.
    """
    with open(path) as f:
        lines = f.read().split("\n")
    ends_with_newline = lines[-1] == ""
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    rows, keep, dropped = [], [], None
    for i in nonempty:
        try:
            rows.append(json.loads(lines[i]))
            keep.append(lines[i])
        except json.JSONDecodeError as e:
            if i != nonempty[-1]:
                raise ValueError(f"{path} line {i + 1}: corrupt JSON record (not the last line): {e}") from None
            dropped = lines[i]
    if dropped is not None:
        print(f"WARNING: {path}: dropped an incomplete last record ({len(dropped)} characters, line "
              f"{nonempty[-1] + 1}){', file rewritten without it' if repair else ''}", file=sys.stderr, flush=True)
    if repair and (dropped is not None or (nonempty and not ends_with_newline)):
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write("".join(line + "\n" for line in keep))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return rows


def read_shards(sens_dir: str):
    """
    (variant rows deduplicated by (video, flat_head), baseline rows, shard metas, provenance errors). Provenance:
    every shard has a meta whose experiment fingerprint (headmix_sensitivity.open_shard) is intact, every row carries
    its shard's fingerprint, and all shards share one experiment (settings, code, rotations, videos; heads aside)
    """
    paths = sorted(glob.glob(os.path.join(sens_dir, "shards", "*.jsonl")))
    if not paths:
        sys.exit(f"No shard results under {sens_dir}/shards")
    variants, baselines, metas, errors = {}, [], [], []
    experiments = {}
    for path in paths:
        name = os.path.basename(path)
        meta_path = path[:-len(".jsonl")] + ".json"
        meta = None
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            metas.append(meta)
        fp = (meta or {}).get("fingerprint_sha256")
        if meta is None:
            errors.append(f"{name}: no {os.path.basename(meta_path)}, settings unknown")
        elif "fingerprint" not in meta or fp != canonical_sha256(meta["fingerprint"]):
            errors.append(f"{name}: meta without an intact experiment fingerprint (older headmix_sensitivity.py?)")
        else:
            experiments.setdefault(meta.get("experiment_sha256"), []).append(name)
        # Read only: an incomplete last record is skipped here (its pair counts as missing) but the shard is left
        # to the task that wrote it, which repairs it when it resumes
        foreign = 0
        for row in read_jsonl(path):
            row["_shard"] = name
            foreign += fp is not None and row.get("fingerprint") != fp
            if row.get("kind") == "variant":
                variants[(row["video"], int(row["flat_head"]))] = row
            elif row.get("kind") == "baseline":
                baselines.append(row)
        if foreign:
            errors.append(f"{name}: {foreign} rows with another fingerprint than its meta ({fp[:12]})")
    if len(experiments) > 1:
        errors.append("shards measured in different experiments (settings, code, rotations or videos): " +
                      "; ".join(f"{(sha or '?')[:12]}: {', '.join(names)}" for sha, names in experiments.items()))
    return variants, baselines, metas, errors


def read_vis_share(path: str) -> dict:
    """(layer, kv_head) -> {column: float} of the vis_share CSV"""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (int(row["layer"]), int(row["kv_head"]))
            out[key] = {k: float(v) if v not in ("", "nan") else None for k, v in row.items()
                        if k not in ("layer", "kv_head")}
    return out


def _num(v):
    return float(v) if isinstance(v, (bool, int, float)) and v is not None else None


def video_attention(baselines: list) -> tuple:
    """
    ({video: baseline video_attention} from the first baseline row of each video that has one, largest absolute
    difference between shards' copies of vis_share_kv / entropy_kv (None if a shard's copy is undefined where
    another's is not: inf))
    """
    out, diff = {}, 0.0
    for row in baselines:
        va = row.get("video_attention")
        if not va:
            continue
        if row["video"] not in out:
            out[row["video"]] = va
            continue
        ref = out[row["video"]]
        for key in ("vis_share_kv", "entropy_kv"):
            for a_row, b_row in zip(ref[key], va[key]):
                for a, b in zip(a_row, b_row):
                    diff = max(diff, float("inf") if (a is None) != (b is None) else abs(a - b) if a is not None
                               else 0.0)
    return out, diff


def topk_diff(a_ids: list, a_p: list, b_ids: list, b_p: list) -> float:
    """
    Largest |p_a - p_b| over the tokens of two top-k lists of the full-vocabulary distribution. A token in one list
    only is below the other list's smallest probability there: its difference is at least p - that smallest one,
    which is what is counted
    """
    a, b = dict(zip(a_ids, a_p)), dict(zip(b_ids, b_p))
    out = 0.0
    for t in set(a) | set(b):
        if t in a and t in b:
            out = max(out, abs(a[t] - b[t]))
        elif t in a:
            out = max(out, a[t] - min(b.values()))
        else:
            out = max(out, b[t] - min(a.values()))
    return out


def baseline_check(baselines: list, tol: float) -> tuple:
    """
    ({video: summary}, errors). Every shard recomputes each video's baseline (all 4-bit), and its variants are
    measured against it, so all copies must agree: the same answer letter, option probabilities and full-vocab
    top-k probabilities within tol (max absolute difference against the first shard's copy)
    """
    out, errors = {}, []
    for row in baselines:
        v = row["video"]
        if row.get("option_probs") is None or row.get("topk_ids") is None or row.get("topk_probs") is None:
            errors.append(f"{v}: {row['_shard']} no baseline distribution (option_probs / topk_*) recorded")
            continue
        if v not in out:
            out[v] = {"answer": row.get("answer"), "ground_truth": row.get("ground_truth"),
                      "task_type": row.get("task_type"), "shards": 1, "reference_shard": row["_shard"],
                      "option_probs": row["option_probs"], "max_option_prob_diff": 0.0, "max_topk_prob_diff": 0.0,
                      "_ref": row}
            continue
        e, ref = out[v], out[v]["_ref"]
        e["shards"] += 1
        where = f"{v}: {row['_shard']}"
        if row.get("answer") != ref.get("answer"):
            errors.append(f"{where} answer {row.get('answer')} != {ref.get('answer')} of {ref['_shard']}")
        if len(row["option_probs"]) != len(ref["option_probs"]):
            errors.append(f"{where} option probabilities differ: {len(row['option_probs'])} options, "
                          f"{len(ref['option_probs'])} in {ref['_shard']}")
        else:
            d = max(abs(a - b) for a, b in zip(row["option_probs"], ref["option_probs"]))
            e["max_option_prob_diff"] = max(e["max_option_prob_diff"], d)
            if d > tol:
                errors.append(f"{where} option probabilities differ from {ref['_shard']} by {d:.3g} > {tol:g}: "
                              f"{[round(x, 4) for x in row['option_probs']]} vs "
                              f"{[round(x, 4) for x in ref['option_probs']]}")
        d = topk_diff(row["topk_ids"], row["topk_probs"], ref["topk_ids"], ref["topk_probs"])
        e["max_topk_prob_diff"] = max(e["max_topk_prob_diff"], d)
        if d > tol:
            errors.append(f"{where} top-{len(ref['topk_ids'])} probabilities differ from {ref['_shard']} by "
                          f"{d:.3g} > {tol:g}")
    for e in out.values():
        del e["_ref"]
        e["consistent"] = True  # rejected otherwise
    return out, errors


def calibration_columns(attn: dict, videos: list, layer: int, kv_head: int) -> dict:
    """cal_* columns of one KV head from the videos' baseline video_attention"""
    shares, ents, out = [], [], {}
    for v in videos:
        va = attn.get(v)
        share = va["vis_share_kv"][layer][kv_head] if va else None
        ent = va["entropy_kv"][layer][kv_head] if va else None
        out[f"cal_vis_share_{v}"], out[f"cal_entropy_{v}"] = share, ent
        if va:
            shares.append(share)
            if ent is not None:
                ents.append(ent)
    head = {"cal_vis_share_mean": sum(shares) / len(shares) if shares else None,
            "cal_vis_share_min": min(shares) if shares else None,
            "cal_entropy_mean": sum(ents) / len(ents) if ents else None,
            "cal_entropy_n_defined": len(ents), "cal_n_videos": len(shares)}
    return {**head, **out}


def _mean(vals: list):
    vals = [x for x in (_num(v) for v in vals) if x is not None]
    return sum(vals) / len(vals) if vals else None


def baseline_cost(baselines: list, videos: list) -> dict:
    """Means of the baseline runs' COST_FIELDS: per video over the shards' copies, and over all copies"""
    return {"per_video": {v: {f: _mean([r.get(f) for r in baselines if r["video"] == v]) for f in COST_FIELDS}
                          for v in videos},
            "mean": {f: _mean([r.get(f) for r in baselines]) for f in COST_FIELDS},
            "n_runs": len(baselines)}


def aggregate(variants: dict, baselines: list, metas: list, vis_share: dict, num_layers: int, num_kv_heads: int):
    """(table rows, long rows, missing pairs, videos, video attention meta)"""
    videos = []
    for meta in metas:
        for v in meta.get("videos", []):
            if v not in videos:
                videos.append(v)
    for video, _ in variants:
        if video not in videos:
            videos.append(video)
    n_heads = num_layers * num_kv_heads
    missing = [(v, h) for v in videos for h in range(n_heads) if (v, h) not in variants]
    attn, attn_diff = video_attention(baselines)
    long_rows = []
    for key in sorted(variants, key=lambda k: (k[1], k[0])):
        row = {k: variants[key].get(k) for k in LONG_FIELDS}
        va = attn.get(key[0])
        layer, kv_head = divmod(key[1], num_kv_heads)
        row["cal_vis_share"] = va["vis_share_kv"][layer][kv_head] if va else None
        row["cal_entropy"] = va["entropy_kv"][layer][kv_head] if va else None
        long_rows.append(row)
    table = []
    for flat in range(n_heads):
        layer, kv_head = divmod(flat, num_kv_heads)
        rows = [variants[(v, flat)] for v in videos if (v, flat) in variants]
        out = {"layer": layer, "kv_head": kv_head, "flat_head": flat, "n_videos": len(rows)}
        for m in METRICS:
            vals = [_num(r.get(m)) for r in rows]
            vals = [x for x in vals if x is not None]
            out[f"{m}_mean"] = sum(vals) / len(vals) if vals else None
            out[f"{m}_median"] = statistics.median(vals) if vals else None
        out.update(vis_share.get((layer, kv_head), {}))
        out.update(calibration_columns(attn, videos, layer, kv_head))
        out.update({col: _mean([r.get(f) for r in rows]) for f, col in COST_COLUMNS.items()})
        table.append(out)
    attn_meta = {"definition": ATTN_DEFINITION, "videos_with": [v for v in videos if v in attn],
                 "videos_missing": [v for v in videos if v not in attn], "max_shard_difference": attn_diff,
                 "frames": {v: attn[v]["frames"] for v in videos if v in attn},
                 "question_tokens": {v: attn[v].get("question_tokens") for v in videos if v in attn},
                 "n_undefined_kv": {v: attn[v]["n_undefined_kv"] for v in videos if v in attn}}
    return table, long_rows, missing, videos, attn_meta


def write_csv(path: str, rows: list, fields=None):
    fields = list(fields or (rows[0].keys() if rows else []))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# Shards' copies of a baseline are the same computation (bit-identical on the CPU, tested); 1e-3 leaves room for
# GPU kernel nondeterminism and is far below a material difference such as (0.9, 0.1) vs (0.6, 0.4)
BASELINE_TOL = 1e-3
OUTPUTS = ("sensitivity_table.csv", "sensitivity_table.json", "sensitivity_long.csv")
EXIT_REJECTED = 2  # inconsistent shards: no table written (exit 1 = pairs missing, tables written)


def reject(out_dir: str, errors: list) -> int:
    """No table from inconsistent shards: print why, remove this script's earlier outputs so none is used"""
    for e in errors:
        print(f"REJECTED: {e}", file=sys.stderr)
    for name in OUTPUTS:
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            os.remove(path)
            print(f"removed the earlier {path}", file=sys.stderr)
    print(f"no sensitivity table written ({len(errors)} problems)", file=sys.stderr)
    return EXIT_REJECTED


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sens_dir", required=True, help="stage-1 output directory (holds shards/)")
    p.add_argument("--out_dir", default=None, help="default: --sens_dir")
    p.add_argument("--vis_share", default=DEFAULT_VIS_SHARE)
    p.add_argument("--num_layers", type=int, default=None, help="default: from the shard meta (28)")
    p.add_argument("--num_kv_heads", type=int, default=None, help="default: from the shard meta (4)")
    p.add_argument("--allow_missing", action="store_true")
    p.add_argument("--baseline_tol", type=float, default=BASELINE_TOL,
                   help="largest absolute difference of a baseline probability between shards (option letters and "
                        "full-vocab top-k), default %(default)g")
    args = p.parse_args(argv)
    out_dir = args.out_dir or args.sens_dir
    os.makedirs(out_dir, exist_ok=True)

    variants, baselines, metas, errors = read_shards(args.sens_dir)
    baseline, baseline_errors = baseline_check(baselines, args.baseline_tol)
    if errors or baseline_errors:
        return reject(out_dir, errors + baseline_errors)
    num_layers = args.num_layers or next((m["num_layers"] for m in metas if "num_layers" in m), 28)
    num_kv_heads = args.num_kv_heads or next((m["num_kv_heads"] for m in metas if "num_kv_heads" in m), 4)
    vis_share = read_vis_share(args.vis_share)
    table, long_rows, missing, videos, attn_meta = aggregate(variants, baselines, metas, vis_share,
                                                                       num_layers, num_kv_heads)
    write_csv(os.path.join(out_dir, "sensitivity_long.csv"), long_rows, LONG_FIELDS)
    write_csv(os.path.join(out_dir, "sensitivity_table.csv"), table)
    meta = {
        "sens_dir": os.path.abspath(args.sens_dir),
        "shards": sorted({r["_shard"] for r in variants.values()}),
        "num_layers": num_layers, "num_kv_heads": num_kv_heads, "videos": videos,
        "expected_pairs": num_layers * num_kv_heads * len(videos), "found_pairs": len(variants),
        "missing_pairs": [{"video": v, "flat_head": h} for v, h in missing],
        "vis_share_path": os.path.abspath(args.vis_share), "vis_share_sha256": sha256(args.vis_share),
        "vis_share_note": "per-KV-head video attention share, 11/16 full-KV dump of Qwen2-VL-7B on 4 videos "
                          "(mean of the 7 query heads of each KV head of attn.npz query_mean)",
        "baseline": baseline,
        "baseline_consistent": True,  # checked above: shards within baseline_tolerance
        "baseline_tolerance": args.baseline_tol,
        "calibration_video_attention": attn_meta,
        "baseline_cost": baseline_cost(baselines, videos),
        "video_sources": sorted({m.get("video_source", "") for m in metas}),
        "git_commits": sorted({m.get("git", {}).get("commit", "") for m in metas}),
    }
    with open(os.path.join(out_dir, "sensitivity_table.json"), "w") as f:
        json.dump({"meta": meta, "rows": table}, f, indent=2)
    print(f"{len(variants)}/{meta['expected_pairs']} (video, head) pairs, {len(videos)} videos -> "
          f"{os.path.join(out_dir, 'sensitivity_table.csv')}")
    if attn_meta["videos_missing"]:
        print("WARNING: no baseline video attention (cal_* columns empty) for: " +
              ", ".join(attn_meta["videos_missing"]))
    if missing:
        print(f"MISSING {len(missing)} pairs: " + ", ".join(f"{v}/{h}" for v, h in missing[:20]) +
              (" ..." if len(missing) > 20 else ""))
        if not args.allow_missing:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
