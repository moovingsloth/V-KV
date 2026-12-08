"""
Tables of the equal-token quantization-only runs (scripts/eval/submit_quantonly_eval.sh, docs/quantonly.md)

Inputs: run directories (<...>/quantonly_<cond>_vmme<split>_6k_pool[_reason]_<sha>) or output directories holding
<model>/quantonly_* runs. A run's rows come from its merged results.json, else from its shards' results.json /
partial.jsonl (an unfinished run; the "source" column says which). Runs of one condition (one per split) are pooled.
--baseline name=<run dir or results.json> adds other runs (e.g. 121812 / 121813 / 121800), cut to the same splits.

1. --out (default <first input>/quantonly_summary.csv): one row per condition x split, plus "long_short" (both
   splits pooled): n, accuracy, latency (mean inference_time, s) and the same without attn_sparsity_time_s, mean
   prefill_time / decode_time, max / mean peak_mem_allocated_gib / peak_mem_reserved_gib, questions per GPU-hour
   (n / summed inference_time, also without the sparsity time), decode tok/s (summed decode_timed_tokens / summed
   decode_time_s, also without the sparsity time), means of retained_vision_tokens_per_head, fp16_tokens,
   quant_tokens_per_head, kv_bytes (MiB), gen_tokens, attn_sparsity_time_s, the force_keep_ok count, answer_mode,
   commit. Fields a run does not have are left blank.
2. --sparsity_out (default <first input>/quantonly_sparsity.csv): long format, one row per condition, split, video,
   question, decode step and layer: sparsity_head_mean from <run>/attn_sparsity/**/<question_id>.npz.
   --sparsity_per_head_out adds a file with one row per head (sparsity).

    python scripts/analysis/quantonly_summary.py <output_dir or run dirs...> [--baseline int4_121812=<run dir>] \
        [--splits long,short] [--sparsity_per_head_out per_head.csv]

stdlib + numpy only.
"""

import argparse
import contextlib
import csv
import glob
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Iterator, Optional, Tuple

import numpy as np

# mode: _reason, _reasonmin<N> (--min_new_tokens, c86fd3a and later) or _min<N>, then an optional _smoke
TAG_RE = re.compile(r"^quantonly_(?P<cond>.+?)_vmme(?P<split>long|short|medium)_6k_pool"
                    r"(?P<mode>_reason(?:min\d+)?|_min\d+)?(?P<smoke>_smoke)?_(?P<sha>[0-9a-f]+)$")
FIELDS = ["condition", "split", "n", "accuracy", "latency_s", "latency_excl_sparsity_s", "prefill_s", "decode_s",
          "peak_alloc_gib_max", "peak_alloc_gib_mean", "peak_reserved_gib_max", "peak_reserved_gib_mean",
          "questions_per_gpu_hour", "questions_per_gpu_hour_excl_sparsity", "decode_tok_per_s",
          "decode_tok_per_s_excl_sparsity", "retained_vision_tokens_per_head", "fp16_tokens", "quant_tokens_per_head",
          "kv_mib", "gen_tokens", "attn_sparsity_time_s", "force_keep_ok", "answer_mode", "commit", "source"]
SPARSITY_FIELDS = ["condition", "split", "video_name", "question_id", "decode_step", "layer", "sparsity_head_mean"]
MIB = 1024 ** 2


class Run:
    """One run directory (or results.json): its rows, config, condition and where they came from"""

    def __init__(self, path: str, condition: Optional[str] = None):
        self.dir = os.path.dirname(path) if path.endswith(".json") else path
        self.rows, self.config, self.source = load_rows(path)
        m = TAG_RE.match(os.path.basename(os.path.normpath(self.dir)))
        self.condition = condition or (m.group("cond") + (m.group("mode") or "") + (m.group("smoke") or "")
                                       if m else os.path.basename(self.dir))
        self.commit = (self.config.get("git_commit") or (m.group("sha") if m else None))


def load_rows(path: str) -> Tuple[List[dict], dict, str]:
    """(result rows, experiment_config, source) of a run directory or a results.json"""
    merged = path if path.endswith(".json") else os.path.join(path, "results.json")
    if os.path.exists(merged):
        with open(merged) as f:
            res = json.load(f)
        merged_config = dict(res.get("experiment_config", {}))
        commit = res.get("provenance", {}).get("git_commit")
        if commit and not merged_config.get("git_commit"):
            merged_config["git_commit"] = commit
        return list(res["results"]), merged_config, merged
    rows: List[dict] = []
    config: dict = {}
    sources = []
    for shard in sorted(glob.glob(os.path.join(path, "shards", "*"))):
        res_path, partial = os.path.join(shard, "results.json"), os.path.join(shard, "partial.jsonl")
        if os.path.exists(res_path):
            with open(res_path) as f:
                res = json.load(f)
            rows.extend(res["results"])
            config = config or dict(res.get("experiment_config", {}))
            sources.append(res_path)
        elif os.path.exists(partial):
            with open(partial) as f:
                rows.extend(json.loads(line) for line in f if line.strip())
            sources.append(partial)
    if not sources:
        raise FileNotFoundError(f"no results.json, shard results or partial.jsonl under {path}")
    return rows, config, f"shards({len(sources)}): {os.path.join(path, 'shards')}"


def find_runs(paths: Iterable[str]) -> List[str]:
    """Run directories among paths: a path with results.json or shards/ is a run, else its */quantonly_* runs"""
    runs = []
    for p in paths:
        if os.path.exists(os.path.join(p, "results.json")) or os.path.isdir(os.path.join(p, "shards")):
            runs.append(p)
        else:
            runs.extend(sorted(d for d in glob.glob(os.path.join(p, "*", "quantonly_*")) if os.path.isdir(d)))
    return runs


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _vals(rows: List[dict], key: str) -> List[float]:
    return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]


def summary_row(condition: str, split: str, rows: List[dict], config: dict, commit: Optional[str],
                source: str) -> dict:
    """One CSV row of `rows` (blank fields where no row has the value)"""
    sparse = [float(r.get("attn_sparsity_time_s") or 0.0) for r in rows]
    inf = [(float(r["inference_time"]), s) for r, s in zip(rows, sparse) if r.get("inference_time") is not None]
    tok = [(float(r["decode_timed_tokens"]), float(r["decode_time_s"]), s) for r, s in zip(rows, sparse)
           if r.get("decode_timed_tokens") is not None and r.get("decode_time_s")]
    pa, pr = _vals(rows, "peak_mem_allocated_gib"), _vals(rows, "peak_mem_reserved_gib")
    kv_mean = _mean(_vals(rows, "kv_bytes"))
    has_sparsity = any(r.get("attn_sparsity_time_s") is not None for r in rows)
    excl_inf = sum(t - s for t, s in inf)
    excl_dec = sum(t - s for _, t, s in tok)
    return {
        "condition": condition, "split": split, "n": len(rows),
        "accuracy": sum(bool(r.get("is_correct")) for r in rows) / len(rows) if rows else None,
        "latency_s": _mean([t for t, _ in inf]),
        "latency_excl_sparsity_s": _mean([t - s for t, s in inf]),
        "prefill_s": _mean(_vals(rows, "prefill_time")), "decode_s": _mean(_vals(rows, "decode_time")),
        "peak_alloc_gib_max": max(pa) if pa else None, "peak_alloc_gib_mean": _mean(pa),
        "peak_reserved_gib_max": max(pr) if pr else None, "peak_reserved_gib_mean": _mean(pr),
        "questions_per_gpu_hour": len(inf) * 3600 / sum(t for t, _ in inf) if inf else None,
        "questions_per_gpu_hour_excl_sparsity": len(inf) * 3600 / excl_inf if inf and excl_inf > 0 else None,
        "decode_tok_per_s": sum(n for n, _, _ in tok) / sum(t for _, t, _ in tok) if tok else None,
        "decode_tok_per_s_excl_sparsity": sum(n for n, _, _ in tok) / excl_dec if tok and excl_dec > 0 else None,
        "retained_vision_tokens_per_head": _mean(_vals(rows, "retained_vision_tokens_per_head")),
        "fp16_tokens": _mean(_vals(rows, "fp16_tokens")),
        "quant_tokens_per_head": _mean(_vals(rows, "quant_tokens_per_head")),
        "kv_mib": kv_mean / MIB if kv_mean is not None else None,
        "gen_tokens": _mean(_vals(rows, "gen_tokens")),
        "attn_sparsity_time_s": _mean(_vals(rows, "attn_sparsity_time_s")) if has_sparsity else None,
        "force_keep_ok": sum(r.get("force_keep_ok") is True for r in rows)
        if any("force_keep_ok" in r for r in rows) else None,
        "answer_mode": config.get("answer_mode", "letter"), "commit": commit, "source": source,
    }


def condition_rows(condition: str, runs: List[Run], splits: List[str]) -> List[dict]:
    """Rows per split of the pooled runs of one condition, then long_short (all splits pooled) if > 1 split"""
    by_split: Dict[str, List[dict]] = {s: [] for s in splits}
    for run in runs:
        for r in run.rows:
            if r.get("duration") in by_split:
                by_split[r["duration"]].append(r)
    config = runs[0].config
    commits = sorted({str(run.commit) for run in runs if run.commit})
    commit = "+".join(commits) or None
    source = ";".join(run.source for run in runs)
    out = [summary_row(condition, s, rs, config, commit, source) for s, rs in by_split.items() if rs]
    if len(splits) > 1 and sum(bool(rs) for rs in by_split.values()) > 1:
        pooled = [r for s in splits for r in by_split[s]]
        out.append(summary_row(condition, "_".join(splits), pooled, config, commit, source))
    return out


def sparsity_rows(condition: str, runs: List[Run], splits: List[str],
                  per_head: bool = False) -> Iterator[Tuple[dict, List[dict]]]:
    """Yield (long row of sparsity_head_mean, its per-head rows or []) for every attn_sparsity npz of the runs.

    A generator so millions of decode-step rows are written as they are read instead of held in memory
    (the buffered version reached >20 GiB RSS on 512-token reason answers and was killed on the login node)."""
    for run in runs:
        duration = {str(r.get("question_id")): r.get("duration") for r in run.rows}
        for path in sorted(glob.glob(os.path.join(run.dir, "attn_sparsity", "**", "*.npz"), recursive=True)):
            with np.load(path) as f:
                qid, video = str(f["question_id"]), str(f["video_name"])
                mean = np.asarray(f["sparsity_head_mean"], dtype=np.float64)
                full = np.asarray(f["sparsity"], dtype=np.float64) if per_head else None
            split = duration.get(qid)
            if split not in splits:
                continue
            for step in range(mean.shape[0]):
                for layer in range(mean.shape[1]):
                    row = {"condition": condition, "split": split, "video_name": video, "question_id": qid,
                           "decode_step": step, "layer": layer,
                           "sparsity_head_mean": round(float(mean[step, layer]), 6)}
                    heads: List[dict] = []
                    if full is not None:
                        heads = [{"condition": condition, "split": split, "video_name": video,
                                  "question_id": qid, "decode_step": step, "layer": layer,
                                  "head": head, "sparsity": round(float(full[step, layer, head]), 6)}
                                 for head in range(full.shape[2])]
                    yield row, heads


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.10g}"
    return "" if v is None else str(v)


def write_csv(path: str, fields: List[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in fields})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="Run directories or output directories with */quantonly_* runs")
    parser.add_argument("--baseline", action="append", default=[], metavar="NAME=PATH",
                        help="Extra run (directory or results.json) as condition NAME; repeatable")
    parser.add_argument("--splits", default="long,short", help="Comma-separated durations (default long,short)")
    parser.add_argument("--out", default=None, help="Summary CSV (default <first input>/quantonly_summary.csv)")
    parser.add_argument("--sparsity_out", default=None,
                        help="Sparsity CSV (default <first input>/quantonly_sparsity.csv)")
    parser.add_argument("--sparsity_per_head_out", default=None, help="Optional per-head sparsity CSV")
    args = parser.parse_args(argv)
    splits = [s for s in args.splits.split(",") if s]
    base = args.inputs[0] if os.path.isdir(args.inputs[0]) else os.path.dirname(args.inputs[0])
    out = args.out or os.path.join(base, "quantonly_summary.csv")
    sparsity_out = args.sparsity_out or os.path.join(base, "quantonly_sparsity.csv")

    groups: Dict[str, List[Run]] = {}
    for path in find_runs(args.inputs):
        run = Run(path)
        groups.setdefault(run.condition, []).append(run)
    for spec in args.baseline:
        if "=" not in spec:
            parser.error(f"--baseline needs NAME=PATH, got {spec}")
        name, path = spec.split("=", 1)
        groups.setdefault(name, []).append(Run(path, condition=name))
    if not groups:
        print("quantonly_summary: no runs found", file=sys.stderr)
        return 1

    rows: List[dict] = []
    for runs_condition, runs in groups.items():
        rows.extend(condition_rows(runs_condition, runs, splits))
    write_csv(out, FIELDS, rows)
    per_head = args.sparsity_per_head_out is not None
    n_sp = 0
    os.makedirs(os.path.dirname(os.path.abspath(sparsity_out)), exist_ok=True)
    with contextlib.ExitStack() as stack:
        sp_f = stack.enter_context(open(sparsity_out, "w", newline=""))
        sp_w = csv.DictWriter(sp_f, fieldnames=SPARSITY_FIELDS)
        sp_w.writeheader()
        head_fields = SPARSITY_FIELDS[:-1] + ["head", "sparsity"]
        head_w = None
        if per_head:
            os.makedirs(os.path.dirname(os.path.abspath(args.sparsity_per_head_out)), exist_ok=True)
            head_f = stack.enter_context(open(args.sparsity_per_head_out, "w", newline=""))
            head_w = csv.DictWriter(head_f, fieldnames=head_fields)
            head_w.writeheader()
        for condition, runs in groups.items():
            for row, heads in sparsity_rows(condition, runs, splits, per_head=per_head):
                sp_w.writerow({k: fmt(row.get(k)) for k in SPARSITY_FIELDS})
                n_sp += 1
                if head_w is not None:
                    for h in heads:
                        head_w.writerow({k: fmt(h.get(k)) for k in head_fields})
    sp_rows = range(n_sp)
    print(f"{len(rows)} summary rows -> {out}; {len(sp_rows)} sparsity rows -> {sparsity_out}")
    for r in rows:
        print("  ".join(f"{k}={fmt(r.get(k))}" for k in ("condition", "split", "n", "accuracy", "latency_s",
                                                          "latency_excl_sparsity_s", "force_keep_ok")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
