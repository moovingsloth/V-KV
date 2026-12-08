"""
Does an FP16 reference run (--dump_retained_tokens --dump_keep_steps) have a merged retained_tokens/<question_id>.npz
for every question a --force_keep_indices_from replay will ask for? (scripts/eval/submit_quantonly_eval.sh)

The replay raises FileNotFoundError for a question without a dump, which ends the shard's job; this check finds such
questions before submission. Questions come from the reference's merged results.json (or its shards' results.json /
partial.jsonl if it is not merged), filtered by --durations; --expect_per_split also checks how many there are
(Video-MME: 900 per duration), so a reference that skipped questions is caught too.

    python scripts/analysis/check_ref_coverage.py <ref run dir> --durations long,short [--expect_per_split 900]

Exit 0 if covered, 1 otherwise. Stdlib only.
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List


def reference_rows(run_dir: str) -> List[dict]:
    """Result rows of the reference: results.json, else every shard's results.json / partial.jsonl"""
    merged = os.path.join(run_dir, "results.json")
    if os.path.exists(merged):
        with open(merged) as f:
            return list(json.load(f)["results"])
    rows: List[dict] = []
    for shard in sorted(glob.glob(os.path.join(run_dir, "shards", "*"))):
        path = os.path.join(shard, "results.json")
        if os.path.exists(path):
            with open(path) as f:
                rows.extend(json.load(f)["results"])
        elif os.path.exists(os.path.join(shard, "partial.jsonl")):
            with open(os.path.join(shard, "partial.jsonl")) as f:
                rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def dump_dir(run_dir: str) -> str:
    """force_keep.reference_dir: <run_dir>/retained_tokens if it exists, else run_dir"""
    sub = os.path.join(run_dir, "retained_tokens")
    return sub if os.path.isdir(sub) else run_dir


def coverage(run_dir: str, durations: List[str]) -> Dict[str, dict]:
    """{duration: {"questions": n, "missing": [question ids without a dump]}}"""
    rows = reference_rows(run_dir)
    dumps = dump_dir(run_dir)
    out: Dict[str, dict] = {}
    for duration in durations:
        ids = [str(r.get("question_id")) for r in rows if r.get("duration") == duration]
        missing = [q for q in ids if not os.path.exists(os.path.join(dumps, q.replace(os.sep, "_") + ".npz"))]
        out[duration] = {"questions": len(ids), "missing": missing}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("run_dir", help="Reference run directory (has retained_tokens/ and results.json)")
    parser.add_argument("--durations", default="long,short", help="Comma-separated Video-MME durations")
    parser.add_argument("--expect_per_split", type=int, default=0,
                        help="Questions each duration must have in the reference (Video-MME: 900; 0: no check)")
    args = parser.parse_args(argv)
    if not os.path.isdir(args.run_dir):
        print(f"check_ref_coverage: no directory {args.run_dir}", file=sys.stderr)
        return 1
    durations = [d for d in args.durations.split(",") if d]
    ok = True
    for duration, c in coverage(args.run_dir, durations).items():
        print(f"{duration}: {c['questions']} reference questions, {len(c['missing'])} without a retained_tokens dump"
              + (f" (e.g. {', '.join(c['missing'][:5])})" if c["missing"] else ""))
        if c["missing"] or c["questions"] == 0:
            ok = False
        if args.expect_per_split and c["questions"] != args.expect_per_split:
            print(f"{duration}: expected {args.expect_per_split} questions", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
