"""
Compare the predicted answers of two partial.jsonl files (e.g. a smoke rerun against its reference run)

    python scripts/analysis/compare_preds.py --new <new>/partial.jsonl --ref <ref>/partial.jsonl [--n 20]

Questions are matched by question_id, or by (video_name, question) for rows without one. --n N compares the first N
rows of each file only. Prints the number of questions compared, the number (and ids) whose predicted_answer
differs, the ids found in only one file, and the mean decode_tok_per_s of the new rows (rows without it skipped).
Exit code 1 if any predicted_answer differs, an id is in one file only, no question was compared or (with --n) fewer
than N were compared, else 0. Standard library only (no torch).
"""

import argparse
import json
import sys


def read_rows(path, n=None):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:n] if n else rows


def row_key(row):
    """question_id, else (video_name, question)"""
    if row.get("question_id") is not None:
        return ("id", str(row["question_id"]))
    return ("text", str(row.get("video_name")), row.get("question"))


def key_label(key):
    return key[1] if key[0] == "id" else f"{key[1]}|{key[2]}"


def index_rows(rows, name):
    """key -> first row with it; warns about repeated keys"""
    out = {}
    for row in rows:
        key = row_key(row)
        if key in out:
            print(f"warning: {name} repeats {key_label(key)}; using its first row", file=sys.stderr)
            continue
        out[key] = row
    return out


def compare(new_rows, ref_rows):
    """{compared, differing, missing_in_new, missing_in_ref}: keys in ref order (new order for missing_in_ref)"""
    new, ref = index_rows(new_rows, "--new"), index_rows(ref_rows, "--ref")
    common = [k for k in ref if k in new]
    return {
        "compared": common,
        "differing": [k for k in common if new[k].get("predicted_answer") != ref[k].get("predicted_answer")],
        "missing_in_new": [k for k in ref if k not in new],
        "missing_in_ref": [k for k in new if k not in ref],
    }


def failures(res, n=None):
    """Why a compare() result fails (empty list: pass): differing answers, an id in one file only, nothing compared,
    or fewer than n questions compared (a short or truncated file)"""
    reasons = []
    if res["differing"]:
        reasons.append(f"{len(res['differing'])} differing")
    if res["missing_in_new"] or res["missing_in_ref"]:
        reasons.append(f"{len(res['missing_in_new'])} missing in new, {len(res['missing_in_ref'])} missing in ref")
    if not res["compared"]:
        reasons.append("no question compared")
    elif n is not None and len(res["compared"]) < n:
        reasons.append(f"{len(res['compared'])} compared < --n {n}")
    return reasons


def mean_decode_tok_per_s(rows):
    values = [r["decode_tok_per_s"] for r in rows if r.get("decode_tok_per_s") is not None]
    return sum(values) / len(values) if values else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--new", required=True, help="partial.jsonl of the run to check")
    parser.add_argument("--ref", required=True, help="partial.jsonl of the reference run")
    parser.add_argument("--n", type=int, default=None, help="Compare the first N rows of each file only")
    args = parser.parse_args(argv)
    if args.n is not None and args.n < 1:
        parser.error("--n must be >= 1")

    new_rows, ref_rows = read_rows(args.new, args.n), read_rows(args.ref, args.n)
    res = compare(new_rows, ref_rows)
    labels = {k: [key_label(key) for key in v] for k, v in res.items()}
    print(f"new: {args.new} ({len(new_rows)} rows)  ref: {args.ref} ({len(ref_rows)} rows)"
          + (f"  first {args.n} rows" if args.n else ""))
    print(f"compared: {len(res['compared'])}")
    print(f"differing: {len(res['differing'])}")
    print(f"differing ids: {', '.join(labels['differing']) or '-'}")
    print(f"missing in new: {len(res['missing_in_new'])} {', '.join(labels['missing_in_new'])}".rstrip())
    print(f"missing in ref: {len(res['missing_in_ref'])} {', '.join(labels['missing_in_ref'])}".rstrip())
    rate = mean_decode_tok_per_s(new_rows)
    print(f"decode_tok_per_s mean (new): {'n/a' if rate is None else f'{rate:.2f}'}")
    reasons = failures(res, args.n)
    print(f"result: {'FAIL (' + '; '.join(reasons) + ')' if reasons else 'OK'}")
    return 1 if reasons else 0


if __name__ == "__main__":
    sys.exit(main())
