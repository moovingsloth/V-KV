#!/usr/bin/env python3
"""Check per-layer reference caps and KV budgets; report exact matches and token shortfalls."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keep_match import KeepReference, check_budget


def check(new_path, ref_path, n, stats=None):
    """Short questions pass. Optional stats aggregate all valid unique new questions and layers."""
    if n < 1:
        raise ValueError("--n must be positive")
    reference = KeepReference(ref_path)
    expected = list(reference.targets)[:n]
    errors, seen = [], set()
    if stats is None:
        stats = {}
    stats.update(exact_questions=0, short_questions=0, short_tokens=0, target_tokens=0)
    with open(new_path) as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("question_id")
            try:
                target = reference.for_question(qid)
                if str(qid) in seen:
                    raise ValueError(f"duplicate new question_id: {qid}")
                seen.add(str(qid))
                for key in ("total_frames", "token_per_frame", "system_tokens", "block_size", "compress_frame_num",
                            "kv_budget_before_compress"):
                    if row[key] != getattr(target, key):
                        raise ValueError(f"{key} differs from reference")
                budget = target.kv_budget_before_compress
                check_budget(row["kv_bytes"], budget)
                check_budget(row["max_kv_bytes_before_compress"], budget)
                if row.get("kv_budget_ok") is not True:
                    raise ValueError("kv_budget_ok is not true")
                metadata = target.metadata(row, budget)
                if any(row.get(k) != v for k, v in metadata.items()):
                    raise ValueError("keep-match metadata missing or inconsistent")
                shortfall = row["keep_match_shortfall"]
                if (type(row["keep_match_ok"]) is not bool or type(row["keep_match_exact"]) is not bool
                        or type(row["keep_match_short_tokens"]) is not int
                        or not isinstance(shortfall, list)
                        or any(not isinstance(s, dict) or set(s) != {"layer", "need", "got"}
                               or any(type(v) is not int for v in s.values()) for s in shortfall)):
                    raise ValueError("invalid keep-match shortfall metadata types")
                compacted = row.get("keep_match_compacted_layers")
                if (not isinstance(compacted, list)
                        or any(type(layer) is not int or not 0 <= layer < len(target.per_layer) for layer in compacted)
                        or len(set(compacted)) != len(compacted)):
                    raise ValueError("missing or invalid keep_match_compacted_layers (expected unique layer indices)")
                stats["exact_questions" if metadata["keep_match_exact"] else "short_questions"] += 1
                stats["short_tokens"] += metadata["keep_match_short_tokens"]
                stats["target_tokens"] += sum(target.per_layer)
            except (KeyError, ValueError, TypeError) as exc:
                errors.append(f"{qid}: {exc}")
    if len(expected) < n or len(seen) < n:
        errors.append(f"fewer than {n} unique questions: new={len(seen)}, reference={len(reference.targets)}")
    missing = set(expected) - seen
    if missing:
        errors.append(f"missing expected reference question_ids: {sorted(missing)}")
    return errors, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", required=True, help="new partial.jsonl")
    parser.add_argument("--ref", required=True, help="reference partial.jsonl (rep2, pooling OFF)")
    parser.add_argument("--n", type=int, required=True, help="require at least the first N reference questions")
    args = parser.parse_args()
    stats = {}
    try:
        errors, count = check(args.new, args.ref, args.n, stats)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"keep-match: {exc}", file=sys.stderr)
        return 1
    for error in errors:
        print(f"keep-match: {error}", file=sys.stderr)
    print(f"keep-match: checked {count} unique questions, {len(errors)} errors")
    print(f"keep-match: exactly matched questions: {stats['exact_questions']}")
    print(f"keep-match: short questions: {stats['short_questions']}")
    short, need = stats["short_tokens"], stats["target_tokens"]
    print(f"keep-match: total shortfall token ratio: {short}/{need} = {short / need if need else 0:.8f}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
