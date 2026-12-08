"""
Check that a --force_keep_indices_from run kept exactly the reference's tokens

    python scripts/analysis/check_fixed_keep.py <ref_dir> <run_dir>

Each directory is a run directory (with retained_tokens/) or the retained_tokens directory itself. Every question
dumped in either must be dumped in both, and for every layer and KV head of the reference the run must keep the same
vision tokens: the same global positions (L{l}_H{h}_kv_idx, when both dumps have them) and the same (frame, row, col)
over the FP16 and quantized parts together (force_keep.compare_dumps). Prints one line per question that differs and
a summary; exits 1 unless every question is identical.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from vkv.force_keep import compare_dumps, reference_dir


def dumps(path):
    """{question file name without .npz: path} of a dump directory"""
    d = reference_dir(path)
    if not os.path.isdir(d):
        raise SystemExit(f"no directory {d}")
    return {f[:-4]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".npz") and ".tmp" not in f}


def load(path):
    with np.load(path) as f:
        return dict(f)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ref_dir")
    parser.add_argument("run_dir")
    args = parser.parse_args(argv)
    ref, run = dumps(args.ref_dir), dumps(args.run_dir)
    names = sorted(set(ref) | set(run))
    bad = 0
    pairs = tokens = 0
    for name in names:
        if name not in run or name not in ref:
            print(f"{name}: only in {'the reference' if name in ref else 'the run'}")
            bad += 1
            continue
        res = compare_dumps(load(ref[name]), load(run[name]))
        pairs += res["pairs"]
        tokens += res["ref_tokens"]
        if not res["ok"]:
            bad += 1
            print(f"{name}: {len(res['mismatched'])} (layer, head) differ {res['mismatched'][:5]}, "
                  f"{len(res['missing'])} missing {res['missing'][:5]}, kept {res['run_tokens']} vs reference "
                  f"{res['ref_tokens']}")
    print(f"{len(names) - bad} / {len(names)} questions identical ({pairs} (layer, head) pairs, {tokens} reference "
          f"tokens); reference {reference_dir(args.ref_dir)}, run {reference_dir(args.run_dir)}")
    return 0 if names and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
