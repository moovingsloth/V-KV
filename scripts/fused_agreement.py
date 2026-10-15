"""
Answer agreement of the fused KV kernel (--fused_kv_attn) with the PyTorch path (scripts/fused_agreement.sbatch)

    python scripts/fused_agreement.py results/fused_agreement [--model Qwen2-VL-7B-Instruct]

For each mode (int4_kivi, int2_oscar): questions answered by both runs, % with the same extracted answer, % with the
same full response, accuracy of each run, and the kept tokens / KV bytes (must be identical: the fused path changes
only the attention arithmetic). Writes <dir>/agreement.json and agreement.md.
"""
import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from provenance import git_info  # noqa: E402


def load(run_dir):
    paths = glob.glob(os.path.join(run_dir, "shards", "*", "partial.jsonl")) + glob.glob(
        os.path.join(run_dir, "partial.jsonl"))
    rows = {}
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[(r["video_name"], r["question_id"] or r["question"])] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--model", default="Qwen2-VL-7B-Instruct")
    ap.add_argument("--modes", nargs="+", default=["int4_kivi", "int2_oscar"],
                    help="Run-name prefixes; <mode>_torch and <mode>_fused are compared")
    args = ap.parse_args()
    base = os.path.join(args.dir, args.model)
    out, lines = {}, ["| mode | questions | same answer | same response | acc torch | acc fused | same kept tokens / "
                      "KV bytes | decode s/question mean torch | fused | median torch | fused |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode in args.modes:
        a, b = load(os.path.join(base, f"{mode}_torch")), load(os.path.join(base, f"{mode}_fused"))
        keys = sorted(set(a) & set(b))
        if not keys:
            continue
        same_ans = sum(a[k]["predicted_answer"] == b[k]["predicted_answer"] for k in keys)
        same_resp = sum(a[k]["model_response"] == b[k]["model_response"] for k in keys)
        same_kv = sum((a[k]["retained_tokens_per_head"], a[k]["kv_bytes"]) ==
                      (b[k]["retained_tokens_per_head"], b[k]["kv_bytes"]) for k in keys)
        acc_a = sum(a[k]["is_correct"] for k in keys) / len(keys)
        acc_b = sum(b[k]["is_correct"] for k in keys) / len(keys)
        dec_a = sum(a[k]["decode_time"] for k in keys) / len(keys)
        dec_b = sum(b[k]["decode_time"] for k in keys) / len(keys)
        med = statistics.median
        dec_med_a, dec_med_b = med([a[k]["decode_time"] for k in keys]), med([b[k]["decode_time"] for k in keys])
        diff = [{"video": k[0], "question_id": k[1], "torch": a[k]["model_response"], "fused": b[k]["model_response"],
                 "ground_truth": a[k]["ground_truth"]} for k in keys if a[k]["model_response"] != b[k]["model_response"]]
        out[mode] = dict(questions=len(keys), videos=len({k[0] for k in keys}), same_answer=same_ans,
                         same_answer_pct=100 * same_ans / len(keys), same_response=same_resp,
                         same_response_pct=100 * same_resp / len(keys), same_kept_tokens_and_bytes=same_kv,
                         acc_torch=acc_a, acc_fused=acc_b, decode_s_per_question_torch=dec_a,
                         decode_s_per_question_fused=dec_b, decode_s_median_torch=dec_med_a, decode_s_median_fused=dec_med_b, differing=diff)
        lines.append(f"| {mode} | {len(keys)} ({out[mode]['videos']} videos) | {same_ans} ({100 * same_ans / len(keys):.1f}%) "
                     f"| {same_resp} ({100 * same_resp / len(keys):.1f}%) | {100 * acc_a:.1f}% | {100 * acc_b:.1f}% "
                     f"| {same_kv}/{len(keys)} | {dec_a:.3f} | {dec_b:.3f} | {dec_med_a:.3f} | {dec_med_b:.3f} |")
    # Decode time of every run present (FP16 baseline included), all questions and without the first one of each
    # shard (one-time warmup), same rule for every run
    lines += ["", "| run | questions | decode s/question mean | median | 첫 문항 warmup 제외 mean | median |",
              "|---|---|---|---|---|---|"]
    out["decode_per_run"] = {}
    for run_dir in sorted(glob.glob(os.path.join(base, "*"))):
        shards = sorted(glob.glob(os.path.join(run_dir, "shards", "*", "partial.jsonl")) +
                        glob.glob(os.path.join(run_dir, "partial.jsonl")))
        all_t, rest = [], []
        for p in shards:
            with open(p) as f:
                t = [json.loads(line)["decode_time"] for line in f if line.strip()]
            all_t += t
            rest += t[1:]
        if len(all_t) < 2 or not rest:
            continue
        name = os.path.basename(run_dir)
        st = dict(n=len(all_t), mean=statistics.mean(all_t), median=statistics.median(all_t),
                  mean_excl_first=statistics.mean(rest), median_excl_first=statistics.median(rest))
        out["decode_per_run"][name] = st
        lines.append(f"| {name} | {st['n']} | {st['mean']:.3f} | {st['median']:.3f} | {st['mean_excl_first']:.3f} "
                     f"| {st['median_excl_first']:.3f} |")
    with open(os.path.join(args.dir, "agreement.json"), "w") as f:
        json.dump({**out, "provenance": git_info()}, f, indent=1)
    with open(os.path.join(args.dir, "agreement.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
