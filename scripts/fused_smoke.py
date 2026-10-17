"""
Smoke test of the --fused switch (scripts/fused_smoke.sbatch): the first N questions of the Video-MME dev list through
qwen_inference_ovu.py with the flag off (PyTorch dequant path) and on (fused CUDA kernel), compared per question.

  run:        one qwen_inference_ovu.py eval (same main(), same argument mapping) restricted to the first N samples
              that --video_list keeps, in dataset order (the order of the original single-shard dev runs)
  summarize:  per mode <mode>_torch vs <mode>_fused under OUT/<model>/: answers that differ, s / question (prefill,
              decode, total), kv_bytes equality, and the flag-off answers / kv_bytes vs the original run of the mode
              (--orig <mode>=<results.json>) for the same question ids. Writes OUT/answers.jsonl, OUT/summary.json,
              OUT/summary.md

    python scripts/fused_smoke.py run --n_questions 20 -- <qwen_inference_ovu.py args>
    python scripts/fused_smoke.py summarize OUT --modes int4_kivi_g64_3k int2_oscar_3k \
        --orig int4_kivi_g64_3k=.../dev_int4_kivi_g64_3k_rep2/results.json
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL_NAME = "Qwen2-VL-7B-Instruct"
PATHS = ("torch", "fused")
# Per-question keys every compared result row must have (both paths)
REQUIRED_KEYS = ("predicted_answer", "model_response", "is_correct", "kv_bytes", "retained_tokens_per_head",
                 "quant_tokens_per_head", "fp16_tokens", "prefill_time", "decode_time", "inference_time")


def run(n_questions, eval_args):
    sys.path.insert(0, ROOT)
    import qwen_inference_ovu as ovu

    filter_all = ovu.filter_by_video_list

    def first_n(data, names):
        kept, missing = filter_all(data, names)
        return kept[:n_questions], missing

    if "--video_list" not in eval_args:
        raise SystemExit("run needs --video_list among the qwen_inference_ovu.py args")
    ovu.filter_by_video_list = first_n
    sys.argv = ["qwen_inference_ovu.py", *eval_args]
    ovu.main()


def load_results(path):
    with open(path) as f:
        data = json.load(f)
    return {str(r["question_id"]): r for r in data["results"]}, data.get("experiment_config", {})


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(vals) if vals else None


def timing(rows):
    """s / question: mean over all questions and over all but the first (warm-up)"""
    out = {}
    for key, name in (("prefill_time", "prefill"), ("decode_time", "decode"), ("inference_time", "total")):
        out[name] = mean(rows, key)
        out[name + "_excl_first"] = mean(rows[1:], key)
    return out


def git_head():
    p = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def check_runs(torch_res, fused_res):
    """Problems that make the comparison invalid: different / empty question sets, missing stat keys"""
    problems = []
    if not torch_res or not fused_res:
        problems.append(f"empty results (torch {len(torch_res)}, fused {len(fused_res)} questions)")
    if set(torch_res) != set(fused_res):
        problems.append(f"question ids differ: only torch {sorted(set(torch_res) - set(fused_res))}, "
                        f"only fused {sorted(set(fused_res) - set(torch_res))}")
    for path, res in (("torch", torch_res), ("fused", fused_res)):
        missing = sorted({k for r in res.values() for k in REQUIRED_KEYS if r.get(k) is None})
        if missing:
            problems.append(f"{path} rows missing {missing}")
    return problems


def summarize(out_dir, modes, orig_specs):
    orig_paths = dict(spec.split("=", 1) for spec in orig_specs)
    summary = {"git_commit": git_head(), "out_dir": os.path.abspath(out_dir), "modes": {}}
    answer_rows = []
    for mode in modes:
        runs = {}
        for path in PATHS:
            res = os.path.join(out_dir, MODEL_NAME, f"{mode}_{path}", "results.json")
            if os.path.exists(res):
                runs[path] = load_results(res)
        if len(runs) < 2:
            summary["modes"][mode] = {"status": f"FAIL: incomplete: have {sorted(runs)}"}
            continue
        (torch_res, torch_cfg), (fused_res, fused_cfg) = runs["torch"], runs["fused"]
        problems = check_runs(torch_res, fused_res)
        if problems:
            summary["modes"][mode] = {"status": "FAIL: " + "; ".join(problems)}
            continue
        orig_res = load_results(orig_paths[mode])[0] if mode in orig_paths else None
        ids = [q for q in torch_res if q in fused_res]
        diff_pred, diff_resp, kv_diff, ret_diff = [], [], [], []
        orig_pred_diff, orig_kv_diff, orig_missing = [], [], []
        for q in ids:
            t, f = torch_res[q], fused_res[q]
            o = orig_res.get(q) if orig_res is not None else None
            if t["predicted_answer"] != f["predicted_answer"]:
                diff_pred.append(q)
            if t["model_response"] != f["model_response"]:
                diff_resp.append(q)
            if t.get("kv_bytes") != f.get("kv_bytes"):
                kv_diff.append(q)
            if (t.get("retained_tokens_per_head"), t.get("quant_tokens_per_head"), t.get("fp16_tokens")) != \
                    (f.get("retained_tokens_per_head"), f.get("quant_tokens_per_head"), f.get("fp16_tokens")):
                ret_diff.append(q)
            if orig_res is not None:
                if o is None:
                    orig_missing.append(q)
                else:
                    if o["predicted_answer"] != t["predicted_answer"]:
                        orig_pred_diff.append(q)
                    if o.get("kv_bytes") != t.get("kv_bytes"):
                        orig_kv_diff.append(q)
            answer_rows.append({
                "mode": mode, "question_id": q, "video_name": t["video_name"], "ground_truth": t["ground_truth"],
                "torch": t["predicted_answer"], "fused": f["predicted_answer"],
                "orig_0923788": None if o is None else o["predicted_answer"],
                "torch_response": t["model_response"], "fused_response": f["model_response"],
                "kv_bytes_torch": t.get("kv_bytes"), "kv_bytes_fused": f.get("kv_bytes"),
                "kv_bytes_orig": None if o is None else o.get("kv_bytes"),
                "fused_aux_bytes": f.get("fused_aux_bytes"),
                "prefill_time_torch": t.get("prefill_time"), "prefill_time_fused": f.get("prefill_time"),
                "decode_time_torch": t.get("decode_time"), "decode_time_fused": f.get("decode_time"),
                "inference_time_torch": t.get("inference_time"), "inference_time_fused": f.get("inference_time"),
            })
        t_rows, f_rows = [torch_res[q] for q in ids], [fused_res[q] for q in ids]
        summary["modes"][mode] = {
            "n_questions": len(ids),
            "answers_differ_fused_vs_torch": len(diff_pred), "answers_differ_ids": diff_pred,
            "responses_differ_fused_vs_torch": len(diff_resp),
            "kv_bytes_equal_fused_vs_torch": not kv_diff, "kv_bytes_differ_ids": kv_diff,
            "kept_tokens_equal_fused_vs_torch": not ret_diff, "kept_tokens_differ_ids": ret_diff,
            "accuracy_torch": mean([{"c": float(r["is_correct"])} for r in t_rows], "c"),
            "accuracy_fused": mean([{"c": float(r["is_correct"])} for r in f_rows], "c"),
            "s_per_question_torch": timing(t_rows), "s_per_question_fused": timing(f_rows),
            "mean_kv_bytes": mean(t_rows, "kv_bytes"),
            "fused_startup_s": fused_cfg.get("fused_startup_s"),
            "config_keys_only_in_fused": sorted(set(fused_cfg) - set(torch_cfg)),
            "config_values_differ": sorted(k for k in set(fused_cfg) & set(torch_cfg)
                                           if fused_cfg[k] != torch_cfg[k] and k != "weights_mem_gib"),
            "orig_results": orig_paths.get(mode),
            "orig_answers_differ_flag_off": None if orig_res is None else len(orig_pred_diff),
            "orig_answers_differ_ids": orig_pred_diff,
            "orig_kv_bytes_equal_flag_off": None if orig_res is None else not orig_kv_diff,
            "orig_kv_bytes_differ_ids": orig_kv_diff, "orig_missing_ids": orig_missing,
            "git_commit_torch": torch_cfg.get("git_commit"), "git_commit_fused": fused_cfg.get("git_commit"),
        }

    with open(os.path.join(out_dir, "answers.jsonl"), "w") as f:
        for row in answer_rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(markdown(summary))
    print(markdown(summary))
    failed = [mode for mode, m in summary["modes"].items() if "n_questions" not in m]
    if failed:
        sys.exit(f"FAIL: {', '.join(failed)}")


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def markdown(summary):
    lines = [f"# fused smoke @ {summary['git_commit']}", "",
             "| mode | n | answers differ fused vs torch | kv_bytes equal | kept tokens equal | acc torch / fused | "
             "torch s/q prefill / decode / total | fused s/q prefill / decode / total | flag-off vs 0923788: answers "
             "differ, kv_bytes equal |",
             "|---|---|---|---|---|---|---|---|---|"]
    for mode, m in summary["modes"].items():
        if "n_questions" not in m:
            lines.append(f"| {mode} | {m['status']} | | | | | | | |")
            continue
        t, f = m["s_per_question_torch"], m["s_per_question_fused"]
        orig = ("-" if m["orig_answers_differ_flag_off"] is None
                else f"{m['orig_answers_differ_flag_off']}, {m['orig_kv_bytes_equal_flag_off']}")
        lines.append(
            f"| {mode} | {m['n_questions']} | {m['answers_differ_fused_vs_torch']} "
            f"({', '.join(m['answers_differ_ids']) or '-'}) | {m['kv_bytes_equal_fused_vs_torch']} | "
            f"{m['kept_tokens_equal_fused_vs_torch']} | {fmt(m['accuracy_torch'], 2)} / {fmt(m['accuracy_fused'], 2)} | "
            f"{fmt(t['prefill'])} / {fmt(t['decode'])} / {fmt(t['total'])} | "
            f"{fmt(f['prefill'])} / {fmt(f['decode'])} / {fmt(f['total'])} | {orig} |")
    lines += ["", "s/q excluding the first question (warm-up):", ""]
    for mode, m in summary["modes"].items():
        if "n_questions" in m:
            t, f = m["s_per_question_torch"], m["s_per_question_fused"]
            lines.append(f"- {mode}: torch {fmt(t['prefill_excl_first'])} / {fmt(t['decode_excl_first'])} / "
                         f"{fmt(t['total_excl_first'])}, fused {fmt(f['prefill_excl_first'])} / "
                         f"{fmt(f['decode_excl_first'])} / {fmt(f['total_excl_first'])} (fused startup "
                         f"{fmt(m['fused_startup_s'], 1)} s, not timed per question; config keys only with --fused: "
                         f"{', '.join(m['config_keys_only_in_fused'])})")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n_questions", type=int, default=20)
    r.add_argument("eval_args", nargs=argparse.REMAINDER)
    s = sub.add_parser("summarize")
    s.add_argument("out_dir")
    s.add_argument("--modes", nargs="+", required=True)
    s.add_argument("--orig", nargs="*", default=[], help="<mode>=<results.json of the original flag-off run>")
    args = p.parse_args()
    if args.cmd == "run":
        eval_args = args.eval_args[1:] if args.eval_args[:1] == ["--"] else args.eval_args
        run(args.n_questions, eval_args)
    else:
        summarize(args.out_dir, args.modes, args.orig)


if __name__ == "__main__":
    main()
