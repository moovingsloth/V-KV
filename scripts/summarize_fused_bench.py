"""
Tables of scripts/bench_fused_decode.py results -> <dir>/table.md and <dir>/summary.json

    python scripts/summarize_fused_bench.py --dir results/efficiency/fused

Per end-to-end setting: median over videos of the decode ms/token (each video: median over its timed steps), video
prefill and question prefill time, peak allocated GPU memory, KV bytes and kept tokens per head; OOM if any video ran
out of memory. Microbenchmark rows are listed as measured.
"""
import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from provenance import git_info  # noqa: E402

ORDER = ["fp16_6k", "int4_kivi_6k_fused", "int4_kivi_6k_torch", "fp16_17k", "int4_kivi_eqbudget_fused",
         "int4_kivi_eqbudget_torch", "int2_oscar_eqbudget_fused", "int2_oscar_eqbudget_torch", "int2_oscar_6k_fused",
         "int2_oscar_6k_torch"]
LABEL = {
    "fp16_6k": "FP16 6K (upper bound)", "int4_kivi_6k_fused": "INT4 KIVI 6K tokens, fused",
    "int4_kivi_6k_torch": "INT4 KIVI 6K tokens, PyTorch path", "fp16_17k": "FP16 17K (equal tokens)",
    "int4_kivi_eqbudget_fused": "INT4 KIVI equal budget, fused",
    "int4_kivi_eqbudget_torch": "INT4 KIVI equal budget, PyTorch path",
    "int2_oscar_eqbudget_fused": "INT2 OSCAR equal budget, fused",
    "int2_oscar_eqbudget_torch": "INT2 OSCAR equal budget, PyTorch path",
    "int2_oscar_6k_fused": "INT2 OSCAR 6K tokens, fused", "int2_oscar_6k_torch": "INT2 OSCAR 6K tokens, PyTorch path",
}


def med(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/efficiency/fused")
    args = ap.parse_args()
    summary, gpu = {}, None
    for path in sorted(glob.glob(os.path.join(args.dir, "e2e", "*.json"))):
        res = json.load(open(path))
        gpu = gpu or res["gpu"]
        ok = [r for r in res["videos"] if r["status"] == "ok"]
        oom = [r for r in res["videos"] if r["status"] == "OOM"]
        summary[res["setting"]] = dict(
            videos=len(res["videos"]), ok=len(ok), oom=len(oom), config=res["config"],
            decode_ms_per_token=med(ok, "decode_ms_per_token_median"),
            decode_ms_per_token_per_video=[r["decode_ms_per_token_median"] for r in ok],
            video_prefill_s=med(ok, "video_prefill_s"), question_prefill_ms=None if not ok else
            1e3 * med(ok, "question_prefill_s"),
            peak_mem_gib=max((r["peak_mem_allocated_gib"] for r in res["videos"]), default=None),
            kv_mib=None if not ok else med(ok, "kv_bytes_after_prefill") / 2 ** 20,
            retained_tokens_per_head=med(ok, "retained_tokens_per_head"),
            quant_tokens_per_head=med(ok, "quant_tokens_per_head"), fp16_tokens=med(ok, "fp16_tokens"),
            fused_aux_kib=None if not ok or "fused_aux_bytes" not in ok[0] else med(ok, "fused_aux_bytes") / 1024,
            gen_tokens=res["gen_tokens"], warmup=res["warmup"], weights_gib=res["weights_gib"],
            oom_error=oom[0]["error"] if oom else None, provenance=res.get("provenance"),
        )
    ref = summary.get("fp16_6k", {}).get("decode_ms_per_token")
    lines = []
    if gpu:
        lines.append(f"GPU: {gpu['name']} (sm {gpu['capability']}, {gpu['total_mem_gib']:.1f} GiB), host {gpu['host']}, "
                     f"torch {gpu['torch']} / CUDA {gpu['cuda']}. Batch 1, Qwen2-VL-7B-Instruct bf16.")
        lines.append("")
    lines += ["| setting | kept tokens / head (INT + FP16) | KV MiB | decode ms/token | vs FP16 6K | question prefill ms "
              "| video prefill s | peak alloc GiB |", "|---|---|---|---|---|---|---|---|"]
    for s in ORDER:
        if s not in summary:
            continue
        r = summary[s]
        if r["ok"] == 0:
            lines.append(f"| {LABEL[s]} | - | - | OOM | - | - | - | {fmt(r['peak_mem_gib'], 2)} (OOM) |")
            continue
        toks = f"{fmt(r['retained_tokens_per_head'], 0)}"
        if r["quant_tokens_per_head"]:
            toks += f" ({fmt(r['quant_tokens_per_head'], 0)} + {fmt(r['fp16_tokens'], 0)})"
        rel = "-" if ref is None else f"{r['decode_ms_per_token'] / ref:.2f}x"
        note = f" ({r['oom']} OOM)" if r["oom"] else ""
        lines.append(f"| {LABEL[s]}{note} | {toks} | {fmt(r['kv_mib'])} | {fmt(r['decode_ms_per_token'], 2)} | {rel} "
                     f"| {fmt(r['question_prefill_ms'])} | {fmt(r['video_prefill_s'])} | {fmt(r['peak_mem_gib'], 2)} |")
    micro_path = os.path.join(args.dir, "micro.json")
    micro_res = json.load(open(micro_path)) if os.path.exists(micro_path) else {}
    micro = micro_res.get("micro", [])
    if micro:
        lines += ["", "One layer, one decode step (28 query / 4 KV heads, D 128, bf16), median of 50 CUDA-event timings:", "",
                  "| quantizer | INT tokens / head | FP16 tokens | layer KV KiB | PyTorch path ms | fused ms | speedup "
                  "| FA FP16 same tokens ms | FA FP16 same bytes ms (tokens) | KIVI 2xGEMV ms |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in micro:
            lines.append(f"| {m['quantizer']} INT{m['bits']} | {m['quant_tokens']} | {m['fp16_tokens']} "
                         f"| {m['layer_kv_bytes'] / 1024:.0f} | {m['torch_path_ms']:.3f} | {m['fused_ms']:.3f} "
                         f"| {m['speedup']:.1f}x | {m['fp16_same_tokens_ms']:.3f} | {m['fp16_same_bytes_ms']:.3f} "
                         f"({m['fp16_same_bytes_tokens']}) | {fmt(m.get('kivi_gemv_ms'), 3)} |")
    with open(os.path.join(args.dir, "table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.dir, "summary.json"), "w") as f:
        # provenance: this summarizer's checkout; each setting / micro: the commit its bench JSON was produced at
        json.dump({"gpu": gpu, "settings": summary, "micro": micro, "micro_provenance": micro_res.get("provenance"),
                   "provenance": git_info()}, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
