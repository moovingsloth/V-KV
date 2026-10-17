"""
Markdown tables of one or more --profile_eff runs (profile_eff.jsonl), one row per setting (exp_tag)

    python scripts/summarize_profile_eff.py results/ovu/<model>/<exp_a> results/ovu/<model>/<exp_b>/profile_eff.jsonl \
        [-o profile_eff.md]

Memory in GiB (mean / max over questions). Times are means over the questions without FLOP counting or
torch.profiler when there are any (timed n). Kernel shares are means over the torch.profiler questions; dequant
includes the quantize range. FLOPs: FlopCounterMode (math attention) vs 2 * linear params * tokens +
4 * q_len * k_len * head_dim * heads * layers.
fused: fused INT KV attention (--fused) on / off ("mixed" if a setting's records differ). Attention calls per path
(fused kernel vs dequantize + FlashAttention) are means per question; with fused on, the decode of a timed question
has only fused calls.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from profile_eff import summarize_records  # noqa: E402


def load(paths):
    records = []
    for path in paths:
        if os.path.isdir(path):
            path = os.path.join(path, "profile_eff.jsonl")
        with open(path) as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def _fmt(value, spec=".2f", scale=1.0):
    return "-" if value is None else format(value * scale, spec)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _fused(value) -> str:
    return value if isinstance(value, str) else ("on" if value else "off")


def markdown(summary) -> str:
    mem = _table(
        ["setting", "kv bits", "fused", "n", "acc", "weights", "KV mean", "KV max", "act mean", "act max",
         "transient mean", "transient max", "peak max"],
        [[s, str(r["kv_bits"]), _fused(r.get("fused_kv_attn")), str(r["n"]), _fmt(r["accuracy"], ".1%"),
          _fmt(r["weights_gib_mean"]), _fmt(r["kv_gib_mean"]), _fmt(r["kv_gib_max"]),
          _fmt(r["activation_gib_mean"]), _fmt(r["activation_gib_max"]),
          _fmt(r["transient_gib_mean"], ".3f"), _fmt(r["transient_gib_max"], ".3f"), _fmt(r["peak_gib_max"])]
         for s, r in summary.items()])
    time = _table(
        ["setting", "fused", "timed n", "prefill s", "decode s", "vision s", "LM blocks s", "compress s", "score s",
         "quantize s", "gather s", "compressions"],
        [[s, _fused(r.get("fused_kv_attn")), str(r["timed_n"])] + [_fmt(r[f"{k}_s"], ".3f") for k in
                                   ("prefill", "decode", "vision", "lm_block", "compress", "score", "quantize",
                                    "gather")] + [_fmt(r["num_compressions"], ".1f")]
         for s, r in summary.items()])
    kernels = _table(
        ["setting", "profiled n", "dequant", "attention", "mlp", "vision", "compress", "other"],
        [[s, str(r["torch_n"]),
          _fmt(None if r["dequant_share"] is None else r["dequant_share"] + (r["quantize_share"] or 0), ".1%")]
         + [_fmt(r[f"{b}_share"], ".1%") for b in ("attention", "mlp", "vision", "compress", "other")]
         for s, r in summary.items()])
    fused = _table(
        ["setting", "fused", "max q", "startup s", "fused calls / q", "decode fused calls", "decode dequant calls"],
        [[s, _fused(r.get("fused_kv_attn")), _fmt(r.get("fused_max_q"), ".0f"), _fmt(r.get("fused_startup_s"), ".2f"),
          _fmt(r.get("fused_calls"), ".1f"), _fmt(r.get("decode_fused_calls"), ".1f"),
          _fmt(r.get("decode_dequant_calls"), ".1f")]
         for s, r in summary.items()])
    flops = _table(
        ["setting", "n", "block measured TFLOP", "block analytic TFLOP", "block ratio", "decode measured GFLOP",
         "decode analytic GFLOP", "decode ratio"],
        [[s, str(r["block_flops_n"]),
          _fmt(r["block_flops_measured"], ".3f", 1e-12), _fmt(r["block_flops_analytic"], ".3f", 1e-12),
          _fmt(r["block_flops_ratio"], ".3f"),
          _fmt(r["decode_flops_measured"], ".2f", 1e-9), _fmt(r["decode_flops_analytic"], ".2f", 1e-9),
          _fmt(r["decode_flops_ratio"], ".3f")]
         for s, r in summary.items()])
    return "\n\n".join([
        "## Memory (GiB)", mem, "## Time per question (s)", time,
        "## CUDA kernel time share (torch.profiler)", kernels,
        "## Fused INT KV attention (attention calls per question)", fused,
        "## FLOPs (whole prefill = all LM blocks, one decode step)", flops,
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="profile_eff.jsonl files or directories containing one")
    parser.add_argument("-o", "--output", help="Also write the markdown here")
    args = parser.parse_args()
    text = markdown(summarize_records(load(args.paths)))
    print(text)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
