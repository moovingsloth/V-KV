"""
OSCAR-Figure-2-style plot for scripts/analysis/analyze_quant_error_stages.py output: 2-bit quantization error per layer at the
KV cache (a), attention scores (b), attention-block output (AV)W_O (c) and propagated hidden states (d), for the
baseline INT2, Hadamard-only INT2 and OSCAR INT2. Points are means over videos.

    python scripts/plotting/plot_quant_error_stages.py results/quant_error_stages [--out docs/figures/kv_quant/quant_error_stages.png]
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# INT2 / OSCAR colors of the earlier figures, Hadamard-only added
MODES = [("int2", "Baseline INT2", "#C44E52"), ("had2", "Hadamard only", "#DD8452"), ("oscar2", "OSCAR", "#8172B2")]
PANELS = [("(a) K and V cache quantization noise", "Relative MSE", ("relmse_k", "relmse_v")),
          ("(b) Attention-score divergence", r"KL($p_{\mathrm{FP16}}\,\|\,p_q$)", ("kl",)),
          ("(c) Attention block Output $(AV)W_O$", "Relative MSE", ("relmse_attn",)),
          ("(d) Layer hidden state (propagated)", "Relative MSE", ("relmse_hidden",))]
MS = 6  # marker size


def per_layer(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["layer"]].append(r[key])
    layers = np.array(sorted(d))
    return layers, np.array([np.mean(d[l]) for l in layers])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--out", default="docs/figures/kv_quant/quant_error_stages.png")
    args = ap.parse_args()
    with open(os.path.join(args.result_dir, "metrics.json")) as f:
        rows = json.load(f)
    n_videos = len({r["video"] for r in rows})
    modes = [m for m in MODES if f"kl_{m[0]}" in rows[0]]  # runs from before had2 lack Hadamard-only

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.1))
    summary = {}
    for ax, (title, ylabel, keys) in zip(axes, PANELS):
        # (a) has keys (solid, circles) and values (dashed, squares): one legend entry per line, keys in the left
        # column and values in the right, so every entry names both the method and K / V
        for key, ls in zip(keys, ("-", "--")):
            for mode, label, color in modes:
                layers, m = per_layer(rows, f"{key}_{mode}")
                kv = {"relmse_k": ", keys", "relmse_v": ", values"}.get(key, "")
                ax.plot(layers, m, color=color, lw=1.5, ls=ls, marker="o" if ls == "-" else "s", ms=MS,
                        label=label + kv)
                summary[f"{key}_{mode}"] = float(m.mean())
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))  # 1-2-5 ticks: panels can span < 1 decade
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, frameon=False, ncol=2 if len(keys) == 2 else 1)
        ax.grid(True, which="major", color="0.9", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"2-bit quantization error of the vision KV cache (Qwen2-VL-7B, Video-MME, {n_videos} videos)",
                 fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_path = os.path.join(os.path.dirname(args.out), "quant_error_stages_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{'mean over layers':<16}" + "".join(f"{lab:>15}" for _, lab, _ in modes))
    for key in ("relmse_k", "relmse_v", "kl", "relmse_attn", "relmse_hidden"):
        print(f"{key:<16}" + "".join(f"{summary[f'{key}_{m}']:>15.4g}" for m, _, _ in modes))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
