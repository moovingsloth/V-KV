"""
OSCAR-Figure-2-style plot for scripts/analyze_quant_error_stages.py output: quantization error per layer at the KV
cache (a), attention scores (b), attention-block output after W_O (c) and propagated hidden states (d), for FP16
(reference, error 0), INT4, INT2 and OSCAR INT2. Lines are means over videos, bands the min-max over videos.

    python scripts/plot_quant_error_stages.py results/quant_error_stages [--out docs/figures/kv_quant/quant_error_stages.png]
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# FP16 / INT4 / INT2 colors of scripts/plot_kv_quant.py, OSCAR added
MODES = [("fp16", "FP16 (reference)", "#4C72B0"), ("int4", "INT4", "#55A868"), ("int2", "INT2", "#C44E52"),
         ("oscar2", "OSCAR INT2", "#8172B2")]
PANELS = [("(a) KV cache", "Relative MSE", ("relmse_k", "relmse_v")),
          ("(b) Attention scores", r"KL($p_{\mathrm{FP16}}\,\|\,p_q$)", ("kl",)),
          ("(c) Attention output (post-$W_O$)", "Relative MSE", ("relmse_attn",)),
          ("(d) Hidden states (propagated)", "Relative MSE", ("relmse_hidden",))]


def per_layer(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["layer"]].append(r[key])
    layers = np.array(sorted(d))
    vals = [np.array(d[l]) for l in layers]
    return layers, np.array([v.mean() for v in vals]), np.array([v.min() for v in vals]), \
        np.array([v.max() for v in vals])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--out", default="docs/figures/kv_quant/quant_error_stages.png")
    args = ap.parse_args()
    with open(os.path.join(args.result_dir, "metrics.json")) as f:
        rows = json.load(f)
    n_videos = len({r["video"] for r in rows})

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.1))
    summary = {}
    for ax, (title, ylabel, keys) in zip(axes, PANELS):
        lo = math.inf
        for mode, label, color in MODES:
            for key, ls in zip(keys, ("-", "--")):
                if mode == "fp16":  # the reference itself: error 0 on every layer
                    layers = np.array(sorted({r["layer"] for r in rows}))
                    if ls == "-":
                        ax.plot(layers, np.zeros(len(layers)), color=color, lw=2.5, label=label, clip_on=False, zorder=3)
                    continue
                layers, m, mn, mx = per_layer(rows, f"{key}_{mode}")
                ax.plot(layers, m, color=color, lw=2, ls=ls, label=label if ls == "-" else None)
                ax.fill_between(layers, mn, mx, color=color, alpha=0.12, lw=0)
                lo = min(lo, mn[mn > 0].min())
                summary[f"{key}_{mode}"] = float(m.mean())
        # Symmetric log scale: a thin linear band around 0 keeps the FP16 reference on the axis
        ax.set_yscale("symlog", linthresh=10 ** math.floor(math.log10(lo)), linscale=0.3)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", color="0.9", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].plot([], [], color="0.3", lw=2, ls="-", label="keys")
    axes[0].plot([], [], color="0.3", lw=2, ls="--", label="values")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Quantization error of the vision KV cache (Qwen2-VL-7B, Video-MME, {n_videos} videos)",
                 y=1.09, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_path = os.path.join(os.path.dirname(args.out), "quant_error_stages_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{'mean over layers':<16}" + "".join(f"{lab:>12}" for _, lab, _ in MODES[1:]))
    for key in ("relmse_k", "relmse_v", "kl", "relmse_attn", "relmse_hidden"):
        print(f"{key:<16}" + "".join(f"{summary[f'{key}_{m}']:>12.4g}" for m, _, _ in MODES[1:]))
    print(f"wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
