"""
FP16 vs INT4 figures for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

1. fp16_vs_int4_same_tokens.png: InfiniPot-V unchanged, the kept tokens stored in INT4 (--kept_kv_bits 4)
2. fp16_vs_int4_same_memory.png: the same KV bytes, INT4 keeps more tokens (--kv_bits 4)
Each figure: KV memory and accuracy bar plots, and a table. Numbers are the paired comparisons of
scripts/paired_compare.py (jobs in the tables); KV is the mean over questions.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FP16, INT4 = "#4C72B0", "#DD8452"  # blue / orange: distinct under color-vision deficiencies
INK, MUTED, GRID = "#222222", "#666666", "#E5E5E5"

# (label, FP16 acc, INT4 acc, fixed / broken, p, FP16 KV MB, INT4 KV MB, FP16 tok/head, INT4 tok/head, jobs)
SAME_TOKENS = [
    ("6K, pooling", 62.8, 63.1, "47 / 40", "0.52", 474, 134, "8.3K", "8.3K", "110007 / 110350"),
    ("3K, pooling", 61.0, 61.7, "63 / 43", "0.06", 246, 70, "4.3K", "4.3K", "109532 / 110351"),
    ("6K, no pooling", 62.2, 62.0, "40 / 45", "0.66", 474, 134, "8.3K", "8.3K", "110136 / 110352"),
    ("3K, no pooling", 60.5, 60.6, "45 / 43", "0.92", 246, 70, "4.3K", "4.3K", "110138 / 110353"),
]
SAME_MEMORY = [
    ("6K, no pooling", 62.2, 63.2, "119 / 92", "0.07", 474, 421, "8.3K", "17.1K", "110136 / 110137"),
    ("3K, no pooling", 60.5, 62.5, "158 / 104", "0.001", 246, 230, "4.3K", "10.5K", "110138 / 110139"),
]


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#BBBBBB")
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, labels, a, b, fmt, ylabel, title, ylim, note=None):
    x = np.arange(len(labels))
    w = 0.36
    for off, vals, color, name in ((-w / 2 - 0.01, a, FP16, "FP16"), (w / 2 + 0.01, b, INT4, "INT4")):
        rects = ax.bar(x + off, vals, w, color=color, label=name, zorder=2)
        for r, v in zip(rects, vals):
            ax.annotate(fmt(v), (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    style(ax, ylabel)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    if note:
        for xi, n in zip(x, note):
            ax.annotate(n, (xi, ylim[1]), xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                        fontsize=9, color=MUTED)


def table(ax, rows, int4_name):
    ax.axis("off")
    cols = ["Setting", "FP16\nacc (%)", f"{int4_name}\nacc (%)", "Δ", f"only {int4_name} right /\nonly FP16 right",
            "McNemar\np", "FP16\nKV", f"{int4_name}\nKV", "KV\nratio", "Vision tok/head\nFP16 → INT4",
            "Jobs\nFP16 / INT4"]
    widths = [0.11, 0.06, 0.06, 0.05, 0.12, 0.07, 0.07, 0.07, 0.06, 0.12, 0.13]
    cells = [[r[0], f"{r[1]:.1f}", f"{r[2]:.1f}", f"{r[2] - r[1]:+.1f}", r[3], r[4], f"{r[5]} MB", f"{r[6]} MB",
              f"{r[6] / r[5]:.2f}×", f"{r[7]} → {r[8]}", r[9]] for r in rows]
    t = ax.table(cellText=cells, colLabels=cols, colWidths=widths, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.6)
    for (i, j), c in t.get_celld().items():
        c.set_edgecolor("#DDDDDD")
        if i == 0:
            c.set_facecolor("#F3F3F3")
            c.set_text_props(fontweight="bold", color=INK)
            c.set_height(c.get_height() * 1.7)


def figure(rows, title, subtitle, int4_name, mem_rows, out, same_kv_for_pooling=False):
    fig = plt.figure(figsize=(13, 7.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], hspace=0.35, wspace=0.18,
                          width_ratios=[len(mem_rows), len(rows)] if len(mem_rows) != len(rows) else [1, 1])
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.985)
    fig.text(0.06, 0.935, subtitle, fontsize=10, color=MUTED, ha="left")

    ax_mem = fig.add_subplot(gs[0, 0])
    bars(ax_mem, [r[0].split(",")[0] if same_kv_for_pooling else r[0] for r in mem_rows], [r[5] for r in mem_rows], [r[6] for r in mem_rows],
         lambda v: f"{v:.0f}", "KV cache (MB, mean per question)", "KV memory", (0, 560),
         note=[f"{r[6] / r[5]:.2f}×" for r in mem_rows])
    ax_acc = fig.add_subplot(gs[0, 1])
    bars(ax_acc, [r[0].replace(", ", "\n") for r in rows], [r[1] for r in rows], [r[2] for r in rows],
         lambda v: f"{v:.1f}", "Video-MME accuracy (%)", "Accuracy", (0, 75),
         note=[f"Δ {r[2] - r[1]:+.1f} (p={r[4]})" for r in rows])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FP16, INT4)]
    fig.legend(handles, ["FP16", int4_name], frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(0.92, 0.99),
               fontsize=10)
    table(fig.add_subplot(gs[1, :]), rows, int4_name)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Pooling does not change the KV size, so the memory plot shows one group per budget
    figure(SAME_TOKENS,
           "1. FP16 vs INT4, same tokens: InfiniPot-V unchanged, kept tokens stored in INT4",
           "Same blocks, budget, TaR + VaN and pooling as FP16; INT4 = 4-bit values + fp16 scale/zero per 64 "
           "(144 B vs 512 B per token and head). INT4 KV computed from its storage size (simulated quantization).",
           "INT4", SAME_TOKENS[:2], os.path.join(args.out, "fp16_vs_int4_same_tokens.png"),
           same_kv_for_pooling=True)
    figure(SAME_MEMORY,
           "2. FP16 vs INT4, same KV memory: INT4 keeps about 2–2.5× more tokens",
           "Byte budget = FP16's 6K / 3K; INT4 ranks tokens by the same TaR + VaN scores and keeps the 5 recent "
           "frames in FP16. No pooling in either mode. INT4 KV measured from the real INT4 cache.",
           "INT4", SAME_MEMORY, os.path.join(args.out, "fp16_vs_int4_same_memory.png"))


if __name__ == "__main__":
    main()
