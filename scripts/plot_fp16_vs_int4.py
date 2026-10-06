"""
FP16 vs INT4 figures and tables for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

same_tokens: InfiniPot-V unchanged, the kept tokens stored in INT4 (--kept_kv_bits 4)
same_memory: the same KV bytes, INT4 keeps more tokens (--kv_bits 4)
For each: <name>.png / .pdf (KV memory and accuracy bars) and <name>_table.png. Numbers are the paired comparisons
of scripts/paired_compare.py; KV is the mean over questions.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FP16, INT4 = "#4C72B0", "#DD8452"  # blue / orange: distinct under color-vision deficiencies
INK = "#222222"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})

# (budget, pooling, FP16 acc, INT4 acc, p, FP16 KV MB, INT4 KV MB, FP16 tok/head, INT4 tok/head)
# Jobs (FP16 / INT4): 110007/110350, 109532/110351, 110136/110352, 110138/110353; same memory 110136/110137,
# 110138/110139
SAME_TOKENS = [
    ("6K", True, 62.8, 63.1, "0.52", 474, 134, "8.3K", "8.3K"),
    ("3K", True, 61.0, 61.7, "0.06", 246, 70, "4.3K", "4.3K"),
    ("6K", False, 62.2, 62.0, "0.66", 474, 134, "8.3K", "8.3K"),
    ("3K", False, 60.5, 60.6, "0.92", 246, 70, "4.3K", "4.3K"),
]
SAME_MEMORY = [
    ("6K", False, 62.2, 63.2, "0.07", 474, 421, "8.3K", "17.1K"),
    ("3K", False, 60.5, 62.5, "0.001", 246, 230, "4.3K", "10.5K"),
]


def bars(ax, labels, a, b, fmt, ylabel, ylim):
    x = np.arange(len(labels))
    w = 0.38
    for off, vals, color in ((-w / 2 - 0.01, a, FP16), (w / 2 + 0.01, b, INT4)):
        rects = ax.bar(x + off, vals, w, color=color, zorder=2)
        for r, v in zip(rects, vals):
            ax.annotate(fmt(v), (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, axis="x")
    ax.yaxis.grid(True, color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)


def label(budget, pooling, show_pooling):
    return f"{budget}\n{'Pool' if pooling else 'No pool'}" if show_pooling else budget


def figure(rows, out):
    show_pooling = len({r[1] for r in rows}) > 1
    mem_rows = [r for r in rows if r[1] == rows[0][1]]  # pooling does not change the KV size
    fig, (ax_mem, ax_acc) = plt.subplots(1, 2, figsize=(7, 2.4),
                                         gridspec_kw={"width_ratios": [len(mem_rows), len(rows)], "wspace": 0.3})
    bars(ax_mem, [r[0] for r in mem_rows], [r[5] for r in mem_rows], [r[6] for r in mem_rows],
         lambda v: f"{v:.0f}", "KV cache (MB)", (0, 540))
    bars(ax_acc, [label(r[0], r[1], show_pooling) for r in rows], [r[2] for r in rows], [r[3] for r in rows],
         lambda v: f"{v:.1f}", "Accuracy (%)", (0, 72))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FP16, INT4)]
    fig.legend(handles, ["FP16", "INT4"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}.png")


def table(rows, out, tokens):
    cols = ["Budget", "Pooling", "Acc FP16", "Acc INT4", "Δ", "p", "KV FP16", "KV INT4"]
    cells = [[r[0], "✓" if r[1] else "–", f"{r[2]:.1f}", f"{r[3]:.1f}", f"{r[3] - r[2]:+.1f}".replace("-", "−"), r[4],
              f"{r[5]} MB", f"{r[6]} MB"] for r in rows]
    if tokens:
        cols += ["Tok/head FP16", "Tok/head INT4"]
        for c, r in zip(cells, rows):
            c += [r[7], r[8]]
    fig, ax = plt.subplots(figsize=(0.75 * len(cols), 0.28 * (len(rows) + 1)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.auto_set_column_width(list(range(len(cols))))
    t.scale(1, 1.4)
    for (i, _), c in t.get_celld().items():
        # Booktabs: rules above and below the header and below the last row
        c.set_edgecolor(INK)
        c.set_linewidth(0.8)
        c.visible_edges = "TB" if i == 0 else ("B" if i == len(rows) else "")
        if i == 0:
            c.set_text_props(fontweight="bold")
    fig.savefig(f"{out}_table.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}_table.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, rows, tokens in (("fp16_vs_int4_same_tokens", SAME_TOKENS, False),
                               ("fp16_vs_int4_same_memory", SAME_MEMORY, True)):
        out = os.path.join(args.out, name)
        figure(rows, out)
        table(rows, out, tokens)


if __name__ == "__main__":
    main()
