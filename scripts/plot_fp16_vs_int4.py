"""
FP16 vs INT4 summary figure and table for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

fp16_vs_int4.png / .pdf: accuracy vs KV cache, the 3K and 6K budgets of each method joined by a line.
fp16_vs_int4_table.png: the same numbers with paired deltas (scripts/paired_compare.py).

- FP16: InfiniPot-V with adaptive pooling (paper setting; jobs 109532 / 110007).
- INT4, same tokens: the same, kept tokens stored in INT4 (--kept_kv_bits 4; 110351 / 110350). KV is computed from
  the INT4 storage size.
- INT4, same memory: FP16's KV bytes, INT4 keeps more tokens (--kv_bits 4; 110139 / 110137). This path has no
  adaptive pooling, so it runs without it.
KV is the mean over questions.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#222222"
BUDGETS = ("3K", "6K")
# method: (color, marker, {budget: (KV MB, accuracy %, paired Δ vs FP16, McNemar p)})
METHODS = {
    "FP16": ("#4C72B0", "o", {"3K": (246, 61.0, None, None), "6K": (474, 62.8, None, None)}),
    "INT4, same tokens": ("#DD8452", "s", {"3K": (70, 61.7, 0.7, "0.06"), "6K": (134, 63.1, 0.3, "0.52")}),
    "INT4, same memory": ("#55A868", "^", {"3K": (230, 62.5, 1.6, "0.02"), "6K": (421, 63.2, 0.4, "0.59")}),
}

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def figure(out):
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    for method, (color, marker, pts) in METHODS.items():
        xs = [pts[b][0] for b in BUDGETS]
        ys = [pts[b][1] for b in BUDGETS]
        ax.plot(xs, ys, color=color, linewidth=1.5, zorder=2)
        ax.scatter(xs, ys, s=42, color=color, marker=marker, edgecolors="white", linewidths=1.2, zorder=3,
                   label=method)
        for b, x, y in zip(BUDGETS, xs, ys):
            ax.annotate(b, (x, y), xytext=(0, -10), textcoords="offset points", ha="center", va="center",
                        fontsize=7.5, color=INK)
    ax.set_xlim(0, 520)
    ax.set_ylim(60, 64)
    ax.set_yticks(range(60, 65))
    ax.set_xlabel("KV cache (MB)")
    ax.set_ylabel("Accuracy (%)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}.png")


def table(out):
    cols = ["Method", "3K Acc", "3K KV (MB)", "6K Acc", "6K KV (MB)"]
    base = METHODS["FP16"][2]
    cells = []
    for method, (_, _, pts) in METHODS.items():
        row = [method]
        for b in BUDGETS:
            kv, acc, delta, _ = pts[b]
            if delta is None:
                row += [f"{acc:.1f}", f"{kv}"]
            else:
                row += [f"{acc:.1f} ({delta:+.1f})".replace("-", "−"), f"{kv} ({kv / base[b][0]:.2f}×)"]
        cells.append(row)
    fig, ax = plt.subplots(figsize=(5.5, 0.3 * (len(cells) + 1)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.auto_set_column_width(list(range(len(cols))))
    t.scale(1, 1.4)
    for (i, j), c in t.get_celld().items():
        # Booktabs: rules above and below the header and below the last row
        c.set_edgecolor(INK)
        c.set_linewidth(0.8)
        c.visible_edges = "TB" if i == 0 else ("B" if i == len(cells) else "")
        if i == 0:
            c.set_text_props(fontweight="bold")
        if j == 0:
            c.set_text_props(ha="left")
    fig.savefig(f"{out}_table.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}_table.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "fp16_vs_int4")
    figure(out)
    table(out)


if __name__ == "__main__":
    main()
