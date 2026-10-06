"""
FP16 vs INT4 summary figure and table for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

fp16_vs_int4.png / .pdf: (a) accuracy vs KV cache, the 3K and 6K budgets of each method joined by a line
(also INT2 (FP16 budget)); (b) INT4 (FP16 budget) at 3K by how the extra tokens are chosen, FP16 3K dashed.
fp16_vs_int4_table.png: the same numbers with paired deltas (scripts/paired_compare.py).

- FP16: InfiniPot-V with adaptive pooling (paper setting; jobs 109532 / 110007).
- INT4: the same, kept tokens stored in INT4 (--kept_kv_bits 4; 110351 / 110350). KV is computed from
  the INT4 storage size.
- INT4 (FP16 budget): FP16's KV bytes, INT4 keeps more tokens (--kv_bits 4; 110139 / 110137). This path has no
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
    "INT4": ("#DD8452", "s", {"3K": (70, 61.7, 0.7, "0.06"), "6K": (134, 63.1, 0.3, "0.52")}),
    "INT4 (FP16 budget)": ("#55A868", "^", {"3K": (230, 62.5, 1.6, "0.02"), "6K": (421, 63.2, 0.4, "0.59")}),
}
# Figure only (not in the table): INT2 with the FP16 memory budget, no pooling (jobs 110266 / 110265)
FIGURE_ONLY = {
    "INT2 (FP16 budget)": ("#C44E52", "D", {"3K": (216, 53.8, None, None), "6K": (394, 58.8, None, None)}),
}

# (b) INT4 (FP16 budget) at 3K, the same 230 MB: the InfiniPot-V core plus extra tokens chosen by
# score (TaR + VaN over the whole budget, 110139), at random (randextra), or filling the emptiest 1-frame x 2x2 cells
# first, at random or by score within a cell (eviction-int4-int2-quantization worktree). None = still running.
EXTRA_3K = [
    ("By score", 62.5),
    ("Random", 61.7),
    ("Coverage, random", 62.5),
    ("Coverage, score", None),
]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)


def panel_tag(ax, tag):
    """(a) / (b) at the left edge of the axes and its tick labels"""
    fig = ax.figure
    fig.canvas.draw()
    left = ax.get_tightbbox(fig.canvas.get_renderer()).x0
    x = ax.transAxes.inverted().transform((left, 0))[0]
    ax.text(x, 1.04, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, fontweight="bold",
            color=INK)


def figure(out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.6})
    for method, (color, marker, pts) in {**METHODS, **FIGURE_ONLY}.items():
        xs = [pts[b][0] for b in BUDGETS]
        ys = [pts[b][1] for b in BUDGETS]
        ax.plot(xs, ys, color=color, linewidth=1.5, zorder=2)
        ax.scatter(xs, ys, s=36 if marker == "D" else 42, color=color, marker=marker, edgecolors="white",
                   linewidths=1.2, zorder=3, label=method)
        for b, x, y in zip(BUDGETS, xs, ys):
            # Above the points for the series that sits just over FP16, below otherwise
            dy = 10 if method == "INT4 (FP16 budget)" else -10
            ax.annotate(b, (x, y), xytext=(0, dy), textcoords="offset points", ha="center", va="center",
                        fontsize=7.5, color=INK)
    ax.set_xlim(0, 520)
    ax.set_ylim(52, 64.5)
    ax.set_yticks(range(54, 65, 2))
    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Accuracy (%)")
    style(ax)
    panel_tag(ax, "(a)")

    # (b): dot plot, same color and marker as INT4 (FP16 budget) in (a)
    color, marker, _ = METHODS["INT4 (FP16 budget)"]
    rows = [(name, acc) for name, acc in EXTRA_3K if acc is not None]
    ys = list(range(len(rows)))[::-1]
    bx.axvline(METHODS["FP16"][2]["3K"][1], color=METHODS["FP16"][0], linewidth=1.2, linestyle="--", zorder=1)
    bx.hlines(ys, 60.5, [acc for _, acc in rows], color="#D5D5D5", linewidth=0.8, zorder=1)
    bx.scatter([acc for _, acc in rows], ys, s=42, color=color, marker=marker, edgecolors="white", linewidths=1.2,
               zorder=3)
    for y, (_, acc) in zip(ys, rows):
        bx.annotate(f"{acc:.1f}", (acc, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK)
    bx.set_yticks(ys, [name for name, _ in rows])
    bx.set_ylim(-0.6, len(rows) - 0.4)
    bx.set_xlim(60.5, 63.5)
    bx.set_xticks([61, 62, 63])
    bx.set_xlabel("Accuracy (%)")
    bx.set_title("INT4 (FP16 budget), 3K", fontsize=8.5, color=INK)
    bx.tick_params(axis="y", length=0)
    style(bx)
    bx.grid(False, axis="y")
    panel_tag(bx, "(b)")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.97),
               handletextpad=0.3, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}.png")


def table(out):
    """Booktabs table drawn by hand: budget headers spanning Acc / Memory, with a rule under each"""
    base = METHODS["FP16"][2]
    rows = []
    for method, (_, _, pts) in METHODS.items():
        row = [method]
        for b in BUDGETS:
            kv, acc, delta, _ = pts[b]
            if delta is None:
                row += [f"{acc:.1f}", f"{kv}"]
            else:
                row += [f"{acc:.1f} ({delta:+.1f})".replace("-", "−"), f"{kv} ({kv / base[b][0]:.2f}×)"]
        rows.append(row)

    widths = [1.45, 0.95, 1.1, 0.95, 1.1]  # inches
    x_edges = [0.05]
    for w in widths:
        x_edges.append(x_edges[-1] + w)
    centers = [(a + b) / 2 for a, b in zip(x_edges, x_edges[1:])]
    row_h, pad = 0.23, 0.06
    height = row_h * (2 + len(rows)) + 2 * pad
    width = x_edges[-1] + 0.05
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def rule(y, x0=x_edges[0], x1=x_edges[-1], lw=0.9):
        ax.plot([x0, x1], [y, y], color=INK, linewidth=lw, solid_capstyle="butt")

    def text(x, y, s, **kw):
        ax.text(x, y, s, va="center", fontsize=8.5, color=INK, **kw)

    top = height - pad
    rule(top)
    y = top - row_h / 2
    text(x_edges[0] + 0.05, y - row_h / 2, "Method", ha="left", fontweight="bold")
    for i, b in enumerate(BUDGETS):
        x0, x1 = x_edges[1 + 2 * i], x_edges[3 + 2 * i]
        text((x0 + x1) / 2, y, b, ha="center", fontweight="bold")
        rule(top - row_h, x0 + 0.08, x1 - 0.08, lw=0.5)  # cmidrule
    y -= row_h
    for i in range(len(BUDGETS)):
        text(centers[1 + 2 * i], y, "Acc. (%)", ha="center", fontweight="bold")
        text(centers[2 + 2 * i], y, "Memory (MB)", ha="center", fontweight="bold")
    rule(top - 2 * row_h, lw=0.5)
    for r in rows:
        y -= row_h
        text(x_edges[0] + 0.05, y, r[0], ha="left")
        for j, v in enumerate(r[1:], start=1):
            text(centers[j], y, v, ha="center")
    rule(top - (2 + len(rows)) * row_h)
    fig.savefig(f"{out}_table.png", dpi=300)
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
