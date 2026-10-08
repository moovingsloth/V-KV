"""
FP16 vs INT4 summary figure and table for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

fp16_vs_int4_memory_3k.png / _6k.png (and .pdf): accuracy vs KV cache at one budget for FP16, INT4 and INT2
(min-max and OSCAR), all without adaptive pooling; color = quantizer, square = FP16's tokens, triangle = FP16's
memory budget.
fp16_vs_int4_extra.png / .pdf: 3K, FP16 baseline and INT4 (FP16 budget) with extra tokens by InfiniPot-V or at
random.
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
BUDGETS = ("3K", "6K")  # the pooled table
MEMORY_BUDGETS = ("3K", "6K", "12K")  # the no-pooling figures and duration table (12K: FP16 and INT4 only)
# method: (color, marker, {budget: (KV MB, accuracy %, paired Δ vs FP16, McNemar p)})
METHODS = {
    "FP16": ("#4C72B0", "o", {"3K": (246, 61.0, None, None), "6K": (474, 62.8, None, None)}),
    "INT4": ("#DD8452", "s", {"3K": (70, 61.7, 0.7, "0.06"), "6K": (134, 63.1, 0.3, "0.52")}),
    "INT4 (FP16 budget)": ("#DD8452", "^", {"3K": (230, 62.5, 1.6, "0.02"), "6K": (421, 63.2, 0.4, "0.59")}),
}
# Memory figure: every method without adaptive pooling, the setting all of them were run in
# (name: color = quantizer, marker = circle FP16 / square FP16's tokens / triangle FP16's memory budget,
#  {budget: (KV MB, accuracy %)})
# FP16 110138 / 110136; INT4 110353 / 110352; INT4 (FP16 budget) 110139 / 110137; INT2 (FP16 budget, min-max)
# 110266 / 110265; INT2 + OSCAR (same tokens, fake quantization, KV = INT2 storage size; key-centered OSCAR) and
# INT2 + OSCAR (FP16 budget): cmp_oscar_fq2_* / cmp_oscar_int2_* in the 2bit-quantization-submodule worktree
MEMORY_SERIES = {
    "FP16": ("#4C72B0", "o", {"3K": (246, 60.5), "6K": (474, 62.2), "12K": (828, 62.7)}),
    "INT4": ("#DD8452", "s", {"3K": (70, 60.6), "6K": (134, 62.0), "12K": (234, 62.4)}),
    # Memory estimated with every vision token in INT2 (see TOKEN_MATCHED); accuracy from the run that kept the
    # recent and last-block frames in FP16
    "INT2 + OSCAR": ("#8172B3", "s", {"3K": (39, 60.0), "6K": (75, 60.7)}),
    "INT4 (FP16 budget)": ("#DD8452", "^", {"3K": (230, 62.5), "6K": (421, 63.2), "12K": (755, 63.0)}),
    "INT2 (FP16 budget)": ("#C44E52", "^", {"3K": (216, 53.8), "6K": (394, 58.8)}),
    "INT2 + OSCAR (FP16 budget)": ("#8172B3", "^", {"3K": (216, 61.3), "6K": (394, 62.4)}),
}

# Line figure (fp16_vs_int4_memory): the same runs, both budgets in one plot, legend ordered FP16, then FP16's tokens (INT4, INT2 + OSCAR), then FP16's budget
# (name: color, marker, dashed = FP16 memory budget, {budget: (KV MB, accuracy %)})
LINE_SERIES = {
    "FP16": ("#4C72B0", "o", False, MEMORY_SERIES["FP16"][2]),
    "INT4": ("#DD8452", "s", False, MEMORY_SERIES["INT4"][2]),
    "INT2 + OSCAR": ("#8172B3", "s", False, MEMORY_SERIES["INT2 + OSCAR"][2]),
    "INT4 (FP16 budget)": ("#55A868", "^", True, MEMORY_SERIES["INT4 (FP16 budget)"][2]),
    "INT2 (FP16 budget)": ("#C44E52", "D", True, MEMORY_SERIES["INT2 (FP16 budget)"][2]),
    "INT2 + OSCAR (FP16 budget)": ("#937860", "^", True, MEMORY_SERIES["INT2 + OSCAR (FP16 budget)"][2]),
}

# Duration table (fp16_vs_int4_duration_table): the LINE_SERIES runs (no pooling), Video-MME accuracy per duration
# {budget: {method: (KV MB, short, medium, long, avg)}}, recomputed from each run's results.json (2700 questions)
DURATION = {
    "3K": {
        "FP16": (246, 72.7, 57.8, 51.1, 60.5),
        "INT4": (70, 72.6, 58.8, 50.4, 60.6),
        "INT2 + OSCAR": (39, 72.4, 57.9, 49.8, 60.0),
        "INT4 (FP16 budget)": (230, 74.2, 60.3, 53.0, 62.5),
        "INT2 (FP16 budget)": (216, 67.8, 50.2, 43.4, 53.8),
        "INT2 + OSCAR (FP16 budget)": (216, 74.4, 58.6, 50.9, 61.3),
    },
    "6K": {
        "FP16": (474, 74.4, 60.7, 51.4, 62.2),
        "INT4": (134, 74.2, 60.4, 51.3, 62.0),
        "INT2 + OSCAR": (75, 74.1, 56.3, 51.8, 60.7),
        "INT4 (FP16 budget)": (421, 74.4, 62.4, 52.7, 63.2),
        "INT2 (FP16 budget)": (394, 72.8, 55.9, 47.7, 58.8),
        "INT2 + OSCAR (FP16 budget)": (394, 73.6, 60.6, 53.0, 62.4),
    },
    "12K": {
        "FP16": (828, 74.7, 61.3, 52.1, 62.7),
        "INT4": (234, 74.4, 60.8, 52.1, 62.4),
        "INT4 (FP16 budget)": (755, 74.4, 62.0, 52.6, 63.0),
    },
}

# (b) INT4 (FP16 budget) at 3K, the same 230 MB: the tokens beyond the InfiniPot-V core chosen by TaR + VaN over the
# whole budget (110139) or at random (randextra, eviction-int4-int2-quantization worktree)
EXTRA_3K = [
    ("CTR + OQM", 62.5),
    ("random", 61.7),
]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}.png")


def figure_lines(out):
    """Accuracy vs KV memory; each method's 3K (left) and 6K (right) budgets joined by a line, dashed for the
    methods given FP16's memory budget"""
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for method, (color, marker, dashed, pts) in LINE_SERIES.items():
        xs = [pts[b][0] for b in MEMORY_BUDGETS if b in pts]
        ys = [pts[b][1] for b in MEMORY_BUDGETS if b in pts]
        linestyle = (0, (4, 2)) if dashed else "-"
        ax.plot(xs, ys, color=color, linewidth=1.4, linestyle=linestyle, zorder=2)
        ax.scatter(xs, ys, s=34 if marker == "D" else 40, color=color, marker=marker, edgecolors="white",
                   linewidths=1.0, zorder=3)
        ax.plot([], [], color=color, marker=marker, markersize=6, markeredgecolor="white", linestyle=linestyle,
                linewidth=1.4, label=method)
    ax.set_xlim(0, 880)
    ax.set_ylim(53, 64)
    ax.set_yticks(range(54, 65, 2))
    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Accuracy (%)")
    style(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=2.4, handletextpad=0.5)
    save(fig, out)


def figure_budget(out, budget):
    """Accuracy vs KV memory at one budget, one point per method (no lines: only 3K and 6K were measured)"""
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for method, (color, marker, pts) in MEMORY_SERIES.items():
        if budget not in pts:
            continue
        x, y = pts[budget]
        ax.scatter(x, y, s=62 if marker == "^" else 48, color=color, marker=marker, edgecolors="white", linewidths=1.0, zorder=3,
                   label=method)
    ax.set_xlim(0, {"3K": 270, "6K": 520, "12K": 880}[budget])
    ax.set_ylim(53, 64)
    ax.set_yticks(range(54, 65, 2))
    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Low-bit KV cache: token-matched vs. memory-matched\n({budget}-token budget)", fontsize=9,
                 color=INK)
    style(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3)
    save(fig, out)


def figure_extra(out):
    """3K: FP16 baseline on top, then INT4 (FP16 budget) by how the extra tokens are chosen (colors and markers as in
    figure_memory)"""
    fp16_color, fp16_marker, fp16 = METHODS["FP16"]
    color, marker, _ = METHODS["INT4 (FP16 budget)"]
    rows = [("FP16, CTR + OQM (baseline)", fp16["3K"][1], fp16_color, fp16_marker)]
    rows += [(f"INT4, {name}", acc, color, marker) for name, acc in EXTRA_3K]
    fig, ax = plt.subplots(figsize=(3.2, 1.8))
    ys = list(range(len(rows)))[::-1]
    ax.hlines(ys, 60.5, [r[1] for r in rows], color="#D5D5D5", linewidth=0.8, zorder=1)
    for y, (_, acc, c, m) in zip(ys, rows):
        ax.scatter(acc, y, s=42, color=c, marker=m, edgecolors="white", linewidths=1.2, zorder=3)
        ax.annotate(f"{acc:.1f}", (acc, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(60.5, 63.5)
    ax.set_xticks([61, 62, 63])
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Selection of additional INT4 tokens: CTR + OQM vs. random\n(memory-matched, 3K-token budget)", fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)
    style(ax)
    ax.grid(False, axis="y")
    save(fig, out)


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


# Duration table groups: setting label and the methods (DURATION keys) shown under their short names
DURATION_GROUPS = [
    ("Baseline", [("FP16", "FP16")]),
    ("Token-matched", [("INT4", "INT4"), ("INT2 + OSCAR", "INT2 + OSCAR")]),
    ("Memory-matched", [("INT4 (FP16 budget)", "INT4"), ("INT2 (FP16 budget)", "INT2"),
                        ("INT2 + OSCAR (FP16 budget)", "INT2 + OSCAR")]),
]


def duration_table(out):
    """Booktabs table: per budget, each method's KV memory and accuracy on short / medium / long videos, grouped
    into the FP16 baseline, token-matched (FP16's tokens) and memory-matched (FP16's KV memory) methods; the best
    value of each accuracy column per budget in bold"""
    cols = ["Budget", "Setting", "Method", "Memory (MB)", "Short", "Medium", "Long", "Avg."]
    widths = [0.6, 1.15, 1.05, 0.95, 0.65, 0.7, 0.6, 0.6]  # inches
    n_left = 3  # left-aligned columns
    x_edges = [0.05]
    for w in widths:
        x_edges.append(x_edges[-1] + w)
    centers = [(a + b) / 2 for a, b in zip(x_edges, x_edges[1:])]
    n_rows = sum(len(v) for v in DURATION.values())
    row_h, pad = 0.22, 0.06
    height = row_h * (1 + n_rows) + 2 * pad
    width = x_edges[-1] + 0.05
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def rule(y, lw, x0=x_edges[0], color=INK):
        ax.plot([x0, x_edges[-1]], [y, y], color=color, linewidth=lw, solid_capstyle="butt")

    def cell(j, y, text, **kw):
        if j < n_left:
            ax.text(x_edges[j] + 0.05, y, text, ha="left", va="center", fontsize=8.5, color=INK, **kw)
        else:
            ax.text(centers[j], y, text, ha="center", va="center", fontsize=8.5, color=INK, **kw)

    top = height - pad
    rule(top, 0.9)
    for j, c in enumerate(cols):
        cell(j, top - row_h / 2, c, fontweight="bold")
    y = top - row_h
    rule(y, 0.5)
    for i, (budget, rows) in enumerate(DURATION.items()):
        # Best of each accuracy column (short, medium, long, avg) within the budget; ties are all bold
        best = [max(v[c] for v in rows.values()) for c in range(1, 5)]
        cell(0, y - row_h / 2, budget)
        groups = [(setting, [(key, name) for key, name in methods if key in rows])
                  for setting, methods in DURATION_GROUPS]
        for g, (setting, methods) in enumerate([grp for grp in groups if grp[1]]):  # 12K: FP16 and INT4 only
            if g > 0:
                rule(y, 0.4, x0=x_edges[1], color="#BBBBBB")  # light rule between the settings of a budget
            for k, (key, name) in enumerate(methods):
                kv, *accs = rows[key]
                yc = y - row_h * (k + 0.5)
                if k == 0:
                    cell(1, yc, setting)
                cell(2, yc, name)
                cell(3, yc, f"{kv}")
                for j, a in enumerate(accs, start=4):
                    cell(j, yc, f"{a:.1f}", fontweight="bold" if a == best[j - 4] else "normal")
            y -= row_h * len(methods)
        rule(y, 0.9 if i == len(DURATION) - 1 else 0.5)
    fig.savefig(f"{out}_duration_table.png", dpi=300)
    plt.close(fig)
    print(f"{out}_duration_table.png")


# Token-matched table (fp16_vs_int4_token_matched_table): every kept vision token in INT, no FP16 window. INT4 is
# measured (keptint4_nopool_*, 144 B per token and head: 4-bit codes, fp16 scale / zero per 64). INT2 + OSCAR is
# estimated from cmp_oscar_fq2_* (which kept the recent and last-block frames in FP16) with every vision token at
# 80 B (2-bit codes, fp32 scale / zero per row); no positions in either. Means over the 2700 questions.
# {budget: [(method, vision tokens / head, INT tokens / head, FP16 tokens / head, KV MB, estimated)]}
TOKEN_MATCHED = {
    "3K": [("INT4", 4267, 4267, 0, 70, False), ("INT2 + OSCAR", 4267, 4267, 0, 39, True)],
    "6K": [("INT4", 8254, 8254, 0, 134, False), ("INT2 + OSCAR", 8254, 8254, 0, 75, True)],
}


def token_matched_table(out):
    """Booktabs table: token-matched INT4 and INT2 + OSCAR with every vision token in INT"""
    cols = ["Budget", "Method", "Vision tokens / head", "Stored in INT", "Kept in FP16", "Memory (MB)"]
    widths = [0.6, 1.15, 1.4, 1.2, 1.05, 0.95]  # inches
    n_left = 2
    x_edges = [0.05]
    for w in widths:
        x_edges.append(x_edges[-1] + w)
    centers = [(a + b) / 2 for a, b in zip(x_edges, x_edges[1:])]
    n_rows = sum(len(v) for v in TOKEN_MATCHED.values())
    row_h, pad = 0.22, 0.06
    height = row_h * (1 + n_rows) + 2 * pad
    width = x_edges[-1] + 0.05
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def rule(y, lw):
        ax.plot([x_edges[0], x_edges[-1]], [y, y], color=INK, linewidth=lw, solid_capstyle="butt")

    def cell(j, y, text, **kw):
        if j < n_left:
            ax.text(x_edges[j] + 0.05, y, text, ha="left", va="center", fontsize=8.5, color=INK, **kw)
        else:
            ax.text(centers[j], y, text, ha="center", va="center", fontsize=8.5, color=INK, **kw)

    top = height - pad
    rule(top, 0.9)
    for j, c in enumerate(cols):
        cell(j, top - row_h / 2, c, fontweight="bold")
    y = top - row_h
    rule(y, 0.5)
    for i, (budget, rows) in enumerate(TOKEN_MATCHED.items()):
        for k, (method, vis, n_int, n_fp, kv, est) in enumerate(rows):
            yc = y - row_h * (k + 0.5)
            if k == 0:
                cell(0, yc, budget)
            cell(1, yc, method)
            cell(2, yc, f"{vis:,}")
            cell(3, yc, f"{n_int:,} ({100 * n_int / vis:.0f}%)")
            cell(4, yc, f"{n_fp:,}")
            cell(5, yc, f"{kv}")
        y -= row_h * len(rows)
        rule(y, 0.9 if i == len(TOKEN_MATCHED) - 1 else 0.5)
    fig.savefig(f"{out}_token_matched_table.png", dpi=300)
    plt.close(fig)
    print(f"{out}_token_matched_table.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "fp16_vs_int4")
    figure_lines(f"{out}_memory")
    for budget in MEMORY_BUDGETS:
        figure_budget(f"{out}_memory_{budget.lower()}", budget)
    figure_extra(f"{out}_extra")
    table(out)
    duration_table(out)
    token_matched_table(out)


if __name__ == "__main__":
    main()
