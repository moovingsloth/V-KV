"""
INT4 at FP16 memory: how the extra tokens are chosen, against the FP16 baseline (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_int4_extra_selection.py [--out docs/figures]

int4_extra_selection.png / .pdf: bars of accuracy per method, one panel per budget (rows; 3K only, where the coverage runs exist) and Video-MME
duration (columns: Short, Medium, Long, Avg), Full KV as a reference line. The y axes do not start at zero (the
differences are about one point); every column spans the same number of points, so gaps compare across columns. int4_extra_selection_table.png: the same numbers, with Full KV as the first row and the
best compressed method per column in bold.

Every INT4 row holds the FP16 budget's KV bytes and about 2.5x FP16's tokens (--kv_bits 4, no adaptive pooling).
They differ only in which tokens beyond the InfiniPot-V core (what FP16 eviction keeps in the same bytes) are kept:
by the InfiniPot-V score or at random. Each INT4 row shows the coverage variant (empty spatiotemporal cells filled
first, infinipot-v-coverage / -coverage-rand) where it was run, otherwise the variant without coverage.
The FP16 baseline is InfiniPot-V with or without adaptive pooling, whichever has the higher average (pooling, the
paper setting, at both budgets); the same run is used for every duration. Accuracies are computed from each run's
per-question results; a run that is missing or unfinished is drawn as "not run" / "running".
"""

import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

WT = "/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees"
QWEN2 = "results/ovu/Qwen2-VL-7B-Instruct"
REPRO = f"{WT}/videomme-paper-repro/{QWEN2}"
ENV = f"{WT}/rtx3090-environment-setup-f63390/{QWEN2}"
HERE = f"{WT}/eviction-int4-int2-quantization-f17971/{QWEN2}"
N_QUESTIONS = 2700

INK, MUTED, GRID = "#222222", "#6B6B6B", "#E5E5E5"
FP16_COLOR, INT4_COLOR = "#4C72B0", "#DD8452"  # as in scripts/plot_fp16_vs_int4.py
BUDGETS = ("3K",)  # the coverage runs exist at 3K only
DURATIONS = ("short", "medium", "long", None)  # None: all questions
DURATION_NAMES = {"short": "Short", "medium": "Medium", "long": "Long", None: "Avg."}
FULL_KV = f"{ENV}/paper_fullkv"
FULL_KV_LABEL = "Full KV (50K)"
# Row names in the table: InfiniPot-V spelled out as its two scores
TABLE_NAMES = {"FP16, InfiniPot-V": "FP16, InfiniPot-V (TaR + VaN)", "INT4, InfiniPot-V": "INT4, InfiniPot-V (TaR + VaN)"}  # up to 384 frames x 130 tokens = 49,920 vision tokens
# (label, group, color, marker, filled, {budget: run dir, a list of run dirs of which the most accurate is shown, or
#  a Prefer of run dirs of which the first finished one is shown})
class Prefer(tuple):
    """Run dirs in order of preference: the first finished one is shown"""


COVERAGE_RUNS = (f"{HERE}/cmp_int4_coverage_3kf", f"{HERE}/cmp_int4_covrand_3kf")
ROWS = [
    # With and without adaptive pooling; pooling (the paper setting) is the more accurate at both budgets
    ("FP16, InfiniPot-V", "FP16", FP16_COLOR, "o", True,
     {"3K": [f"{ENV}/paper_ipv_3k_frames", f"{REPRO}/cmp_fp16_nopool_3kf"],
      "6K": [f"{ENV}/paper_ipv_6k_frames", f"{REPRO}/cmp_fp16_nopool_6kf"]}),
    ("INT4, InfiniPot-V", "INT4", INT4_COLOR, "^", True,
     {"3K": Prefer([f"{HERE}/cmp_int4_coverage_3kf", f"{REPRO}/cmp_int4_3kf"]),
      "6K": Prefer([f"{HERE}/cmp_int4_coverage_6kf", f"{REPRO}/cmp_int4_6kf"])}),
    ("INT4, random", "INT4", INT4_COLOR, "^", False,
     {"3K": Prefer([f"{HERE}/cmp_int4_covrand_3kf", f"{HERE}/cmp_int4_randextra_3kf"]),
      "6K": Prefer([f"{HERE}/cmp_int4_covrand_6kf", f"{REPRO}/cmp_int4_randextra_6kf"])}),
]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})


def load(run_dir):
    """[(correct, duration)] per question, the number of finished questions if unfinished, or None if absent"""
    if run_dir is None:
        return None
    rows = []
    merged = os.path.join(run_dir, "results.json")
    if os.path.exists(merged):
        with open(merged) as f:
            rows = json.load(f)["results"]
    else:
        for path in glob.glob(os.path.join(run_dir, "shards", "*", "partial.jsonl")):
            with open(path) as f:
                rows += [json.loads(line) for line in f if line.strip()]
    if len(rows) < N_QUESTIONS:
        return len(rows) or None
    return [(bool(r["is_correct"]), r["duration"]) for r in rows]


def accuracy(res, duration=None):
    hits = [c for c, d in res if duration is None or d == duration]
    return 100 * sum(hits) / len(hits)


def load_best(run_dirs):
    """(results, run dir) of `run_dirs`: a run dir, a list (highest average) or a Prefer (first finished)"""
    if run_dirs is None or isinstance(run_dirs, str):
        return load(run_dirs), run_dirs
    loaded = [(load(d), d) for d in run_dirs]
    finished = [x for x in loaded if isinstance(x[0], list)]
    if not finished:  # report the progress of an unfinished preferred run, if any
        return next(((r, d) for r, d in loaded if r is not None), (None, None))
    if isinstance(run_dirs, Prefer):
        return finished[0]
    return max(finished, key=lambda x: accuracy(x[0]))


def collect():
    """{(label, budget): results}, the (label, budget) cells taken from coverage runs, Full KV results"""
    data, coverage = {}, set()
    for label, *_, runs in ROWS:
        for b in BUDGETS:
            data[label, b], used = load_best(runs.get(b))
            if used in COVERAGE_RUNS and isinstance(data[label, b], list):
                coverage.add((label, b))
    full = load(FULL_KV)
    return data, coverage, (full if isinstance(full, list) else None)


def y_ranges(data, full):
    """Per duration (lo, hi) covering every value and Full KV, all with the same span"""
    spans = {}
    for d in DURATIONS:
        vals = [accuracy(r, d) for r in data.values() if isinstance(r, list)]
        if full:
            vals.append(accuracy(full, d))
        spans[d] = (min(vals), max(vals))
    width = max(hi - lo for lo, hi in spans.values()) + 3.0  # headroom for the value labels
    return {d: (math.floor(lo - 1.5), math.floor(lo - 1.5) + width) for d, (lo, hi) in spans.items()}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def figure(out, data, full):
    """Bars per budget (rows) and duration (columns). Accuracy differences are about one point at 51-75 %, so
    each column's y axis starts near its data (the same span in every column) instead of at zero."""
    ranges = y_ranges(data, full)
    fig, axes = plt.subplots(len(BUDGETS), len(DURATIONS), figsize=(8.0, 0.4 + 2.1 * len(BUDGETS)), squeeze=False,
                             gridspec_kw={"wspace": 0.28, "hspace": 0.18})
    xs = range(len(ROWS))
    for i, b in enumerate(BUDGETS):
        for j, d in enumerate(DURATIONS):
            ax = axes[i, j]
            y0, y1 = ranges[d]
            for x, (label, _, color, _, filled, _) in zip(xs, ROWS):
                res = data[label, b]
                if not isinstance(res, list):
                    ax.text(x, y0 + 0.3, "not run" if res is None else "running", ha="center", va="bottom",
                            rotation=90, fontsize=7, color=MUTED, style="italic")
                    continue
                acc = accuracy(res, d)
                ax.bar(x, acc - y0, bottom=y0, width=0.72, color=color if filled else "white", edgecolor=color,
                       linewidth=1.2, hatch=None if filled else "////", zorder=2)
                ax.text(x, acc + 0.15, f"{acc:.1f}", ha="center", va="bottom", fontsize=7, color=INK, zorder=4,
                        bbox={"fc": "white", "ec": "none", "pad": 1.2})
            if full:
                ax.axhline(accuracy(full, d), color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=3)
            ax.set_ylim(y0, y1)
            ax.set_xlim(-0.6, len(ROWS) - 0.4)
            ax.set_xticks([])
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
            if i == 0:
                ax.set_title(DURATION_NAMES[d], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{b}-token budget\nAccuracy (%)" if len(BUDGETS) > 1 else "Accuracy (%)",
                              fontsize=8.5)
            style(ax)
    handles = [Patch(facecolor=FP16_COLOR, edgecolor=FP16_COLOR, label="FP16, InfiniPot-V"),
               Patch(facecolor=INT4_COLOR, edgecolor=INT4_COLOR, label="INT4, InfiniPot-V"),
               Patch(facecolor="white", edgecolor=INT4_COLOR, hatch="////", label="INT4, random"),
               Line2D([], [], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label=FULL_KV_LABEL)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.05 if len(BUDGETS) > 1 else -0.13),
               handletextpad=0.4, columnspacing=1.4)
    fig.suptitle("INT4 KV extra-token selection (Video-MME, Qwen2-VL-7B)", fontsize=10, color=INK,
                 y=1.04 if len(BUDGETS) > 1 else 1.06)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out}.png")


def table(out, data, coverage, full):
    """Short / Medium / Long / Avg. per budget; Full KV on top, the best compressed method per column in bold"""
    names = [FULL_KV_LABEL] + [r[0] for r in ROWS]
    cells = {}
    for b in BUDGETS:
        for d in DURATIONS:
            col = {}
            for label, *_ in ROWS:
                res = data[label, b]
                col[label] = accuracy(res, d) if isinstance(res, list) else ("—" if res is None else "running")
            if full:
                col[FULL_KV_LABEL] = accuracy(full, d)
            nums = [v for k, v in col.items() if k != FULL_KV_LABEL and isinstance(v, float)]
            best = max(nums) if nums else None
            for k, v in col.items():
                cells[k, b, d] = (f"{v:.1f}" if isinstance(v, float) else v,
                                  k != FULL_KV_LABEL and isinstance(v, float) and round(v, 1) == round(best, 1))

    widths = [2.6] + [0.62] * (len(BUDGETS) * len(DURATIONS))
    edges = [0.05]
    for w in widths:
        edges.append(edges[-1] + w)
    centers = [(a + c) / 2 for a, c in zip(edges, edges[1:])]
    row_h, pad = 0.23, 0.06
    height = row_h * (2 + len(names)) + 2 * pad
    width = edges[-1] + 0.05
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def rule(y, a=edges[0], c=edges[-1], lw=0.9):
        ax.plot([a, c], [y, y], color=INK, linewidth=lw, solid_capstyle="butt")

    def text(x, y, s, **kw):
        ax.text(x, y, s, **{"va": "center", "fontsize": 8.5, "color": INK, **kw})

    top = height - pad
    rule(top)
    y = top - row_h / 2
    text(edges[0] + 0.05, y - row_h / 2, "Method", ha="left", fontweight="bold")
    n = len(DURATIONS)
    for i, b in enumerate(BUDGETS):
        a, c = edges[1 + n * i], edges[1 + n * (i + 1)]
        text((a + c) / 2, y, b, ha="center", fontweight="bold")
        rule(top - row_h, a + 0.08, c - 0.08, lw=0.5)
    y -= row_h
    for i in range(len(BUDGETS)):
        for j, d in enumerate(DURATIONS):
            text(centers[1 + n * i + j], y, DURATION_NAMES[d], ha="center", fontweight="bold")
    rule(top - 2 * row_h, lw=0.5)
    n_fp16 = sum(r[1] == "FP16" for r in ROWS)
    for r, name in enumerate(names):
        y -= row_h
        text(edges[0] + 0.05, y, TABLE_NAMES.get(name, name), ha="left",
             **({"color": MUTED} if name == FULL_KV_LABEL else {}))
        for i, b in enumerate(BUDGETS):
            for j, d in enumerate(DURATIONS):
                s, bold = cells.get((name, b, d), ("—", False))
                kw = {"color": MUTED} if name == FULL_KV_LABEL or not s[0].isdigit() else {}
                text(centers[1 + n * i + j], y, s, ha="center", fontweight="bold" if bold else "normal", **kw)
        if r in (0, n_fp16):  # Full KV | FP16 baseline | INT4 rows
            rule(y - row_h / 2, lw=0.4)
    rule(top - (2 + len(names)) * row_h)
    fig.savefig(f"{out}_table.png", dpi=300)
    plt.close(fig)
    print(f"{out}_table.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data, coverage, full = collect()
    for (label, b), res in data.items():
        if isinstance(res, list):
            print(f"{b} {label:18s} {'coverage' if (label, b) in coverage else '        '} " + " ".join(f"{DURATION_NAMES[d]} {accuracy(res, d):.1f}" for d in DURATIONS))
    out = os.path.join(args.out, "int4_extra_selection")
    figure(out, data, full)
    table(out, data, coverage, full)


if __name__ == "__main__":
    main()
