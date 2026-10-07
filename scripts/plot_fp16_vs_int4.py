"""
FP16 vs INT4 summary figure and table for docs/int4_vs_fp16_eviction.md (Video-MME, Qwen2-VL-7B, 2700 questions)

    python scripts/plot_fp16_vs_int4.py [--out docs/figures]

fp16_vs_int4_memory_3k.png / _6k.png (and .pdf): accuracy vs KV cache at one budget for FP16, INT4 and INT2
(min-max and OSCAR), all without adaptive pooling; color = quantizer, square = FP16's tokens, triangle = FP16's
memory budget.
fp16_vs_int4_efficiency: prefill / decode time per question, questions per minute and peak GPU memory of the same
runs relative to FP16 (mean of the 3K and 6K ratios) in one chart, methods on the x axis
(3K, 6K), without the runs whose quantization is simulated on an FP16 cache (their latency is FP16 latency).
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
BUDGETS = ("3K", "6K")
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
# Order (legends, bars): FP16, then INT4, then INT2, with OSCAR after plain INT2
MEMORY_SERIES = {
    "FP16": ("#4C72B0", "o", {"3K": (246, 60.5), "6K": (474, 62.2)}),
    "INT4": ("#DD8452", "s", {"3K": (70, 60.6), "6K": (134, 62.0)}),
    "INT4 (FP16 budget)": ("#DD8452", "^", {"3K": (230, 62.5), "6K": (421, 63.2)}),
    "INT2 (FP16 budget)": ("#C44E52", "^", {"3K": (216, 53.8), "6K": (394, 58.8)}),
    "INT2 + OSCAR": ("#8172B3", "s", {"3K": (84, 60.0), "6K": (190, 60.7)}),
    "INT2 + OSCAR (FP16 budget)": ("#8172B3", "^", {"3K": (216, 61.3), "6K": (394, 62.4)}),
}
# Efficiency of the same runs over the 2700 questions,
# {budget: (prefill s, decode ms, questions / min, peak GiB, KV compression ratio)}:
# mean prefill (vision encoder, block prefill and compressions) and decode (the whole answer, one option letter) time;
# throughput = questions / total inference time on one RTX 3090 (video loading excluded); peak = max over questions
# of torch.cuda.max_memory_allocated (15.45 GiB weights included); compression ratio = FP16 size of the cached tokens
# (57344 B per token over all layers, K and V) / actual KV bytes, recent FP16 frames, system tokens and quantization
# metadata included. The simulated runs have prefill and decode only.
LATENCY = {
    "FP16": {"3K": (15.5, 74, 3.85, 18.88, 1.0), "6K": (14.5, 78, 4.11, 20.36, 1.0)},
    "INT4": {"3K": (16.9, 74), "6K": (15.0, 77)},
    "INT2 + OSCAR": {"3K": (17.6, 71), "6K": (16.4, 76)},
    "INT4 (FP16 budget)": {"3K": (19.0, 171, 3.13, 18.67, 2.63), "6K": (18.1, 218, 3.28, 20.15, 2.33)},
    "INT2 + OSCAR (FP16 budget)": {"3K": (20.8, 214, 2.86, 18.67, 4.16), "6K": (20.3, 275, 2.92, 20.15, 3.46)},
    "INT2 (FP16 budget)": {"3K": (20.3, 297, 2.92, 18.67, 4.16), "6K": (19.9, 268, 2.98, 20.15, 3.46)},
}
# Quantization simulated on an FP16 cache (dequantized values stored in FP16): their decode is FP16 decode, not that
# of a real INT kernel. Left out of the latency figures.
SIMULATED = {"INT4", "INT2 + OSCAR"}

# Naive projection of the FP16-budget runs with a fused dequantize-attention kernel (an estimate, not a measurement).
# Measured inputs per budget: mean retained vision tokens per head (the attended context), mean KV GB, and the
# quantization cost on prefill measured by the simulated same-token runs (INT4 for both min-max INT2 and INT4,
# INT2 + OSCAR for OSCAR).
FUSED_INPUTS = {  # {budget: (retained tokens per head, KV GB, quantization s)}
    "FP16": {"3K": (4267, 0.2456, 0.0), "6K": (8254, 0.4742, 0.0)},
    "INT4 (FP16 budget)": {"3K": (10540, 0.2301, 1.4), "6K": (17078, 0.4206, 0.5)},
    "INT2 (FP16 budget)": {"3K": (15621, 0.2157, 1.4), "6K": (23715, 0.3935, 0.5)},
    "INT2 + OSCAR (FP16 budget)": {"3K": (15623, 0.2156, 2.1), "6K": (23717, 0.3935, 1.9)},
}
WEIGHTS_GB = 15.45 * 2 ** 30 / 1e9  # read once per decode step
VISION_GFLOP = 5.4                  # vision encoder per LLM token: 4 patches x 2 x 0.675B parameters
LINEAR_GFLOP = 14.0                 # LLM per token: 2 x ~7B parameters
ATTN_GFLOP = 4 * 3584 * 28 / 1e9    # LLM attention per token and attended token (4 x hidden x layers)
DEQUANT_OVERHEAD = 0.25             # extra cost of dequantizing inside the attention kernel, on the KV read


def project_fused():
    """
    LATENCY-shaped estimates for FP16 and the FP16-budget INT runs with a fused kernel:
    - prefill = FP16 prefill with its LLM share scaled by the FLOPs of attending to more tokens (the vision encoder
      share unchanged), plus the measured quantization cost; no tile-by-tile dequantization
    - decode is memory bound: FP16 decode with its KV share of the bytes read (KV / (weights + KV)) scaled by the
      INT KV bytes and DEQUANT_OVERHEAD
    - throughput from these; peak GPU memory and compression ratio as measured (set by the budget and the format)
    """
    out = {"FP16": LATENCY["FP16"]}
    for method in ("INT4 (FP16 budget)", "INT2 (FP16 budget)", "INT2 + OSCAR (FP16 budget)"):
        out[method] = {}
        for b in BUDGETS:
            p16, d16, t16, peak16, _ = LATENCY["FP16"][b]
            ctx16, kv16, _ = FUSED_INPUTS["FP16"][b]
            ctx, kv, quant_s = FUSED_INPUTS[method][b]
            llm16 = LINEAR_GFLOP + ATTN_GFLOP * ctx16
            vision_share = VISION_GFLOP / (VISION_GFLOP + llm16)
            prefill = p16 * (vision_share + (1 - vision_share) * (LINEAR_GFLOP + ATTN_GFLOP * ctx) / llm16) + quant_s
            kv_share = kv16 / (WEIGHTS_GB + kv16)
            decode = d16 * (1 - kv_share + kv_share * kv / kv16 * (1 + DEQUANT_OVERHEAD))
            throughput = t16 * (p16 + d16 / 1e3) / (prefill + decode / 1e3)
            measured = LATENCY[method][b]
            out[method][b] = (prefill, decode, throughput, measured[3], measured[4])
    return out

# (b) INT4 (FP16 budget) at 3K, the same 230 MB: the tokens beyond the InfiniPot-V core chosen by TaR + VaN over the
# whole budget (110139) or at random (randextra, eviction-int4-int2-quantization worktree)
EXTRA_3K = [
    ("InfiniPot-V (TaR+VaN)", 62.5),
    ("Random", 61.7),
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


def figure_budget(out, budget):
    """Accuracy vs KV memory at one budget, one point per method (no lines: only 3K and 6K were measured)"""
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for method, (color, marker, pts) in MEMORY_SERIES.items():
        x, y = pts[budget]
        ax.scatter(x, y, s=62 if marker == "^" else 48, color=color, marker=marker, edgecolors="white",
                   linewidths=1.0, zorder=3, label=method)
    ax.set_xlim(0, 270 if budget == "3K" else 520)
    ax.set_ylim(53, 64)
    ax.set_yticks(range(54, 65, 2))
    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"KV cache quantization ({budget}-token budget)", fontsize=9, color=INK)
    style(ax)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3)
    save(fig, out)


EFFICIENCY_METRICS = [  # (index into LATENCY, label; arrow = better direction, color: Okabe-Ito)
    (4, "Compression ratio ↑", "#56B4E9"),
    (0, "Prefill time ↓", "#0072B2"),
    (1, "Decode time ↓", "#E69F00"),
    (2, "Throughput ↑", "#009E73"),
    (3, "Peak GPU memory ↓", "#CC79A7"),
]


def figure_efficiency(out, data=None, title="Inference efficiency of KV cache quantization (FP16 memory budget)"):
    """One chart: quantized methods on the x axis, one bar per efficiency metric relative to FP16 (mean of the 3K and
    6K ratios), FP16 = 1 as a red dashed baseline. Runs with simulated quantization are left out: their cache is FP16,
    so their efficiency is FP16's."""
    methods = [m for m in MEMORY_SERIES if m not in SIMULATED and m != "FP16"]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    n = len(EFFICIENCY_METRICS)
    w = 0.8 / n
    for i, (k, label, color) in enumerate(EFFICIENCY_METRICS):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(methods))]
        data = data or LATENCY
        vals = [sum(data[m][b][k] / data["FP16"][b][k] for b in BUDGETS) / len(BUDGETS) for m in methods]
        bars = ax.bar(xs, vals, w * 0.92, color=color, zorder=2, label=label)
        for bar, v in zip(bars, vals):
            # White box: the baseline must not run through labels near 1
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"))
    # Behind the bars, above the grid
    ax.axhline(1.0, color="#D62728", linewidth=1.2, linestyle=(0, (4, 3)), zorder=1.5, label="FP16 (baseline)")
    ax.set_xticks(range(len(methods)), [m.replace(" (FP16 budget)", "") for m in methods])
    ax.set_ylabel("Relative to FP16 (×)")
    ax.set_title(title, fontsize=9, color=INK, pad=32)
    style(ax)
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.06)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("FP16 (baseline)")] + [i for i, l in enumerate(labels) if l != "FP16 (baseline)"]
    # Legends fill column by column: reorder so that the two rows read left to right
    ncol = 3
    order = [order[r * ncol + c] for c in range(ncol) for r in range(len(order) // ncol)]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5, borderaxespad=0.2, handlelength=1.6,
              columnspacing=1.2, handletextpad=0.4)
    save(fig, out)


def efficiency_table(out, projected):
    """Booktabs table: each metric relative to FP16 (mean of the 3K and 6K ratios), measured and projected"""
    methods = ["INT4 (FP16 budget)", "INT2 (FP16 budget)", "INT2 + OSCAR (FP16 budget)"]
    metrics = sorted(EFFICIENCY_METRICS, key=lambda m: m[0] != 4)  # compression ratio first, as in the chart
    def ratio(data, m, k):
        return sum(data[m][b][k] / data["FP16"][b][k] for b in BUDGETS) / len(BUDGETS)
    rows = []
    for m in methods:
        for name, data in (("measured", LATENCY), ("projected", projected)):
            rows.append([m.replace(" (FP16 budget)", "") if name == "measured" else "", name]
                        + [f"{ratio(data, m, k):.2f}×" for k, _, _ in metrics])
    cols = ["Method", ""] + [label for _, label, _ in metrics]
    widths = [1.1, 0.8] + [1.4] * len(metrics)
    x_edges = [0.05]
    for w_ in widths:
        x_edges.append(x_edges[-1] + w_)
    centers = [(a + b) / 2 for a, b in zip(x_edges, x_edges[1:])]
    row_h, pad = 0.22, 0.06
    height = row_h * (1 + len(rows)) + 2 * pad
    width = x_edges[-1] + 0.05
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def rule(y, lw):
        ax.plot([x_edges[0], x_edges[-1]], [y, y], color=INK, linewidth=lw, solid_capstyle="butt")

    top = height - pad
    rule(top, 0.9)
    y = top - row_h / 2
    for j, c in enumerate(cols):
        ax.text(x_edges[0] + 0.05 if j == 0 else centers[j], y, c, ha="left" if j == 0 else "center",
                va="center", fontsize=8, color=INK, fontweight="bold")
    rule(top - row_h, 0.5)
    for i, r in enumerate(rows):
        y -= row_h
        for j, v in enumerate(r):
            ax.text(x_edges[0] + 0.05 if j == 0 else centers[j], y, v, ha="left" if j == 0 else "center",
                    va="center", fontsize=8, color=INK if r[1] == "measured" or j < 2 else "#0072B2",
                    style="italic" if j == 1 else "normal")
        if i % 2 == 1 and i < len(rows) - 1:
            rule(y - row_h / 2, 0.3)
    rule(top - (1 + len(rows)) * row_h, 0.9)
    fig.savefig(f"{out}.png", dpi=300)
    plt.close(fig)
    print(f"{out}.png")


def figure_extra(out):
    """3K: FP16 baseline on top, then INT4 (FP16 budget) by how the extra tokens are chosen (colors and markers as in
    figure_memory)"""
    fp16_color, fp16_marker, fp16 = METHODS["FP16"]
    color, marker, _ = METHODS["INT4 (FP16 budget)"]
    rows = [("FP16 (baseline)", fp16["3K"][1], fp16_color, fp16_marker)]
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
    ax.set_title("Choosing extra tokens for INT4 at FP16 memory\n(3K-token budget)", fontsize=9, color=INK)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "fp16_vs_int4")
    for budget in BUDGETS:
        b = budget.lower()
        figure_budget(f"{out}_memory_{b}", budget)

    figure_efficiency(f"{out}_efficiency")
    projected = project_fused()
    figure_efficiency(f"{out}_efficiency_projected", projected,
                      "Projected inference efficiency with a fused INT kernel (FP16 memory budget)")
    efficiency_table(f"{out}_efficiency_projected_table", projected)
    figure_extra(f"{out}_extra")
    table(out)


if __name__ == "__main__":
    main()
