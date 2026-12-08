"""
Figures and summary for scripts/analysis/analyze_kv_quant.py output.

    python scripts/plotting/plot_kv_quant.py results/kv_quant_analysis [--accuracy results/ovu/Qwen2-VL-7B-Instruct]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C16, C4, C2 = "#4C72B0", "#55A868", "#C44E52"
DUR = ("short", "medium", "long")
ACC_RUNS = {("6K", 16): "cmp_fp16_nopool_6kf", ("6K", 4): "cmp_int4_6kf", ("6K", 2): "cmp_int2_6kf",
            ("3K", 16): "cmp_fp16_nopool_3kf", ("3K", 4): "cmp_int4_3kf", ("3K", 2): "cmp_int2_3kf"}


def mean(rows, key, **filt):
    vals = [r[key] for r in rows if all(r[k] == v for k, v in filt.items())]
    return float(np.mean(vals)) if vals else float("nan")


def by_layer(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[r["layer"]].append(r[key])
    layers = sorted(d)
    return np.array(layers), np.array([np.mean(d[l]) for l in layers])


def fig_distributions(npz_path, out):
    s = np.load(npz_path)
    layers = sorted({int(k.split("_")[0][1:]) for k in s.files})
    fig, axes = plt.subplots(len(layers), 4, figsize=(18, 3.6 * len(layers)))
    for i, L in enumerate(layers):
        k, kn, v = (s[f"L{L}_{n}"].astype(np.float32) for n in ("k", "knorm", "v"))
        ax = axes[i, 0]
        ax.plot(s[f"L{L}_k_absmax_ch"].max(0), color=C16, label="key")
        ax.plot(s[f"L{L}_v_absmax_ch"].max(0), color=C2, label="value")
        ax.set_title(f"layer {L}: per-channel max |x| (vision tokens)")
        ax.set_xlabel("channel"); ax.legend(); ax.set_yscale("log")
        for j, (x, name) in enumerate(((k, "key (raw)"), (kn, "key (channel-normalized)"), (v, "value"))):
            ax = axes[i, j + 1]
            ax.hist(x.ravel(), bins=200, color="0.4", log=True)
            kurt = float(((x - x.mean()) ** 4).mean() / x.var() ** 2)
            ax.set_title(f"layer {L}: {name}, kurtosis {kurt:.1f}")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fig_error_samples(npz_path, out, layer=14):
    s = np.load(npz_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, name in zip(axes, ("k", "v")):
        ref = s[f"L{layer}_{name}"].astype(np.float32)
        for b, c in ((4, C4), (2, C2)):
            e = s[f"L{layer}_{name}err_int{b}"].astype(np.float32)
            ax.hist((e / (np.abs(ref).std() + 1e-9)).ravel(), bins=200, histtype="step", color=c, density=True,
                    label=f"INT{b}: rms err / std = {np.sqrt((e ** 2).mean()) / ref.std():.3f}")
        ax.set_title(f"layer {layer}: {'key' if name == 'k' else 'value'} quantization error (in units of std)")
        ax.set_yscale("log"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fig_sqnr(rows, out):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for b, c in ((4, C4), (2, C2)):
        for key, ls, name in ((f"sqnr_k_raw_int{b}", ":", "key raw"), (f"sqnr_k_int{b}", "-", "key normalized"),
                              (f"sqnr_v_int{b}", "--", "value")):
            x, y = by_layer(rows, key)
            ax.plot(x, y, ls, color=c, label=f"INT{b} {name}")
    ax.set_xlabel("layer"); ax.set_ylabel("SQNR (dB, higher is better)")
    ax.set_title("Signal-to-quantization-noise ratio of vision-token K / V")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fig_attention(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    ax = axes[0]
    for b, c in ((4, C4), (2, C2)):
        x, y = by_layer(rows, f"err_kv_int{b}")
        ax.plot(x, y, color=c, label=f"INT{b} K+V")
    ax.set_yscale("log"); ax.set_xlabel("layer"); ax.set_title("Attention output relative error (all tokens kept)")
    ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    names = ("k", "v", "kv")
    w = 0.35
    for i, (b, c) in enumerate(((4, C4), (2, C2))):
        ax.bar(np.arange(3) + (i - 0.5) * w, [mean(rows, f"err_{n}_int{b}") for n in names], w, color=c,
               label=f"INT{b}")
    ax.set_xticks(range(3)); ax.set_xticklabels(["K only", "V only", "K + V"])
    ax.set_title("Which part hurts: mean output error"); ax.legend()
    ax = axes[2]
    for i, (b, c) in enumerate(((4, C4), (2, C2))):
        ax.bar(i, mean(rows, f"top64_overlap_int{b}"), color=c)
        ax.text(i, mean(rows, f"top64_overlap_int{b}") + 0.01, f"KL {mean(rows, f'kl_kv_int{b}'):.4f}", ha="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["INT4", "INT2"]); ax.set_ylim(0, 1.08)
    ax.set_title("Top-64 attended vision tokens kept (overlap with FP16)")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fig_equal_bytes(rows, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for col, bud in enumerate(("6K", "3K")):
        ax = axes[0, col]
        w = 0.25
        for i, (b, c) in enumerate(((16, C16), (4, C4), (2, C2))):
            tot = [mean(rows, f"eq_{bud}_int{b}_err", duration=d) for d in DUR]
            ax.bar(np.arange(3) + (i - 1) * w, tot, w, color=c, label=("FP16 N" if b == 16 else f"INT{b} {'3.5' if b == 4 else '6.1'}N"))
            if b < 16:
                ev = [mean(rows, f"eq_{bud}_int{b}_fp16tok_err", duration=d) for d in DUR]
                ax.bar(np.arange(3) + (i - 1) * w, ev, w, color="white", alpha=0.55, hatch="//", edgecolor=c)
        ax.set_xticks(range(3)); ax.set_xticklabels(DUR)
        ax.set_title(f"{bud}: attention output error vs full KV (hatched = eviction part, same tokens in FP16)")
        ax.legend(); ax.set_ylabel("relative error")
        ax = axes[1, col]
        for i, (b, c) in enumerate(((16, C16), (4, C4), (2, C2))):
            ax.bar(np.arange(3) + (i - 1) * w, [mean(rows, f"eq_{bud}_int{b}_mass", duration=d) for d in DUR], w, color=c)
        ax.set_xticks(range(3)); ax.set_xticklabels(DUR); ax.set_ylim(0, 1.05)
        ax.set_title(f"{bud}: share of full-cache vision attention on kept tokens")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def load_accuracy(acc_dir):
    acc = {}
    for key, tag in ACC_RUNS.items():
        p = os.path.join(acc_dir, tag, "accuracy.json")
        if os.path.exists(p):
            acc[key] = json.load(open(p))["average_acc"] * 100
    return acc


def fig_accuracy_vs_error(rows, acc, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for (bud, b), a in acc.items():
        e = mean(rows, f"eq_{bud}_int{b}_err")
        c = {16: C16, 4: C4, 2: C2}[b]
        ax.scatter(e, a, s=80, color=c, marker="o" if bud == "6K" else "s")
        ax.annotate(f"{'FP16' if b == 16 else f'INT{b}'} {bud}", (e, a), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("mean attention output error at equal bytes (analysis)")
    ax.set_ylabel("Video-MME accuracy (%) (full runs)")
    ax.set_title("Accuracy vs equal-byte attention error\n(FP16 / INT4 follow the error; INT2 falls far below)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--accuracy", default="results/ovu/Qwen2-VL-7B-Instruct")
    args = ap.parse_args()
    rows = json.load(open(os.path.join(args.dir, "metrics.json")))
    figs = os.path.join(args.dir, "figures")
    os.makedirs(figs, exist_ok=True)
    for npz in sorted(glob.glob(os.path.join(args.dir, "samples_*.npz"))):
        tag = os.path.basename(npz)[len("samples_"):-4]
        fig_distributions(npz, os.path.join(figs, f"distributions_{tag}.png"))
        fig_error_samples(npz, os.path.join(figs, f"error_hist_{tag}.png"))
    fig_sqnr(rows, os.path.join(figs, "sqnr_by_layer.png"))
    fig_attention(rows, os.path.join(figs, "attention_error.png"))
    fig_equal_bytes(rows, os.path.join(figs, "equal_bytes.png"))
    acc = load_accuracy(args.accuracy)
    if acc:
        fig_accuracy_vs_error(rows, acc, os.path.join(figs, "accuracy_vs_error.png"))

    summary = {"videos": len({r["video"] for r in rows}), "layers": len({r["layer"] for r in rows})}
    for b in (4, 2):
        for k in ("sqnr_k_raw", "sqnr_k", "sqnr_v"):
            summary[f"{k}_int{b}"] = mean(rows, f"{k}_int{b}")
        for n in ("k", "v", "kv"):
            summary[f"err_{n}_int{b}"] = mean(rows, f"err_{n}_int{b}")
        summary[f"kl_kv_int{b}"] = mean(rows, f"kl_kv_int{b}")
        summary[f"top64_overlap_int{b}"] = mean(rows, f"top64_overlap_int{b}")
    for bud in ("6K", "3K"):
        for b in (16, 4, 2):
            summary[f"eq_{bud}_int{b}_err"] = mean(rows, f"eq_{bud}_int{b}_err")
            summary[f"eq_{bud}_int{b}_mass"] = mean(rows, f"eq_{bud}_int{b}_mass")
            if b < 16:
                summary[f"eq_{bud}_int{b}_fp16tok_err"] = mean(rows, f"eq_{bud}_int{b}_fp16tok_err")
    summary["accuracy"] = {f"{bud}_int{b}": a for (bud, b), a in acc.items()}
    with open(os.path.join(args.dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
