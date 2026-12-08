"""
Key error -> logit perturbation -> softmax amplification -> attention on other tokens, drawn from results that
already exist (no new GPU run):

  ANALYSIS_DIR   scripts/analysis/analyze_kv_quant.py --oscar_rotation_dir output: metrics.json (per video and layer,
                 measured with the question queries over the full cache) and samples_<i>_<duration>.npz (4000 vision
                 keys and their quantization errors per KV head, layers 1 / 14 / 27, first video of each duration)
  ROT_DIR        scripts/calibration/oscar_calibrate.py output. k_rotation_qqt_r_h_pbr.pt stores R_K = U_Q H P_br and the
                 eigenvalues of the calibration query covariance C_Q, so C_Q = U_Q diag(lambda) U_Q^T is rebuilt
                 exactly (P_br from the eigenvalue order, as in third_party/OSCAR/rotation/compute_kv_rotation.py).

    python scripts/plotting/plot_attention_shift.py ANALYSIS_DIR ROT_DIR [--out docs/figures/attention_shift]

Figures:
  mechanism_<duration>.png  per sampled layer: 1 key energy in the channel mean vs the token-specific part,
                            2 key error relative to the token-specific part, 3 expected logit error per token
                            sigma_i = sqrt(dk_i^T C_Q dk_i) / sqrt(d) against the spread of the logits themselves,
                            4 what softmax does with it: p_hat / p = exp(ds - dlse)
  logit_vs_attention.png    predicted logit error (keys + C_Q) vs measured KL and top-64 change, per video / layer
  chain_by_layer.png        measured per layer: key SQNR -> attention error (K only) -> KL -> top-64 kept
Quantizers (keys): int4 / int2 = quant_kv min-max after per-channel normalization; oscar2 = OSCAR as published
(no centering); oscar2c = OSCAR on mean-subtracted keys. Logit errors use C_Q of the MLVU calibration queries
(averaged over the KV heads of a layer), so they are expectations, not the question's own logits.
"""

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# Okabe-Ito (colorblind-safe), fixed order
COLORS = {"int4": "#009E73", "int2": "#D55E00", "oscar2": "#0072B2", "oscar2c": "#CC79A7"}
LABELS = {"int4": "INT4 (min-max)", "int2": "INT2 (min-max)", "oscar2": "INT2 OSCAR (as published)",
          "oscar2c": "INT2 OSCAR (centered keys)"}
SHORT = {"int4": "INT4", "int2": "INT2", "oscar2": "OSCAR", "oscar2c": "OSCAR-c"}
ORDER = ("int4", "int2", "oscar2", "oscar2c")
GRID = dict(color="0.88", linewidth=0.6)


def style(ax):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# -- C_Q from the OSCAR rotation file ---------------------------------------------------------------------------

def hadamard(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2)
    return h


def br_perm_matrix(eigvals):
    """make_br_perm_matrix of compute_kv_rotation.py"""
    d = len(eigvals)
    bits = int(math.log2(d))
    br = [int(bin(i)[2:].zfill(bits)[::-1], 2) for i in range(d)]
    order = np.argsort(-eigvals, kind="stable")
    perm = np.zeros(d, dtype=int)
    for i in range(d):
        perm[br[i]] = order[i]
    return np.eye(d)[:, perm]


def query_covariances(rot_path):
    """{layer: C_Q [D, D]} from R = U_Q H P_br and the stored eigenvalues of C_Q"""
    layers = torch.load(rot_path, map_location="cpu")["layers"]
    out = {}
    for key, entry in layers.items():
        rot = entry["rotation"].double().numpy()
        lam = entry["eigenvalues"].double().numpy()
        d = len(lam)
        u = rot @ br_perm_matrix(lam).T @ hadamard(d).T
        err = np.abs(u @ u.T - np.eye(d)).max()
        assert err < 1e-3, f"layer {key}: rebuilt U_Q is not orthogonal ({err:.1e})"
        out[int(key)] = (u * lam) @ u.T
    return out


# -- figures -----------------------------------------------------------------------------------------------------

def load_samples(path):
    s = np.load(path)
    layers = sorted({int(m.group(1)) for k in s.files if (m := re.match(r"L(\d+)_k$", k))})
    quants = [q for q in ORDER if f"L{layers[0]}_kerr_{q}" in s.files]
    return s, layers, quants


def logit_sigma(dk, cq, d):
    """Expected |logit error| per token over calibration queries: sqrt(dk^T C_Q dk) / sqrt(d); dk [..., D]"""
    return np.sqrt(np.einsum("...i,ij,...j->...", dk, cq, dk).clip(min=0)) / math.sqrt(d)


def fig_mechanism(samples_path, cqs, out):
    s, layers, quants = load_samples(samples_path)
    fig, axes = plt.subplots(len(layers), 4, figsize=(19, 3.5 * len(layers)), squeeze=False)
    summary = {}
    for i, L in enumerate(layers):
        k = s[f"L{L}_k"].astype(np.float64)  # [Hk, n, D]
        d = k.shape[-1]
        mu = k.mean(1, keepdims=True)
        dev = k - mu
        cq = cqs[L]

        # 1. key energy: channel mean vs token-specific part, per KV head
        ax = axes[i, 0]
        mean_e = (mu[:, 0] ** 2).sum(-1)
        dev_e = (dev ** 2).sum(-1).mean(-1)
        heads = np.arange(k.shape[0])
        frac = mean_e / (mean_e + dev_e)
        ax.bar(heads, frac, color="0.45", width=0.6, label="channel mean μ")
        ax.bar(heads, 1 - frac, bottom=frac, color="0.82", width=0.6, label="token-specific k − μ")
        ax.set_xticks(heads)
        ax.set_xlabel("KV head")
        ax.set_ylabel(f"layer {L}\n\nshare of key energy")
        ax.set_ylim(0, 1)
        share = float(frac.mean())
        ax.set_title(f"① key energy: {share:.0%} in the channel mean\n"
                     "(q·μ shifts all logits of a query equally: softmax ignores it)", fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5, frameon=True, framealpha=0.9, loc="lower right")

        # 2. key error relative to the token-specific part
        ax = axes[i, 1]
        dev_norm = np.linalg.norm(dev, axis=-1)
        bins = np.logspace(-2.5, 1.5, 80)
        rel = {}
        for q in quants:
            dk = s[f"L{L}_kerr_{q}"].astype(np.float64)
            rel[q] = (np.linalg.norm(dk, axis=-1) / np.maximum(dev_norm, 1e-9)).ravel()
            ax.hist(rel[q], bins=bins, histtype="step", linewidth=1.6, color=COLORS[q],
                    label=f"{SHORT[q]}  median {np.median(rel[q]):.2f}")
        ax.set_xscale("log")
        ax.axvline(1, color="0.5", linewidth=0.8, linestyle="--")
        ax.set_xlabel("‖Δk‖ / ‖k − μ‖  (per token)")
        ax.set_ylabel("tokens")
        ax.set_title("② key error vs the part attention can see", fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")

        # 3. expected logit error vs the spread of the logits themselves
        ax = axes[i, 2]
        signal = logit_sigma(dev, cq, d).ravel()
        ax.hist(signal, bins=bins, color="0.85", label=f"logit q·(k−μ)/√d  median {np.median(signal):.2f}")
        sig = {}
        for q in quants:
            dk = s[f"L{L}_kerr_{q}"].astype(np.float64)
            sig[q] = logit_sigma(dk, cq, d).ravel()
            ax.hist(sig[q], bins=bins, histtype="step", linewidth=1.6, color=COLORS[q],
                    label=f"{SHORT[q]} error  median {np.median(sig[q]):.2f}")
        ax.set_xscale("log")
        ax.set_xlabel("|q·Δk| / √d  (rms over calibration queries)")
        ax.set_ylabel("tokens")
        ax.set_title("③ logit perturbation per token", fontsize=9.5, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left")

        # 4. softmax amplification: a logit error x multiplies the token's probability by about e^x
        ax = axes[i, 3]
        xs = np.linspace(0, 4, 200)
        ax.plot(xs, np.exp(xs), color="0.3", linewidth=1.2)
        for f, txt in ((2, "×2"), (4, "×4"), (16, "×16")):
            ax.axhline(f, color="0.85", linewidth=0.8)
            ax.annotate(txt, (0.02, f), xytext=(0, 3), textcoords="offset points", fontsize=7, color="0.4")
        offsets = {"int4": (7, -3), "int2": (7, 5), "oscar2": (7, -3), "oscar2c": (7, -12)}
        for q in quants:
            m = float(np.median(sig[q]))
            ax.plot([m], [math.exp(m)], "o", color=COLORS[q], markersize=8, markeredgecolor="white")
            ax.annotate(f"{SHORT[q]} ×{math.exp(m):.1f}", (m, math.exp(m)), xytext=offsets[q],
                        textcoords="offset points", fontsize=8, color="0.25")
        ax.set_yscale("log")
        ax.set_xlim(0, 4)
        ax.set_xlabel("logit error Δs (median token, from ③)")
        ax.set_ylabel("p̂ / p  (one token vs the rest)")
        ax.set_title("④ softmax amplification: p̂/p = exp(Δs − Δlse)", fontsize=9.5, loc="left")
        for ax in axes[i]:
            style(ax)
        summary[L] = {"key_mean_share": share, "logit_median": float(np.median(signal)),
                      **{f"rel_key_err_{q}": float(np.median(rel[q])) for q in quants},
                      **{f"logit_err_{q}": float(np.median(sig[q])) for q in quants}}
    tag = os.path.basename(samples_path)[len("samples_"):-len(".npz")]
    fig.suptitle(f"Video-MME {tag} video: why 2-bit keys move attention (Qwen2-VL-7B, 4000 vision tokens per KV head, "
                 "keys only)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=115)
    plt.close(fig)
    return summary


def fig_logit_vs_attention(sample_paths, rows, cqs, out):
    """Predicted logit error (sampled keys) vs measured KL / top-64 change of the same video and layer"""
    videos = list(dict.fromkeys(r["video"] for r in rows))  # analyze_kv_quant order: video i -> samples_<i>_*
    by = {(r["video"], r["layer"]): r for r in rows}
    pts = defaultdict(list)
    for path in sample_paths:
        idx = int(os.path.basename(path).split("_")[1])
        if idx >= len(videos):
            continue
        s, layers, quants = load_samples(path)
        for L in layers:
            r = by.get((videos[idx], L))
            if r is None:
                continue
            for q in quants:
                if f"kl_kv_{q}" not in r:
                    continue
                dk = s[f"L{L}_kerr_{q}"].astype(np.float64)
                sigma = float(np.sqrt(np.mean(logit_sigma(dk, cqs[L], dk.shape[-1]) ** 2)))
                pts[q].append((sigma, r[f"kl_kv_{q}"], 1 - r[f"top64_overlap_{q}"], L))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, j, ylabel, log in ((axes[0], 1, "measured KL(p ‖ p̂)", True),
                               (axes[1], 2, "measured share of top-64 tokens replaced", False)):
        for q in ORDER:
            if not pts[q]:
                continue
            a = np.array(pts[q])
            ax.scatter(a[:, 0], a[:, j], s=42, color=COLORS[q], edgecolor="white", linewidth=0.6, label=LABELS[q])
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1)
        ax.set_xscale("log")
        ax.set_xlabel("predicted logit error σ(Δs) from Δk and C_Q")
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Logit error predicts the attention shift (points: video × sampled layer; KL / top-64 measured with "
                 "the question queries, K and V quantized)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return {q: [list(map(float, p)) for p in v] for q, v in pts.items()}


def fig_chain(rows, out):
    quants = [q for q in ORDER if f"kl_kv_{q}" in rows[0]]
    panels = [("sqnr_k_{}", "① key SQNR (dB)", False, None),
              ("err_k_{}", "② attention output error, keys only", False, None),
              ("kl_kv_{}", "③ KL(p ‖ p̂)", True, None),
              ("top64_overlap_{}", "④ top-64 attended tokens kept", False, (0, 1.02))]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.7))
    for ax, (key, title, log, ylim) in zip(axes, panels):
        for q in quants:
            d = defaultdict(list)
            for r in rows:
                d[r["layer"]].append(r[key.format(q)])
            layers = sorted(d)
            y = [np.mean(d[l]) for l in layers]
            ax.plot(layers, y, color=COLORS[q], linewidth=2, label=LABELS[q])
            ax.annotate(SHORT[q], (layers[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                        color="0.25", va="center")
        if log:
            ax.set_yscale("log")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("layer")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    n = len({r["video"] for r in rows})
    fig.suptitle(f"Measured per layer: key error → attention (Qwen2-VL-7B, {n} Video-MME videos, question queries; "
                 "③④ with K and V quantized)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_dir")
    ap.add_argument("rot_dir")
    ap.add_argument("--out", default="docs/figures/attention_shift")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cqs = query_covariances(os.path.join(args.rot_dir, "k_rotation_qqt_r_h_pbr.pt"))
    with open(os.path.join(args.analysis_dir, "metrics.json")) as f:
        rows = json.load(f)
    sample_paths = sorted(glob.glob(os.path.join(args.analysis_dir, "samples_*.npz")))

    summary = {"mechanism": {}}
    for path in sample_paths:
        tag = os.path.basename(path)[len("samples_"):-len(".npz")]
        summary["mechanism"][tag] = fig_mechanism(path, cqs, os.path.join(args.out, f"mechanism_{tag}.png"))
    summary["logit_vs_attention"] = fig_logit_vs_attention(sample_paths, rows, cqs,
                                                           os.path.join(args.out, "logit_vs_attention.png"))
    fig_chain(rows, os.path.join(args.out, "chain_by_layer.png"))
    quants = [q for q in ORDER if f"kl_kv_{q}" in rows[0]]
    summary["by_quantizer"] = {q: {m: float(np.mean([r[f"{m}_{q}"] for r in rows]))
                                   for m in ("sqnr_k", "err_k", "err_kv", "kl_kv", "top64_overlap")} for q in quants}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"mechanism": summary["mechanism"], "by_quantizer": summary["by_quantizer"]}, indent=1))


if __name__ == "__main__":
    main()
