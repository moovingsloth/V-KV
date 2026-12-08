"""
KIVI-style 3D KV activation plots (OSCAR paper Figure 1, left panel) on real Qwen2-VL-7B Video-MME caches.

Reads the value samples of `scripts/analysis/analyze_kv_quant.py --oscar_rotation_dir` (4000 vision tokens per layer, post-RoPE
K and V of every KV head, and the exact quantization error of INT4 / INT2 / OSCAR INT2 over the whole cache) and the
OSCAR rotations of `scripts/calibration/oscar_calibrate.py`. Per video, layer and KV head it draws:

  rotations_*.png   x = channel, y = token, z = |x|. K and V: raw FP16 | Hadamard rotated | OSCAR rotated (what
                    our OSCAR quantizes: keys centered per channel, rotated, clipped at 96 % / 92 %)
  quantized_*.png   what attention reads back: FP16 | INT4 | INT2 | OSCAR INT2 | OSCAR INT4, rows |K^|, |K^ - K|,
                    |V^|, |V^ - V| with one z scale per row; SQNR over all 4000 sampled tokens of the head in the title

FP16 / INT4 / INT2 / OSCAR INT2 use the stored errors (quant_kv routines on the full cache). OSCAR INT4 is not in the
analysis; it is computed here with quant_kv.oscar_quantize, centering keys with the mean of the 4000 samples instead
of all vision tokens (the script prints how close the same recomputation gets to the stored OSCAR INT2).

    python scripts/plotting/plot_kv_3d.py --samples results/kv_quant_analysis_oscar \
        --rotations results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096 --out docs/figures/oscar_kv3d
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from vkv.quant_kv import (load_oscar_rotations, oscar_quantize, oscar_dequantize, OSCAR_K_ROTATION,  # noqa: E402
                      OSCAR_V_ROTATION, OSCAR_CLIP_K, OSCAR_CLIP_V)

NUM_LAYERS, HEAD_DIM, NUM_SAMPLES = 28, 128, 4000
CMAP = plt.get_cmap("viridis")


def hadamard(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def sample_positions(layer, n_vision):
    """Vision-token positions of the stored samples (analyze_kv_quant.py draws them with seed = layer)"""
    g = torch.Generator(device="cpu").manual_seed(layer)
    return torch.randint(0, n_vision, (NUM_SAMPLES,), generator=g).numpy()


def pick_tokens(pos, n):
    """n distinct samples spread evenly over the video, in temporal order"""
    uniq, first = np.unique(pos, return_index=True)  # sorted positions
    take = np.linspace(0, len(uniq) - 1, n).round().astype(int)
    return first[take], uniq[take]


def sqnr_db(x, xhat):
    return float(10 * np.log10((x ** 2).sum() / max(((x - xhat) ** 2).sum(), 1e-20)))


def oscar_qdq(x, rot, clip, bits, center):
    xt = torch.from_numpy(x)
    mean = xt.mean(0, keepdim=True) if center else 0.0
    packed, scale, zero = oscar_quantize(xt - mean, rot, clip, bits)
    return (oscar_dequantize(packed, scale, zero, rot, bits, torch.float32) + mean).numpy()


def oscar_input(x, rot, clip, center):
    """What OSCAR quantizes: (centered,) rotated, each row clamped to its clip quantile of |x|"""
    xt = torch.from_numpy(x)
    if center:
        xt = xt - xt.mean(0, keepdim=True)
    rows = xt @ rot
    thr = rows.abs().sort(-1).values[:, int(clip * HEAD_DIM):int(clip * HEAD_DIM) + 1]
    return torch.minimum(torch.maximum(rows, -thr), thr).numpy()


def surface(ax, z, zmax, title, zlabel, title_size=9):
    """|x| over (channel, token), coloured by height like OSCAR Fig. 1 / KIVI Fig. 2"""
    T, D = z.shape
    X, Y = np.meshgrid(np.arange(D), np.arange(T))
    ax.plot_surface(X, Y, z, facecolors=CMAP(np.clip(z / zmax, 0, 1)), rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False)
    ax.set_zlim(0, zmax)
    ax.set_xlim(0, D)
    ax.set_ylim(0, T)
    ax.set_xlabel("channel", fontsize=max(7, title_size - 3), labelpad=-4)
    ax.set_ylabel("token", fontsize=max(7, title_size - 3), labelpad=-4)
    ax.set_zlabel(zlabel, fontsize=max(7, title_size - 3), labelpad=-2)
    ax.tick_params(labelsize=max(5.5, title_size - 5), pad=-2)
    ax.view_init(elev=28, azim=-58)
    ax.set_box_aspect((1.0, 1.0, 0.75))
    ax.set_title(title, fontsize=title_size, pad=-2)


def zscale(*arrays):
    """Shared z limit: the 99.9th percentile keeps one spike from flattening everything else"""
    return float(max(np.percentile(a, 99.9) for a in arrays)) * 1.05 + 1e-6


def plot_rotations(k, v, rot_k, rot_v, path):
    """OSCAR Fig. 1 layout: raw | Hadamard | OSCAR (keys centered, as in our runs; rotated and clipped)"""
    H = hadamard(HEAD_DIM).astype(np.float32)
    cols = [("{} activation", np.abs(k), np.abs(v)),
            ("Hadamard rotated {}", np.abs(k @ H), np.abs(v @ H)),
            ("OSCAR rotated {}", np.abs(oscar_input(k, rot_k, OSCAR_CLIP_K, True)),
             np.abs(oscar_input(v, rot_v, OSCAR_CLIP_V, False)))]
    fig = plt.figure(figsize=(12, 8))
    for c, (name, zk, zv) in enumerate(cols):
        for r, (lab, z) in enumerate((("K", zk), ("V", zv))):
            ax = fig.add_subplot(2, 3, r * 3 + c + 1, projection="3d")
            surface(ax, z, float(z.max()) * 1.02 + 1e-6, name.format(lab), f"|{lab}|", title_size=12)
    fig.subplots_adjust(left=0.01, right=0.97, top=0.95, bottom=0.03, wspace=0.08, hspace=0.1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_quantized(k, v, recon, sqnr, title, path):
    names = list(recon)
    fig = plt.figure(figsize=(21, 15))
    rows = []
    for lab, x in (("K", k), ("V", v)):
        hat = [np.abs(recon[n][lab]) for n in names]
        err = [np.abs(recon[n][lab] - x) for n in names]
        rows += [(lab, f"|{lab}^|", hat, zscale(*hat)), (lab, f"|{lab}^ - {lab}|", err, zscale(*err[1:]))]
    for r, (lab, zlabel, zs, zmax) in enumerate(rows):
        for c, n in enumerate(names):
            if n == "FP16" and "-" in zlabel:  # the reference has no error
                ax = fig.add_subplot(4, len(names), r * len(names) + c + 1)
                ax.axis("off")
                ax.text(0.5, 0.5, f"{zlabel}\nFP16 is the reference", ha="center", va="center", fontsize=10)
                continue
            ax = fig.add_subplot(4, len(names), r * len(names) + c + 1, projection="3d")
            t = f"{n}: {zlabel}"
            if n != "FP16" and "-" in zlabel:
                t += f"\nSQNR {sqnr[n][lab]:.1f} dB"
            surface(ax, zs[c], zmax, t, zlabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02, wspace=0.04, hspace=0.16)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True, help="analyze_kv_quant.py --out with OSCAR modes")
    ap.add_argument("--rotations", type=Path, required=True, help="oscar_calibrate.py output (rotation .pt files)")
    ap.add_argument("--out", type=Path, default=Path("docs/figures/oscar_kv3d"))
    ap.add_argument("--videos", nargs="+", default=["06_long", "03_medium", "00_short"])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 14, 27])
    ap.add_argument("--head", type=int, default=0, help="KV head (Qwen2-VL-7B has 4)")
    ap.add_argument("--tokens", type=int, default=256)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rot_k_all = load_oscar_rotations(a.rotations / OSCAR_K_ROTATION, NUM_LAYERS, HEAD_DIM)
    rot_v_all = load_oscar_rotations(a.rotations / OSCAR_V_ROTATION, NUM_LAYERS, HEAD_DIM)
    metrics = json.loads((a.samples / "metrics.json").read_text())
    video_names = list(dict.fromkeys(r["video"] for r in metrics))
    summary = {}
    for tag in a.videos:
        vid_i = int(tag.split("_")[0])
        video, duration = video_names[vid_i], tag.split("_", 1)[1]
        d = np.load(a.samples / f"samples_{tag}.npz")
        for l in a.layers:
            row = next(r for r in metrics if r["video"] == video and r["layer"] == l)
            n_vision = row["n_vision"]
            k_all = d[f"L{l}_k"][a.head].astype(np.float32)
            v_all = d[f"L{l}_v"][a.head].astype(np.float32)
            rot_k, rot_v = rot_k_all[l], rot_v_all[l]
            recon = {"FP16": {"K": k_all, "V": v_all}}
            for name, tag_q in (("INT4", "int4"), ("INT2", "int2"), ("OSCAR INT2", "oscar2c")):
                recon[name] = {"K": k_all + d[f"L{l}_kerr_{tag_q}"][a.head].astype(np.float32),
                               "V": v_all + d[f"L{l}_verr_{tag_q}"][a.head].astype(np.float32)}
            recon["OSCAR INT4"] = {"K": oscar_qdq(k_all, rot_k, OSCAR_CLIP_K, 4, True),
                                   "V": oscar_qdq(v_all, rot_v, OSCAR_CLIP_V, 4, False)}
            check = oscar_qdq(k_all, rot_k, OSCAR_CLIP_K, 2, True)
            sqnr = {n: {lab: sqnr_db(x, recon[n][lab]) for lab, x in (("K", k_all), ("V", v_all))}
                    for n in recon if n != "FP16"}
            summary[f"{tag}_L{l}_H{a.head}"] = {"n_vision": n_vision, "sqnr_db": sqnr,
                                                "oscar_int2_recomputed_k_sqnr_db": sqnr_db(k_all, check)}
            print(f"{tag} L{l} H{a.head}: " + ", ".join(f"{n} K {s['K']:.1f} V {s['V']:.1f}" for n, s in sqnr.items())
                  + f" | OSCAR INT2 K recomputed here {sqnr_db(k_all, check):.1f}", flush=True)

            sel, pos = pick_tokens(sample_positions(l, n_vision), a.tokens)
            k, v = k_all[sel], v_all[sel]
            rec = {n: {lab: x[sel] for lab, x in r.items()} for n, r in recon.items()}
            where = (f"Qwen2-VL-7B · Video-MME {duration} ({video}) · layer {l}, KV head {a.head} · "
                     f"{a.tokens} vision tokens spread over {n_vision} (positions {pos[0]}–{pos[-1]}, in order)")
            plot_rotations(k, v, rot_k, rot_v, a.out / f"rotations_{tag}_L{l}_H{a.head}.png")
            plot_quantized(k, v, rec, sqnr, f"Dequantized KV (what attention reads) · {where}",
                           a.out / f"quantized_{tag}_L{l}_H{a.head}.png")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
