"""Plot measured question attention, cached V, and pre-projection attention output from a qt_vdim dump.

Use --export-only on the machine holding the full dump to create a small, lossless single-layer subset.
Render that subset elsewhere with the same command without --export-only. No model or GPU is required.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_dump(root, layer, head):
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    if head // meta["gqa_group"] != meta["kv_head"]:
        raise ValueError("the requested query head does not use the cached V head in this dump")
    subset = root / "selected_qt_vdim.npz"
    if subset.exists():
        if meta["selection"] != {"layer": layer, "head": head}:
            raise ValueError("the subset contains a different layer or head")
        with np.load(subset, allow_pickle=False) as data:
            prob, values, output = (data[key].astype(np.float32) for key in ("prob", "v", "attn_out"))
    else:
        with np.load(root / f"qt_prob_L{layer:02d}.npz", allow_pickle=False) as data:
            heads = data["prob_heads"].tolist()
            prob = data["prob"][:, heads.index(head), :].astype(np.float32)
        with np.load(root / "qt_vdim.npz", allow_pickle=False) as data:
            values = data["v"][layer].astype(np.float32)
            if head == meta["head"]:
                output = data["attn_out"][layer].astype(np.float32)
            else:
                output = data["attn_out_all_heads"][layer, :, heads.index(head)].astype(np.float32)
    if (prob.ndim != 2 or values.ndim != 2 or output.ndim != 2
            or prob.shape[1] != values.shape[0] or output.shape != (prob.shape[0], values.shape[1])):
        raise ValueError("incompatible P, V, and output shapes")
    if not all(np.isfinite(x).all() for x in (prob, values, output)):
        raise ValueError("non-finite P, V, or output")
    if np.any(prob < 0) or not np.allclose(prob.sum(1), 1.0, atol=0.005):
        raise ValueError("attention rows must be nonnegative probabilities summing to one")
    return meta, prob, values, output


def reconstruction_check(prob, values, output, tolerance=0.05):
    error = prob @ values - output
    relative = float(np.linalg.norm(error) / max(float(np.linalg.norm(output)), 1e-12))
    if relative > tolerance:
        raise ValueError(f"P @ V relative error {relative:.6g} exceeds {tolerance}")
    return {"relative_l2_error": relative, "max_abs_error": float(np.abs(error).max()), "tolerance": tolerance}


def bin_keys(array, bins, axis, mean=False):
    """Aggregate contiguous key positions, preserving attention mass or taking a mean for signed values."""
    if bins < 1 or array.shape[axis] < 1:
        raise ValueError("bins and key count must be positive")
    edges = np.linspace(0, array.shape[axis], min(bins, array.shape[axis]) + 1, dtype=int)
    out = np.add.reduceat(array, edges[:-1], axis=axis)
    if mean:
        shape = [1] * array.ndim
        shape[axis] = len(edges) - 1
        out = out / np.diff(edges).reshape(shape)
    return out


def render(meta, prob, values, output, destination, layer, head, bins):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    start, stop = meta["system_tokens"], meta["question_start"]
    video_prob, video_values = prob[:, start:stop], values[start:stop]
    attention = bin_keys(video_prob, bins, 1)
    cached_v = bin_keys(video_values, bins, 0, mean=True)
    positive = attention[attention > 0]
    norm = (LogNorm(max(float(positive.min()), 1e-8), max(float(positive.max()), 1e-7))
            if positive.size else Normalize(0, 1))
    entries = [
        ("attention", attention, (0, video_prob.shape[1] / 1000, prob.shape[0], 0),
         "Video tokens (k)", "Question tokens", "Blues", norm, "Attention"),
        ("values", cached_v, (0, values.shape[1], video_values.shape[0] / 1000, 0),
         "Channel", "Video tokens (k)", "RdBu_r", None, "V"),
        ("output", output, (0, output.shape[1], output.shape[0], 0),
         "Channel", "Question tokens", "RdBu_r", None, "Output"),
    ]

    def panel(ax, entry, label):
        _, data, extent, xlabel, ylabel, cmap, scale, bar_label = entry
        if scale is None:
            limit = max(float(np.percentile(np.abs(data), 99)), 1e-8)
            scale = Normalize(-limit, limit)
        plotted = np.ma.masked_less_equal(data, 0) if bar_label == "Attention" else data
        im = ax.imshow(plotted, extent=extent, aspect="auto", interpolation="nearest", cmap=cmap, norm=scale)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.text(-0.17, 1.06, label, transform=ax.transAxes, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", width=0.6, length=2.5)
        colorbar = ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
        colorbar.set_label(bar_label)

    for index, entry in enumerate(entries):
        fig, ax = plt.subplots(figsize=(3.3, 2.0), layout="constrained")
        panel(ax, entry, f"({chr(97 + index)})")
        for suffix in ("png", "pdf"):
            fig.savefig(destination / f"{entry[0]}.{suffix}", bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2), layout="constrained")
    for index, (ax, entry) in enumerate(zip(axes, entries)):
        panel(ax, entry, f"({chr(97 + index)})")
    for suffix in ("png", "pdf"):
        fig.savefig(destination / f"attention_v_output.{suffix}", bbox_inches="tight")
    plt.close(fig)
    caption = (
        f"Measured attention on {meta.get('dataset', 'video')} {Path(meta['video']).name}, "
        f"{meta.get('question_id', '')}: layer {layer}, query head {head}, "
        f"KV head {meta['kv_head']}. (a) Question-to-video attention mass summed over {attention.shape[1]} "
        "contiguous key bins, without renormalizing away system/text attention. (b) Cached V, mean within the same "
        "video-key bins; V is indexed by keys rather than question queries. (c) Question-query attention output "
        "before o_proj, using all keys. Signed color scales clip at the 99th percentile of absolute values; "
        "this display clipping does not affect the numerical P @ V check.\n"
    )
    (destination / "captions.md").write_text(caption)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=20)
    parser.add_argument("--head", type=int, default=14)
    parser.add_argument("--key-bins", type=int, default=512)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    meta, prob, values, output = load_dump(args.dump_dir, args.layer, args.head)
    check = reconstruction_check(prob, values, output, meta.get("config", {}).get("rel_tol", 0.05))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        np.savez_compressed(args.out_dir / "selected_qt_vdim.npz", prob=prob.astype(np.float16),
                            v=values.astype(np.float16), attn_out=output.astype(np.float16))
        selected_meta = {**meta, "selection": {"layer": args.layer, "head": args.head},
                         "source_dump": meta.get("source_dump", str(args.dump_dir.resolve()))}
        (args.out_dir / "meta.json").write_text(json.dumps(selected_meta, indent=2) + "\n")
    else:
        render(meta, prob, values, output, args.out_dir, args.layer, args.head, args.key_bins)
    record = {"source_repo": meta["repo"], "source_dump": meta.get("source_dump", str(args.dump_dir.resolve())),
              "layer": args.layer,
              "query_head": args.head, "kv_head": meta["kv_head"], "prob_shape": list(prob.shape),
              "v_shape": list(values.shape), "output_shape": list(output.shape), "pv_check": check,
              "mean_video_attention_mass": float(prob[:, meta["system_tokens"]:meta["question_start"]].sum(1).mean())}
    (args.out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
