"""
Spatiotemporal coverage of the compressed past, from the position dumps of qwen_inference_ovu.py --dump_positions

    python scripts/analysis/kv_coverage.py RUN_DIR [RUN_DIR ...] [--cells 1x2,4x2,4x4] [--json out.json]

RUN_DIR is a run directory (its shards/*/positions/*.pt or positions/*.pt are read). For each video the past is
every frame before the first FP16 vision frame (the part that was compressed); videos that never compressed are
skipped. A cell "TxS" is a time bin of T frames x a square of S x S tokens of the frame grid, the same cells as
--coverage_time_bin T --coverage_space_block S (1x1 cells are single tokens, so their coverage is only the token
count). Reported per video, averaged over layers and KV heads, then over
videos:
    tokens          kept past tokens per head
    frames          share of past frames with at least one kept token
    max_gap         longest run of past frames without a kept token (frames)
    cov TxS         share of cells with at least one kept token
    core TxS        the same for the InfiniPot-V core alone (what FP16 eviction keeps in the same bytes)
    union TxS       share of cells covered by any KV head of the layer
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import torch


def parse_cells(text):
    cells = []
    for item in text.split(","):
        t, s = item.lower().split("x")
        cells.append((int(t), int(s)))
    return cells


def cell_ids(pos, sys_len, T, grid, tb, sb):
    rows, cols = grid
    rel = pos.long() - sys_len
    frame, patch = rel // T, rel % T
    cell_rows, cell_cols = math.ceil(rows / sb), math.ceil(cols / sb)
    return ((frame // tb) * cell_rows + patch // cols // sb) * cell_cols + patch % cols // sb


def covered(cells, n_cells):
    """cells [H, N] -> [H, n_cells] bool"""
    out = torch.zeros(cells.shape[0], n_cells, dtype=torch.bool)
    return out.scatter_(1, cells, True)


def max_gap(frames_hit):
    """frames_hit [H, F] bool -> longest run of False per head [H]"""
    H, F = frames_hit.shape
    idx = torch.arange(F).expand(H, -1)
    last = torch.where(frames_hit, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    run = idx - last  # frames since the last hit, inclusive
    return run.max(dim=1).values


def video_stats(dump, cells):
    T, sys_len = dump["token_per_frame"], dump["sys_len"]
    first_fp = dump["seen"] - (dump["fp_len"] - sys_len)
    past = (first_fp - sys_len) // T
    layers = [(p, m) for p, m in zip(dump["pos"], dump["core_mask"]) if p is not None]
    if past <= 0 or not layers:
        return None
    grid = dump["frame_grid"]
    acc = defaultdict(list)
    for pos, core_mask in layers:
        H = pos.shape[0]
        acc["tokens"].append(pos.shape[1])
        frames = (pos.long() - sys_len) // T
        hit = covered(frames, past)
        acc["frames"].append(hit.float().mean().item())
        acc["max_gap"].append(max_gap(hit).float().mean().item())
        for tb, sb in cells:
            n_cells = math.ceil(past / tb) * math.ceil(grid[0] / sb) * math.ceil(grid[1] / sb)
            ids = cell_ids(pos, sys_len, T, grid, tb, sb)
            cov = covered(ids, n_cells)
            acc[f"cov {tb}x{sb}"].append(cov.float().mean().item())
            acc[f"union {tb}x{sb}"].append(cov.any(dim=0).float().mean().item())
            if core_mask is not None:
                core = torch.zeros(H, n_cells, dtype=torch.bool)
                for h in range(H):
                    core[h, ids[h][core_mask[h]]] = True
                acc[f"core {tb}x{sb}"].append(core.float().mean().item())
    out = {k: sum(v) / len(v) for k, v in acc.items()}
    out["past_frames"] = past
    return out


def load_accuracy(run_dir):
    """video_name -> (correct, total) from the run's partial.jsonl files"""
    acc = defaultdict(lambda: [0, 0])
    for path in glob.glob(os.path.join(run_dir, "**", "partial.jsonl"), recursive=True):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    acc[r["video_name"]][0] += bool(r["is_correct"])
                    acc[r["video_name"]][1] += 1
    return acc


def summarize(run_dir, cells):
    paths = sorted(glob.glob(os.path.join(run_dir, "**", "positions", "*.pt"), recursive=True))
    accuracy = load_accuracy(run_dir)
    groups = defaultdict(list)
    for path in paths:
        dump = torch.load(path, weights_only=False)
        stats = video_stats(dump, cells)
        if stats is None:
            continue
        correct, total = accuracy.get(dump.get("video_name"), (0, 0))
        stats["accuracy"] = correct / total if total else float("nan")
        groups["all"].append(stats)
        if dump.get("duration"):
            groups[dump["duration"]].append(stats)
    summary = {}
    for name, rows in groups.items():
        keys = rows[0].keys()
        summary[name] = {"videos": len(rows)}
        for k in keys:
            vals = [r[k] for r in rows if k in r and not math.isnan(r[k])]
            summary[name][k] = sum(vals) / len(vals) if vals else float("nan")
    return summary, len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--cells", default="1x2,4x2,4x4", help="Comma separated TxS cells")
    parser.add_argument("--json", default=None, help="Also write the summary here")
    args = parser.parse_args()
    cells = parse_cells(args.cells)

    results = {}
    for run_dir in args.run_dirs:
        summary, n_dumps = summarize(run_dir, cells)
        results[run_dir] = summary
        if not summary:
            print(f"{run_dir}: no compressed videos in {n_dumps} position dumps")

    cols = ["videos", "accuracy", "past_frames", "tokens", "frames", "max_gap"]
    for tb, sb in cells:
        cols += [f"cov {tb}x{sb}", f"core {tb}x{sb}", f"union {tb}x{sb}"]
    for group in ("all", "short", "medium", "long"):
        rows = [(run, s[group]) for run, s in results.items() if group in s]
        if not rows:
            continue
        print(f"\n## {group}\n")
        print("| run | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for run, s in rows:
            cells_txt = []
            for c in cols:
                v = s.get(c, float("nan"))
                if c in ("videos",):
                    cells_txt.append(f"{v}")
                elif c in ("tokens", "past_frames", "max_gap"):
                    cells_txt.append(f"{v:.1f}")
                else:
                    cells_txt.append(f"{100 * v:.1f}")
            print(f"| {os.path.basename(os.path.normpath(run))} | " + " | ".join(cells_txt) + " |")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
