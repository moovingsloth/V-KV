"""Pre-decode MLVU video dumps on CPU with the eval's own code path (no model weights loaded).

Writes the same <dump_dir>/<task>/<name>.pt files that `qwen_inference_ovu.py --load_dumped` writes on its first
pass, by calling OfflineVideoEval.prepare_video_input -> _load_or_process_video -> _get_dump_path unchanged.

  python predecode_mlvu.py --model_path <snapshot> [--num_tasks N --task_index i]   # fill missing dumps
  python predecode_mlvu.py --model_path <snapshot> --verify 3_ego/ego_63 [--verify ...]  # re-dump to tmp, compare

Peak RSS is ~1.5 GiB + 1.57e-8 GiB x native width x height x sampled frames (60.7 GiB for a 2560x1920, 768-frame
video), so --manifest (ffprobe CSV: path,codec,width,height,fps,nb_frames,duration) with --min/--max_frame_pixels
lets light and heavy videos go to arrays with different --mem. Videos missing from the manifest count as heavy.

Order: the dump stores input_ids/attention_mask of the first question processed for a video. The eval's
shard_by_video keeps dataset order and keeps all questions of a video in one shard, so for any num_shards the first
question per video is its first occurrence in dataset.data; we use exactly that question. (These two keys are
irrelevant to the eval anyway: prepare_video_input overwrites input_ids and attention_mask after loading the dump.)
"""

import argparse
import json
import os
import resource
import shutil
import sys
import time
import types

DEFAULT_WORKTREE = "/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro"


def rss_gib():
    """(current RSS, peak RSS since the last reset_peak_rss) of this process in GiB"""
    status = dict(line.split(":", 1) for line in open("/proc/self/status") if ":" in line)
    kib = lambda key: int(status[key].split()[0])
    return kib("VmRSS") / 2 ** 20, kib("VmHWM") / 2 ** 20


def reset_peak_rss():
    """Reset VmHWM so the next rss_gib() reports the peak of one video (ru_maxrss keeps the process peak)"""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def build_evaluator(args):
    import torch
    from transformers import AutoConfig, AutoProcessor
    from qwen_inference_ovu import OfflineVideoEval

    config = AutoConfig.from_pretrained(args.model_path)
    # prepare_video_input only reads model.device and these three config ids; a model object skips _initialize_model
    stub_config = types.SimpleNamespace(**{key: getattr(config, key) for key in
                                           ("video_token_id", "vision_start_token_id", "vision_end_token_id")})
    stub_model = types.SimpleNamespace(device=torch.device("cpu"), config=stub_config)
    return OfflineVideoEval(
        model_path=args.model_path,
        max_frames_num=args.max_frames_num,
        load_dumped=True,
        kv_bits=16,
        video_max_pixels=args.video_max_pixels,
        video_total_pixels=args.video_total_pixels,
        model=stub_model,
        processor=AutoProcessor.from_pretrained(args.model_path),
    )


def first_question_per_video(dataset):
    """[(video_path, data_item)] in the order the eval first reaches each video (see module docstring)"""
    first = {}
    for item in dataset.data:
        first.setdefault(item["video"], item)
    return list(first.items())


def compare_dumps(reference, candidate):
    """List of differences between two loaded dumps (empty list = identical)"""
    diffs = []
    if type(reference) is not type(candidate):
        diffs.append(f"type {type(reference).__name__} != {type(candidate).__name__}")
    meta = lambda obj: {k: v for k, v in vars(obj).items() if k != "data"} if hasattr(obj, "__dict__") else {}
    if meta(reference) != meta(candidate):
        diffs.append(f"metadata {meta(reference)} != {meta(candidate)}")
    if list(reference.keys()) != list(candidate.keys()):
        diffs.append(f"keys {list(reference.keys())} != {list(candidate.keys())}")
    import torch
    for key in reference.keys():
        if key not in candidate:
            continue
        ref, cand = reference[key], candidate[key]
        if torch.is_tensor(ref) and torch.is_tensor(cand):
            if ref.dtype != cand.dtype or ref.shape != cand.shape:
                diffs.append(f"{key}: {ref.dtype}{tuple(ref.shape)} != {cand.dtype}{tuple(cand.shape)}")
            elif not torch.equal(ref, cand):
                mismatch = (ref != cand).sum().item()
                max_abs = (ref.float() - cand.float()).abs().max().item()
                diffs.append(f"{key}: values differ ({mismatch}/{ref.numel()} elements, max |diff| {max_abs})")
        elif type(ref) is not type(cand) or ref != cand:
            diffs.append(f"{key}: {ref!r} != {cand!r}")
    return diffs


def describe(dump):
    import torch
    return {k: (f"{v.dtype}{tuple(v.shape)}" if torch.is_tensor(v) else repr(v)) for k, v in dump.items()}


def run_verify(evaluator, videos, targets, tmp_root):
    import torch
    by_rel = {"/".join(path.split("/")[-2:]): (path, item) for path, item in videos}  # "<task>/<name>.mp4"
    real_get_dump_path = evaluator._get_dump_path
    all_ok = True
    for target in targets:
        key = next((k for k in by_rel if os.path.splitext(k)[0] == os.path.splitext(target)[0]), None)
        if key is None:
            sys.exit(f"--verify {target}: no such video in the dataset")
        video_path, item = by_rel[key]
        existing = real_get_dump_path(video_path)
        has_reference = os.path.exists(existing)  # without one, only time and memory are reported
        tmp_dir = os.path.join(tmp_root, f"verify-{os.getpid()}")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_dump = os.path.join(tmp_dir, os.path.basename(existing))
        # Redirect only the output path; preprocessing and saving run through the eval's own methods
        evaluator._get_dump_path = lambda _video_path: tmp_dump
        from dataset_utils import format_question
        reset_peak_rss()
        start = time.time()
        evaluator.prepare_video_input(video_path, format_question(item, "mlvu"), is_first_sample=True)
        elapsed = time.time() - start
        cur, peak = rss_gib()  # before loading the two dumps for the comparison
        evaluator._get_dump_path = real_get_dump_path
        candidate = torch.load(tmp_dump, weights_only=False)
        report = {"verify": target, "existing": existing if has_reference else None, "redump": tmp_dump,
                  "question": item["questions"], "keys": describe(candidate),
                  "bytes_redump": os.path.getsize(tmp_dump),
                  "decode_s": round(elapsed, 1), "rss_gib": round(cur, 2), "peak_rss_gib": round(peak, 2)}
        if has_reference:
            diffs = compare_dumps(torch.load(existing, weights_only=False), candidate)
            all_ok &= not diffs
            report.update(identical=not diffs, diffs=diffs, bytes_existing=os.path.getsize(existing))
        print(json.dumps(report, indent=1), flush=True)
        shutil.rmtree(tmp_dir)
    return all_ok


def frame_pixels(manifest):
    """{"<task>/<name>": native width x height} from an ffprobe CSV"""
    pixels = {}
    with open(manifest) as f:
        for line in f:
            fields = line.strip().split(",")
            if len(fields) >= 4 and fields[2].isdigit() and fields[3].isdigit():
                pixels[os.path.normpath(fields[0])] = int(fields[2]) * int(fields[3])
    return pixels


def run_fill(evaluator, videos, args):
    from dataset_utils import format_question
    if args.manifest:
        pixels = frame_pixels(args.manifest)
        size = lambda path: pixels.get("/".join(path.split("/")[-2:]), float("inf"))
        videos = [(path, item) for path, item in videos
                  if args.min_frame_pixels < size(path) <= (args.max_frame_pixels or float("inf"))]
        print(f"{len(videos)} videos with {args.min_frame_pixels} < native width x height <= "
              f"{args.max_frame_pixels or 'inf'}", flush=True)
    mine = videos[args.task_index::args.num_tasks]  # split by video before skipping, so tasks never overlap
    todo = [(path, item) for path, item in mine if not os.path.exists(evaluator._get_dump_path(path))]
    print(f"task {args.task_index}/{args.num_tasks}: {len(mine)} videos, {len(mine) - len(todo)} already dumped, "
          f"{len(todo)} to decode", flush=True)
    if args.dry_run:
        print("\n".join(evaluator._get_dump_path(path) for path, _ in todo))
        return
    total_start = time.time()
    for done, (video_path, item) in enumerate(todo, 1):
        dump_path = evaluator._get_dump_path(video_path)
        if os.path.exists(dump_path):  # written meanwhile (e.g. by a running eval)
            continue
        reset_peak_rss()
        start = time.time()
        inputs = evaluator.prepare_video_input(video_path, format_question(item, "mlvu"), is_first_sample=False)
        frames = inputs["video_grid_thw"][0, 0].item()
        del inputs
        cur, peak = rss_gib()
        print(f"[{done}/{len(todo)}] {os.path.relpath(dump_path, os.path.dirname(os.path.dirname(dump_path)))} "
              f"grid_t={frames} {time.time() - start:.1f}s {os.path.getsize(dump_path) / 2 ** 20:.0f}MiB "
              f"rss={cur:.1f}G peak={peak:.1f}G elapsed={(time.time() - total_start) / 60:.1f}m", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worktree", default=DEFAULT_WORKTREE, help="InfiniPot-V checkout whose code is used")
    parser.add_argument("--model_path", required=True, help="Local Qwen2-VL-7B-Instruct snapshot (processor/config)")
    parser.add_argument("--max_frames_num", type=int, default=768)
    parser.add_argument("--video_max_pixels", type=int, default=0)
    parser.add_argument("--video_total_pixels", type=int, default=19267584)
    parser.add_argument("--num_tasks", type=int, default=1)
    parser.add_argument("--task_index", type=int, default=None, help="Default: $SLURM_ARRAY_TASK_ID or 0")
    parser.add_argument("--verify", action="append", default=[], metavar="TASK/NAME",
                        help="Re-dump this video to --tmp_dir and compare with its existing dump; without one, only "
                             "report time and peak RSS (repeatable)")
    parser.add_argument("--manifest", default=None, help="ffprobe CSV used by --min/--max_frame_pixels")
    parser.add_argument("--min_frame_pixels", type=int, default=0, help="Only videos with width x height > this")
    parser.add_argument("--max_frame_pixels", type=int, default=0, help="Only videos with width x height <= this "
                        "(0: no limit)")
    parser.add_argument("--dry_run", action="store_true", help="List the dumps this task would write and exit")
    parser.add_argument("--tmp_dir", default="/data/dlehddnjs245/tmp/predecode_verify")
    args = parser.parse_args()
    if args.task_index is None:
        args.task_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
    if not 0 <= args.task_index < args.num_tasks:
        parser.error(f"--task_index must be in [0, {args.num_tasks})")

    sys.path.insert(0, args.worktree)
    import torch
    import transformers
    import qwen_vl_utils
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())))
    print(f"torch {torch.__version__} transformers {transformers.__version__} qwen_vl_utils "
          f"{getattr(qwen_vl_utils, '__version__', '?')} threads {torch.get_num_threads()} "
          f"FORCE_QWENVL_VIDEO_READER={os.environ.get('FORCE_QWENVL_VIDEO_READER')}", flush=True)

    evaluator = build_evaluator(args)
    dataset = evaluator.load_dataset("mlvu", None)
    videos = first_question_per_video(dataset)
    print(f"{len(dataset)} questions, {len(videos)} videos; dump dir example {evaluator._get_dump_path(videos[0][0])}",
          flush=True)

    if args.verify:
        sys.exit(0 if run_verify(evaluator, videos, args.verify, args.tmp_dir) else 1)
    run_fill(evaluator, videos, args)
    print(f"process peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
