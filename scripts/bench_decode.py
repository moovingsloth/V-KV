"""
Decode throughput benchmark: FP16 / INT4 KIVI (g64) / INT2 OSCAR InfiniPot-V at the 3k and 12k budgets, one GPU.

For each of the first --num_videos videos of the dev list (Video-MME, the video's first question, in list order),
prefill block by block with compression exactly as scripts/submit_dev_queue.sh runs <mode>_<budget>, then decode
exactly --new_tokens tokens greedily with EOS masked out (max_new_tokens = min_new_tokens = 256, ignoring EOS).
The first video of every (mode, budget) is a warmup and is left out of the summary. The model is loaded once and the
runs go sequentially on the same GPU.

Per video: decode_tok_s and ms_per_token over the single-token decode steps (the first forward, over the question
tokens, is timed separately as first_token_s), peak memory of the whole question and of the decode, prefill and
compression times. Writes <out_dir>/bench_decode.jsonl (one row per video, appended as it goes) and
<out_dir>/bench_decode.json (rows + per-run summary, with git_commit / git_dirty).

    python scripts/bench_decode.py --model_path <local Qwen2-VL-7B-Instruct> --out_dir results/bench_decode/<tag>
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from dataset_utils import EvalDataset, format_question, get_default_data_path  # noqa: E402
from qwen_inference_ovu import GIB, OfflineVideoEval, git_repo_state, read_video_list  # noqa: E402

DEV_LIST = "/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt"
ROT_DIR = ("/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/"
           "oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096")
# scripts/submit_dev_queue.sh: budget -> (BLOCK_SIZE, COMPRESS_FRAMES), MAX_FRAMES, METHOD and PAPER args
BUDGETS = {"3k": (23, 17), "4.5k": (35, 26), "6k": (46, 34), "9k": (69, 51), "12k": (92, 68)}
MODES = {
    "fp16": dict(kv_bits=16),
    "int4_kivi_g64": dict(kv_bits=4, kv_quantizer="kivi", kivi_group_size=64),
    "int2_oscar": dict(kv_bits=2, kv_quantizer="oscar"),
}
COMMON = dict(max_frames_num=768, compression_method="infinipot-v", load_dumped=True,
              video_max_pixels=0, video_total_pixels=19267584, tar_ratio=0.5, query_ratio=0.125)


class DecodeBench(OfflineVideoEval):
    """OfflineVideoEval whose generation decodes exactly new_tokens tokens (EOS masked) and times them"""

    new_tokens = 256

    def _generation_stage(self, inputs, past_key_values, position_ids_full):
        # Peak of the prefill, then of the decode alone
        self._sync()
        # The vision intervals restart the counters: the question peak keeps the max over those windows
        prefill_alloc, prefill_reserved = self.question_peak_mem()
        self.bench_gen = {"prefill_peak_mem_allocated_gib": prefill_alloc,
                          "prefill_peak_mem_reserved_gib": prefill_reserved}
        torch.cuda.reset_peak_memory_stats()

        input_ids = inputs["input_ids"]
        mask_indices = (input_ids[0] == self.model.config.video_token_id).nonzero(as_tuple=True)[0]
        current = input_ids[:, mask_indices[-1] + 1:]
        position_ids = torch.arange(current.shape[-1], device=current.device).expand(current.shape[0], -1)
        position_ids = (position_ids + position_ids_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
        # Every EOS id of the generation config and the tokenizer (Qwen2-VL: <|im_end|>, <|endoftext|>) is masked
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        eos = sorted({*eos, self.processor.tokenizer.eos_token_id or self.DEFAULT_EOS_TOKEN_ID})

        tokens = []
        start = time.perf_counter()
        with torch.no_grad():
            for step in range(self.new_tokens):
                if step == 1:
                    self._sync()
                    decode_start = time.perf_counter()
                outputs = self.model(current, past_key_values=past_key_values, position_ids=position_ids)
                past_key_values = outputs[1]
                logits = outputs[0][:, -1, :]
                logits[:, eos] = float("-inf")
                current = logits.argmax(dim=-1, keepdim=True)
                tokens.append(current)
                position_ids = position_ids[:, :, -1:] + 1
        self._sync()
        end = time.perf_counter()

        steps = self.new_tokens - 1
        decode_s = end - decode_start
        self.bench_gen.update(
            new_tokens=len(tokens),
            first_token_s=decode_start - start,
            decode_steps=steps,
            decode_s=decode_s,
            decode_tok_s=steps / decode_s,
            ms_per_token=decode_s / steps * 1000,
            decode_peak_mem_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
            decode_peak_mem_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
        )
        output_ids = torch.cat(tokens, dim=-1)
        return self.processor.tokenizer.decode(output_ids[0], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)


def pick_items(names, num_videos):
    """First question (dataset order) of each of the first num_videos listed videos found in Video-MME"""
    dataset = EvalDataset(data_path=get_default_data_path("videomme"), dataset="videomme")
    first = {}
    for item in dataset.data:
        first.setdefault(str(item["video_name"]), item)
    items = [first[name] for name in names if name in first][:num_videos]
    if len(items) < num_videos:
        raise SystemExit(f"only {len(items)} of the listed videos are in Video-MME, need {num_videos}")
    return items


def summarize(rows):
    timed = [r for r in rows if not r["warmup"]]
    mean = lambda key: sum(r[key] for r in timed) / len(timed) if timed else None  # noqa: E731
    return {
        "num_videos": len(timed),
        "decode_tok_s": mean("decode_tok_s"),
        "ms_per_token": mean("ms_per_token"),
        "first_token_s": mean("first_token_s"),
        "prefill_time": mean("prefill_time"),
        "compress_time_s": mean("compress_time_s"),
        "compress_overhead_pct": mean("compress_overhead_pct"),
        "kv_bytes": mean("kv_bytes"),
        "peak_mem_allocated_gib": max((r["peak_mem_allocated_gib"] for r in timed), default=None),
        "peak_mem_reserved_gib": max((r["peak_mem_reserved_gib"] for r in timed), default=None),
        "decode_peak_mem_allocated_gib": max((r["decode_peak_mem_allocated_gib"] for r in timed), default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--video_list", default=DEV_LIST)
    parser.add_argument("--rot_dir", default=ROT_DIR, help="OSCAR rotations for int2_oscar")
    parser.add_argument("--num_videos", type=int, default=10, help="Videos per run, the first one a warmup")
    parser.add_argument("--new_tokens", type=int, default=256, help="Tokens decoded per video (EOS masked)")
    parser.add_argument("--modes", default=",".join(MODES), help=f"Comma-separated, of {', '.join(MODES)}")
    parser.add_argument("--budgets", default="3k,12k", help=f"Comma-separated, of {', '.join(BUDGETS)}")
    args = parser.parse_args()
    modes, budgets = args.modes.split(","), args.budgets.split(",")
    unknown = [m for m in modes if m not in MODES] + [b for b in budgets if b not in BUDGETS]
    if unknown:
        parser.error(f"unknown mode / budget: {', '.join(unknown)}")
    if args.num_videos < 2 or args.new_tokens < 2:
        parser.error("need --num_videos >= 2 (the first is a warmup) and --new_tokens >= 2")
    if not torch.cuda.is_available():
        raise SystemExit("bench_decode needs a GPU")
    DecodeBench.new_tokens = args.new_tokens

    repo = git_repo_state()
    items = pick_items(read_video_list(args.video_list), args.num_videos)
    os.makedirs(args.out_dir, exist_ok=True)
    rows_path = os.path.join(args.out_dir, "bench_decode.jsonl")
    meta = {
        "git_commit": repo["commit"],
        "git_dirty": repo["dirty"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "model_path": args.model_path,
        "video_list": os.path.abspath(args.video_list),
        "videos": [str(item["video_name"]) for item in items],
        "new_tokens": args.new_tokens,
        "warmup_videos": 1,
        "common_args": COMMON,
    }
    print(json.dumps(meta, indent=2), flush=True)

    model = processor = None
    rows, summary = [], []
    for mode in modes:
        for budget in budgets:
            block, compress = BUDGETS[budget]
            mode_args = dict(MODES[mode])
            if mode_args.get("kv_quantizer") == "oscar":
                mode_args["oscar_rotation_dir"] = args.rot_dir
            bench = DecodeBench(args.model_path, block_size=block, compress_frame_num=compress, model=model,
                                processor=processor, **COMMON, **mode_args)
            model, processor = bench.model, bench.processor
            run_rows = []
            for i, item in enumerate(items):
                bench.reset_question_peak_mem()
                inputs = bench.prepare_video_input(item["video"], format_question(item, "videomme"), i == 0)
                bench.last_stats = {}
                response = bench.block_process(inputs)
                gen = bench.bench_gen
                row = {
                    "mode": mode, "budget": budget, "block_size": block, "compress_frame_num": compress,
                    "video_name": str(item["video_name"]), "duration": item.get("duration"), "warmup": i == 0,
                    **{k: bench.last_stats.get(k) for k in ("total_frames", "token_per_frame", "prefill_time",
                                                            "compress_time_s", "compress_overhead_pct",
                                                            "kv_bytes", "num_compressions")},
                    **gen,
                    # Whole question: prefill and decode
                    "peak_mem_allocated_gib": max(gen["prefill_peak_mem_allocated_gib"],
                                                  gen["decode_peak_mem_allocated_gib"]),
                    "peak_mem_reserved_gib": max(gen["prefill_peak_mem_reserved_gib"],
                                                 gen["decode_peak_mem_reserved_gib"]),
                    "response_head": response[:200],
                    "git_commit": repo["commit"], "git_dirty": repo["dirty"],
                }
                run_rows.append(row)
                with open(rows_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{mode} {budget}] {i}/{len(items)} {row['video_name']}{' (warmup)' if i == 0 else ''}: "
                      f"{row['decode_tok_s']:.2f} tok/s, {row['ms_per_token']:.2f} ms/token, prefill "
                      f"{row['prefill_time']:.1f} s, peak {row['peak_mem_allocated_gib']:.2f} GiB", flush=True)
                del inputs
                torch.cuda.empty_cache()
            rows += run_rows
            summary.append({"mode": mode, "budget": budget, "block_size": block, "compress_frame_num": compress,
                            **summarize(run_rows)})
            print(json.dumps(summary[-1]), flush=True)
            del bench
            torch.cuda.empty_cache()

    out = {**meta, "summary": summary, "rows": rows}
    with open(os.path.join(args.out_dir, "bench_decode.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n{'mode':<16}{'budget':<8}{'tok/s':>8}{'ms/tok':>9}{'peak GiB':>10}")
    for s in summary:
        print(f"{s['mode']:<16}{s['budget']:<8}{s['decode_tok_s']:>8.2f}{s['ms_per_token']:>9.2f}"
              f"{s['peak_mem_allocated_gib']:>10.2f}")
    print(f"Saved {os.path.join(args.out_dir, 'bench_decode.json')}")


if __name__ == "__main__":
    main()
