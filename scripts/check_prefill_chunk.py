"""
GPU check of --prefill_chunk_tokens: the block prefill in causal chunks of N tokens vs one call per block, same
questions, same model.

Takes qwen_inference_ovu.py's arguments (build_parser) plus --max_questions and --out. The evaluator is built once;
for each of the first --max_questions samples (after --video_list) the question is run through block_process twice,
with prefill_chunk_tokens = 0 and = N (--prefill_chunk_tokens, required > 0); --vision_chunk_frames applies to both.
Captured per run, from a hook on the LM head's first call (the question forward after the prefill):
    the last prompt token's last-layer hidden state (after the final norm) and its logits (first generated token)
and the last prefill block's last-token hidden state (OfflineVideoEval.last_prefill_hidden). Printed per question as
one JSON line:
    cos_hidden, max_abs_hidden (prompt hidden), cos_prefill_hidden, max_abs_prefill_hidden, cos_logits,
    max_abs_logits, argmax_equal, answer_off, answer_on, answer_equal, peaks {off, on} (GiB) and prefill_time {off, on}
and written to --out with the config and git state.

    python scripts/check_prefill_chunk.py --model_path <Qwen2-VL-7B-Instruct> --dataset videomme \\
        --video_list <list.txt> --max_questions 3 --use_block_processing --block_size 46 --compress_frame_num 34 \\
        --compression_method infinipot-v --max_frames_num 768 --video_max_pixels 0 --video_total_pixels 19267584 \\
        --vision_chunk_frames 16 --prefill_chunk_tokens 8192 --out results/check_prefill_chunk.json
"""

import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from dataset_utils import format_question  # noqa: E402
from qwen_inference_ovu import (OfflineVideoEval, apply_video_list, build_parser, evaluator_kwargs,  # noqa: E402
                                git_repo_state, validate_args)

PEAK_KEYS = ("peak_vision_alloc_gib", "peak_prefill_alloc_gib")


def capture_first_lm_head_call(model):
    """Forward hook on the LM head storing its first call's last-token input (hidden) and output (logits)"""
    store = {}

    def hook(module, args, output):
        if "logits" not in store:
            store["hidden"] = args[0][0, -1].detach().float().cpu()
            store["logits"] = output[0, -1].detach().float().cpu()

    return store, model.lm_head.register_forward_hook(hook)


def run_once(ev, inputs, chunk_tokens):
    ev.prefill_chunk_tokens = chunk_tokens
    ev.reset_question_peak_mem()
    store, handle = capture_first_lm_head_call(ev.model)
    try:
        answer = ev.block_process(inputs)
    finally:
        handle.remove()
    peaks = {k: ev.last_stats.get(k) for k in PEAK_KEYS}
    if torch.cuda.is_available():
        peaks["peak_mem_allocated_gib"], peaks["peak_mem_reserved_gib"] = ev.question_peak_mem()
    return {"answer": answer, "hidden": store["hidden"], "logits": store["logits"],
            "prefill_hidden": ev.last_prefill_hidden[0].float().cpu(), "peaks": peaks,
            "prefill_time": ev.last_stats.get("prefill_time")}


def compare(off, on):
    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

    return {
        "cos_hidden": cos(off["hidden"], on["hidden"]),
        "max_abs_hidden": (off["hidden"] - on["hidden"]).abs().max().item(),
        "cos_prefill_hidden": cos(off["prefill_hidden"], on["prefill_hidden"]),
        "max_abs_prefill_hidden": (off["prefill_hidden"] - on["prefill_hidden"]).abs().max().item(),
        "cos_logits": cos(off["logits"], on["logits"]),
        "max_abs_logits": (off["logits"] - on["logits"]).abs().max().item(),
        "argmax_equal": bool(off["logits"].argmax() == on["logits"].argmax()),
        "answer_off": off["answer"],
        "answer_on": on["answer"],
        "answer_equal": off["answer"] == on["answer"],
        "peaks": {"off": off["peaks"], "on": on["peaks"]},
        "prefill_time": {"off": off["prefill_time"], "on": on["prefill_time"]},
    }


def main():
    parser = build_parser()
    parser.add_argument("--max_questions", type=int, default=3, help="Samples checked (dataset order)")
    parser.add_argument("--out", type=str, default=None, help="JSON output path")
    args = parser.parse_args()
    validate_args(parser, args)
    if args.prefill_chunk_tokens <= 0:
        parser.error("--prefill_chunk_tokens N > 0 is the chunk size compared against one call per block")
    chunk_tokens = args.prefill_chunk_tokens

    ev = OfflineVideoEval(**evaluator_kwargs(args))
    dataset = ev.load_dataset(args.dataset, args.data_path)
    apply_video_list(dataset, args)
    items = dataset.data[:args.max_questions]

    rows = []
    for i, item in enumerate(items):
        inputs = ev.prepare_video_input(item["video"], format_question(item, args.dataset), i == 0)
        token_per_frame = int(inputs["video_grid_thw"][0, 1:].prod().item()) // 4  # patch merger
        ev.apply_kv_budget(token_per_frame)
        off = run_once(ev, inputs, 0)
        on = run_once(ev, inputs, chunk_tokens)
        row = {"video_name": str(item["video_name"]), "question_id": item.get("question_id"),
               "frames": ev.last_stats.get("total_frames"), "token_per_frame": token_per_frame,
               "block_size": ev.block_size, "compress_frame_num": ev.compress_frame_num,
               "prefill_chunk_tokens": chunk_tokens, **compare(off, on)}
        print(json.dumps(row), flush=True)
        rows.append(row)
        del inputs, off, on

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"config": dict(ev.experiment_config(args.dataset), prefill_chunk_tokens=chunk_tokens),
                       "args": vars(args), "git": git_repo_state(), "rows": rows}, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
