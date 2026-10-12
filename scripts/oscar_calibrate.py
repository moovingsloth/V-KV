"""
OSCAR calibration for Qwen2-VL / Qwen2.5-VL: dump post-RoPE Q / K / V, then fit the rotations with the submodule

    python scripts/oscar_calibrate.py --model_path <model> --data_path <MLVU dir> --output_dir results/oscar/<tag>

1. Runs the FP16 InfiniPot-V block path (same frame sampling and budget as the evaluation) on --num_videos MLVU
   videos, one per task in turn, and records the query, key and value of every LLM layer at the attention call
   (after M-RoPE, i.e. exactly what the KV cache holds). Vision tokens are subsampled to about --tokens_per_video per
   video (the same positions in every layer); text tokens (system prompt and question) are all kept.
   Calibration uses MLVU, not the Video-MME evaluation set.
2. Writes them in the layout of third_party/OSCAR/rotation/compute_kv_rotation.py
   (<output_dir>/qkv_dumps/layer_<i>/{q,k,v}/<video + 1>.pt, [tokens, heads, head_dim]) and runs it with
   --method qqt_sst --composition r_h_pbr (OSCAR's default recipe):
       keys:   R_K = U_Q H P_br, U_Q = eigenbasis of the GQA-grouped query covariance Q^T Q
       values: R_V = U_S H P_br, U_S = eigenbasis of the attention-weighted value covariance
   -> <output_dir>/k_rotation_qqt_r_h_pbr.pt, v_rotation_sst_r_h_pbr.pt (pass <output_dir> as --oscar_rotation_dir)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from dataset_utils import format_question  # noqa: E402
from qwen_inference_ovu import OfflineVideoEval  # noqa: E402
from quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION, load_oscar_rotations  # noqa: E402

COMPUTE_SCRIPT = os.path.join(ROOT, "third_party", "OSCAR", "rotation", "compute_kv_rotation.py")
TEXT_CALL_MAX = 512  # attention calls with at most this many new tokens are text (question) and kept whole


class QKVCapture:
    """Wraps the registered attention functions and records the new tokens' q / k / v of the LLM layers"""

    def __init__(self, model):
        self.layer_of = {id(layer.self_attn): i for i, layer in enumerate(model.model.language_model.layers)}
        self.num_layers = len(self.layer_of)
        self.keep_prob = 1.0
        self.video_idx = 0
        self.active = False
        self.reset()

    def reset(self):
        self.calls = [0] * self.num_layers
        self.data = [{"q": [], "k": [], "v": []} for _ in range(self.num_layers)]

    def _pick(self, layer, n):
        """Token indices of this call; the same in every layer (calls arrive in the same order per layer)"""
        call = self.calls[layer]
        self.calls[layer] += 1
        if n <= TEXT_CALL_MAX or self.keep_prob >= 1.0:
            return None
        g = torch.Generator().manual_seed(self.video_idx * 1_000_003 + call)
        m = max(1, round(n * self.keep_prob))
        return torch.randperm(n, generator=g)[:m].sort().values

    def record(self, module, query, key, value):
        layer = self.layer_of.get(id(module))
        if not self.active or layer is None:
            return
        n = query.shape[2]  # query [1, Hq, n, D]; key / value [1, Hkv, L, D] with the n new tokens last
        idx = self._pick(layer, n)
        parts = {"q": query[0], "k": key[0, :, -n:], "v": value[0, :, -n:]}
        for name, t in parts.items():
            t = t.transpose(0, 1)  # [n, heads, D]
            if idx is not None:
                t = t[idx.to(t.device)]
            self.data[layer][name].append(t.to(torch.bfloat16).cpu())

    def install(self, names=("flash_attention_2", "sdpa")):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
        for name in names:
            original = ALL_ATTENTION_FUNCTIONS[name]

            def forward(module, query, key, value, attention_mask, *args, _original=original, **kwargs):
                self.record(module, query, key, value)
                return _original(module, query, key, value, attention_mask, *args, **kwargs)
            AttentionInterface.register(name, forward)

    def save(self, dump_dir, chunk_id):
        counts = set()
        for layer, parts in enumerate(self.data):
            for name, chunks in parts.items():
                t = torch.cat(chunks, dim=0)
                counts.add(t.shape[0])
                path = os.path.join(dump_dir, f"layer_{layer}", name)
                os.makedirs(path, exist_ok=True)
                torch.save(t, os.path.join(path, f"{chunk_id}.pt"))
        assert len(counts) == 1, f"layers captured different token counts: {counts}"
        return counts.pop()


def pick_videos(dataset, num_videos):
    """One video per MLVU task in turn (tasks sorted by name), first questions first"""
    by_task = {}
    for item in dataset.data:
        by_task.setdefault(item["task_type"], {}).setdefault(item["video"], item)
    queues = [list(by_task[t].values()) for t in sorted(by_task)]
    picked = []
    while len(picked) < num_videos and any(queues):
        for q in queues:
            if q and len(picked) < num_videos:
                picked.append(q.pop(0))
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset", default="mlvu")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_videos", type=int, default=8)
    parser.add_argument("--tokens_per_video", type=int, default=4096, help="Vision tokens kept per video (about)")
    parser.add_argument("--max_frames_num", type=int, default=768)
    parser.add_argument("--block_size", type=int, default=46)
    parser.add_argument("--compress_frame_num", type=int, default=34)
    parser.add_argument("--query_ratio", type=float, default=0.125)
    parser.add_argument("--video_max_pixels", type=int, default=0)
    parser.add_argument("--video_total_pixels", type=int, default=24576 * 28 * 28)
    parser.add_argument("--head_dim", type=int, default=128)
    parser.add_argument("--keep_dumps", action="store_true", help="Keep the Q/K/V dumps (several GB)")
    args = parser.parse_args()

    dump_dir = os.path.join(args.output_dir, "qkv_dumps")
    if os.path.exists(dump_dir):
        shutil.rmtree(dump_dir)  # chunks of an earlier run would be mixed into the fit
    os.makedirs(dump_dir)

    ev = OfflineVideoEval(
        model_path=args.model_path, max_frames_num=args.max_frames_num, block_size=args.block_size,
        compress_frame_num=args.compress_frame_num, compression_method="infinipot-v", query_ratio=args.query_ratio,
        video_max_pixels=args.video_max_pixels, video_total_pixels=args.video_total_pixels, kv_bits=16,
    )
    ev.MAX_GEN_TOKENS = 1  # only the question's forward pass is needed
    capture = QKVCapture(ev.model)
    capture.install()

    dataset = ev.load_dataset(args.dataset, args.data_path)
    videos = pick_videos(dataset, args.num_videos)
    meta = {"args": vars(args), "videos": []}
    for i, item in enumerate(videos):
        start = time.time()
        inputs = ev.prepare_video_input(item["video"], format_question(item, args.dataset))
        n_vis = int((inputs["input_ids"] == ev.model.config.video_token_id).sum())
        capture.reset()
        capture.video_idx = i
        capture.keep_prob = min(1.0, args.tokens_per_video / n_vis)
        capture.active = True
        frames = inputs["video_grid_thw"][0, 0].item()
        if ev.block_size > 0 and frames > 0:
            ev.block_process(inputs)
        capture.active = False
        n = capture.save(dump_dir, i + 1)  # chunk 0 is skipped by compute_kv_rotation.py ("warmup")
        meta["videos"].append({"video": item["video"], "task_type": item["task_type"], "frames": frames,
                               "vision_tokens": n_vis, "captured_tokens": n})
        print(f"[{i + 1}/{len(videos)}] {item['task_type']} {os.path.basename(item['video'])}: {frames} frames, "
              f"{n_vis} vision tokens, captured {n} ({time.time() - start:.1f}s)", flush=True)
        del inputs
        torch.cuda.empty_cache()

    print("Fitting rotations with", COMPUTE_SCRIPT, flush=True)
    subprocess.run([sys.executable, COMPUTE_SCRIPT, "--dump-path", dump_dir, "--output-dir", args.output_dir,
                    "--method", "qqt_sst", "--composition", "r_h_pbr", "--head-dim", str(args.head_dim)], check=True)
    num_layers = capture.num_layers
    for name in (OSCAR_K_ROTATION, OSCAR_V_ROTATION):
        load_oscar_rotations(os.path.join(args.output_dir, name), num_layers, args.head_dim)  # validates
    meta["oscar_commit"] = subprocess.run(["git", "-C", os.path.dirname(COMPUTE_SCRIPT), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip()
    meta["total_captured_tokens"] = sum(v["captured_tokens"] for v in meta["videos"])
    with open(os.path.join(args.output_dir, "calibration.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if not args.keep_dumps:
        shutil.rmtree(dump_dir)
    print(f"Rotations in {args.output_dir} ({meta['total_captured_tokens']} tokens per layer)")


if __name__ == "__main__":
    main()
