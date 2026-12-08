"""
Save raw material for offline analysis of KV quantization (INT4 / INT2 / OSCAR) on real Video-MME caches

    python scripts/analysis/dump_kv_analysis.py --model_path <Qwen2-VL-7B> --out results/kv_dump/<tag> \
        --oscar_rotation_dir results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096

Per video (same 9 videos as scripts/analysis/analyze_kv_quant.py: the first --per_duration of each duration), the full KV cache
is prefilled block by block without compression (paper sampling). Saved:
  - what any quantizer can be re-applied to offline: the FP16 K / V of every token (post-M-RoPE, exactly what the
    cache holds), the question tokens' queries, a sample of vision-token queries (as seen during prefill), and
    per-token metadata (type, frame, row / column in the frame grid, M-RoPE position ids);
  - what needs a forward pass: for each quantization mode, the vision part of the cache is replaced by its
    quantize -> dequantize image (system and question tokens stay FP16, as in the INT path) and the question runs
    once, recording every layer's hidden states of the question tokens and the next-token log-probs at the answer
    position (the answer is the first generated token: "Respond with only the letter").

Modes (--modes): fp16 (reference), int4 / int2 (quant_kv minmax: groups of 64, key channel norm from this video's
vision tokens), oscar2 (OSCAR as published: calibrated rotation + per-row clip 0.96 / 0.92), oscar2c (the same after
subtracting the per-channel key mean of this video's vision tokens: Qwen2's k_proj bias puts most key energy in a
common offset), and ablations of oscar2c: oscar2c_noclip (no clipping), hadamard2c (Hadamard rotation instead of the
calibrated one), uq2c (calibrated eigenbasis U without Hadamard / permutation). With one quantization group per row,
OSCAR's bit-reversal permutation has no effect. Values are never centered.

Layout of <out>/<NN>_<duration>_<video id>/ (written to <dir>.partial, then renamed; finished videos are skipped):
  meta.json            video, question, choices, answer, duration, frames, tokens per frame, grid, sizes, settings
  tokens.pt            type [L] int8 (0 system, 1 vision, 2 question/text), frame / row / col [L] int32 (-1 if not
                       vision), rope_pos [3, L] int64 (M-RoPE t / h / w), L = cache length incl. question tokens
  kv/layer_XX.pt       k, v [Hkv, L, D] (FP16 forward, question tokens last); q_text [Hq, Q, D] (question tokens);
                       q_vision [Hq, n, D] and q_vision_pos [n] (vision queries during prefill); dtype --save_dtype
  modes/<mode>.pt      hidden [layers + 1, Q, hidden] fp16 (question tokens, embeddings first), logprobs_last [vocab]
                       fp32 (answer position), option_logprobs [4] (A-D)
  summary.json         per mode: predicted letter, correct, option probs, answer margin, KL(fp16 || mode) at the answer
                       position, per-layer cosine similarity / relative error of the question hidden states vs fp16
<out>/index.json lists the finished videos, <out>/run.json the settings and code versions, <out>/oscar_rotations.pt
the rotations R, eigenbases U and eigenvalues used (per layer, K and V). <out>/README.md repeats this layout.

Disk: about 2 * layers * Hkv * L * D * 2 B per video (Qwen2-VL-7B: 2.9 GB at L = 50K, ~20 GB for the 9 videos).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "OSCAR", "rotation"))

import compute_kv_rotation as oscar_rot  # noqa: E402
from vkv.dataset_utils import format_question  # noqa: E402
from vkv.quant_kv import (OSCAR_CLIP_K, OSCAR_CLIP_V, OSCAR_K_ROTATION, OSCAR_V_ROTATION,  # noqa: E402
                      dequantize_groups, load_oscar_rotations, oscar_dequantize, oscar_quantize, quantize_groups)

ALL_MODES = ("fp16", "int4", "int2", "oscar2", "oscar2c", "oscar2c_noclip", "hadamard2c", "uq2c")
ROTATION_MODES = ("oscar2", "oscar2c", "oscar2c_noclip", "uq2c")
OPTIONS = ("A", "B", "C", "D")
TOKEN_SYSTEM, TOKEN_VISION, TOKEN_TEXT = 0, 1, 2


# ---------------------------------------------------------------------------
# Quantizers (vision tokens of one layer: k, v [Hkv, n, D] float32 -> same)
# ---------------------------------------------------------------------------

def minmax_kv(k, v, bits, group=64):
    """quant_kv's minmax format: key channel mean / std over the tokens (stored fp16), groups of 64"""
    mean = k.mean(dim=1, keepdim=True)
    std = k.std(dim=1, keepdim=True)
    std = torch.maximum(std, 0.1 * std.median(dim=-1, keepdim=True).values).clamp_min(1e-4)
    mean, std = mean.half().float(), std.half().float()
    kq = dequantize_groups(*quantize_groups((k - mean) / std, bits, group), bits, torch.float32, group) * std + mean
    vq = dequantize_groups(*quantize_groups(v, bits, group), bits, torch.float32, group)
    return kq, vq


def rotated_kv(k, v, rot_k, rot_v, clip_k, clip_v, bits=2, center_keys=False):
    """Rotate, clip, quantize per row; center_keys subtracts the per-channel key mean (stored fp16) first"""
    mean = k.mean(dim=1, keepdim=True).half().float() if center_keys else torch.zeros(1, device=k.device)
    kq = oscar_dequantize(*oscar_quantize(k - mean, rot_k, clip_k, bits), rot_k, bits, torch.float32) + mean
    vq = oscar_dequantize(*oscar_quantize(v, rot_v, clip_v, bits), rot_v, bits, torch.float32)
    return kq, vq


def load_rotation_parts(rot_dir, num_layers, head_dim):
    """Composed OSCAR rotations R = U H P_br and the eigenbases U = R P^T H^T, per layer, for K and V"""
    out = {}
    hadamard = oscar_rot.build_hadamard(head_dim)
    for name, fname in (("k", OSCAR_K_ROTATION), ("v", OSCAR_V_ROTATION)):
        path = os.path.join(rot_dir, fname)
        rot = load_oscar_rotations(path, num_layers, head_dim)
        layers = torch.load(path, map_location="cpu")["layers"]
        eig = torch.stack([layers.get(i, layers.get(str(i)))["eigenvalues"].double() for i in range(num_layers)])
        u = torch.stack([(rot[i].double() @ oscar_rot.make_br_perm_matrix(eig[i]).T @ hadamard.T).float()
                         for i in range(num_layers)])
        out[name] = {"rotation": rot, "eigenbasis": u, "eigenvalues": eig.float()}
    return out


class Quantizers:
    def __init__(self, rotations=None, head_dim=128):
        self.rot = rotations
        self.hadamard = oscar_rot.build_hadamard(head_dim).float()

    def __call__(self, mode, layer, k, v):
        if mode == "int4":
            return minmax_kv(k, v, 4)
        if mode == "int2":
            return minmax_kv(k, v, 2)
        if mode == "hadamard2c":
            h = self.hadamard.to(k.device)
            return rotated_kv(k, v, h, h, OSCAR_CLIP_K, OSCAR_CLIP_V, center_keys=True)
        if mode not in ROTATION_MODES:
            raise ValueError(f"Unknown mode {mode}")
        key = "eigenbasis" if mode == "uq2c" else "rotation"
        rk, rv = self.rot["k"][key][layer].to(k.device), self.rot["v"][key][layer].to(k.device)
        clip_k, clip_v = (0.0, 0.0) if mode == "oscar2c_noclip" else (OSCAR_CLIP_K, OSCAR_CLIP_V)
        return rotated_kv(k, v, rk, rv, clip_k, clip_v, center_keys=mode != "oscar2")


# ---------------------------------------------------------------------------
# Query capture (attention hook)
# ---------------------------------------------------------------------------

class QueryCapture:
    """Records LLM-layer queries: a fixed sample of vision positions during prefill, all question tokens"""

    def __init__(self, model):
        self.layer_of = {id(layer.self_attn): i for i, layer in enumerate(model.model.language_model.layers)}
        self.mode = None  # None, "vision" (prefill) or "text" (question forward)
        self.vision_pos = None  # sorted global positions to keep during prefill
        self.reset()

    def reset(self):
        n = len(self.layer_of)
        self.vision = [[] for _ in range(n)]
        self.vision_got = [[] for _ in range(n)]
        self.text = [None] * n

    def record(self, module, query, key):
        layer = self.layer_of.get(id(module))
        if self.mode is None or layer is None:
            return
        n_new = query.shape[2]
        if self.mode == "text":
            self.text[layer] = query[0].detach().cpu()
            return
        start = key.shape[2] - n_new  # global position of the first new token (prefill without compression)
        pos = self.vision_pos
        sel = pos[(pos >= start) & (pos < start + n_new)]
        if len(sel):
            self.vision[layer].append(query[0, :, (sel - start).to(query.device)].detach().cpu())
            self.vision_got[layer].append(sel)

    def install(self, names=("flash_attention_2", "sdpa")):
        for name in names:
            original = ALL_ATTENTION_FUNCTIONS[name]

            def forward(module, query, key, value, attention_mask, *args, _original=original, **kwargs):
                self.record(module, query, key)
                return _original(module, query, key, value, attention_mask, *args, **kwargs)
            AttentionInterface.register(name, forward)


# ---------------------------------------------------------------------------
# One video
# ---------------------------------------------------------------------------

def token_metadata(input_ids, video_token_id, system_size, grid_rows, grid_cols, rope_pos, cache_len):
    """Per cache position (system + vision + question, in input order): type, frame, row, col, M-RoPE position"""
    ids = input_ids[0, :cache_len].cpu()
    is_vis = ids == video_token_id
    ttype = torch.full((cache_len,), TOKEN_TEXT, dtype=torch.int8)
    ttype[:system_size] = TOKEN_SYSTEM
    ttype[is_vis] = TOKEN_VISION
    frame = torch.full((cache_len,), -1, dtype=torch.int32)
    row, col = frame.clone(), frame.clone()
    vis_idx = torch.arange(int(is_vis.sum()), dtype=torch.int32)
    T = grid_rows * grid_cols
    frame[is_vis], row[is_vis], col[is_vis] = vis_idx // T, (vis_idx % T) // grid_cols, vis_idx % grid_cols
    return {"type": ttype, "frame": frame, "row": row, "col": col, "rope_pos": rope_pos[:, 0, :cache_len].cpu()}


def dump_video(ev, capture, quant, inputs, item, out_dir, modes, option_ids, save_dtype=torch.bfloat16,
               n_vision_queries=4096, seed=0):
    """Prefill, save the raw cache and run every mode's question forward. Returns the summary dict."""
    model = ev.model
    input_ids = inputs["input_ids"]
    vid = model.config.video_token_id
    frames = inputs["video_grid_thw"][0, 0].item()
    merge = 2  # Qwen2-VL / Qwen2.5-VL spatial merge
    grid_rows = inputs["video_grid_thw"][0, 1].item() // merge
    grid_cols = inputs["video_grid_thw"][0, 2].item() // merge
    mask_idx = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
    system_size = input_ids[0, :mask_idx[0] - 1].shape[-1] + 1
    inst_size = input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1
    T = int((input_ids == vid).sum() // frames)
    assert T == grid_rows * grid_cols, (T, grid_rows, grid_cols)
    s0, s1 = system_size, system_size + frames * T

    g = torch.Generator().manual_seed(seed)
    n_q = min(n_vision_queries, s1 - s0)
    capture.reset()
    capture.vision_pos = (s0 + torch.randperm(s1 - s0, generator=g)[:n_q]).sort().values
    capture.mode = "vision"
    start = time.time()
    try:
        with torch.inference_mode():
            pkv, pos_full = ev._block_wise_prefill(inputs, input_ids, DynamicCache(), system_size, inst_size, T,
                                                   input_ids.shape[1] - system_size - inst_size, frames)
    finally:
        capture.mode = None
    prefill_time = time.time() - start
    L0 = pkv.get_seq_length()
    assert L0 == s1, (L0, s1)
    post = input_ids[:, mask_idx[-1] + 1:]  # vision end + question + assistant prompt
    Q = post.shape[1]
    pos = torch.arange(Q, device=post.device).expand(1, -1)
    pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
    rope_all = torch.cat([pos_full[:, :, :L0], pos], dim=2)

    # FP16 vision K / V on the CPU, to restore the cache between modes
    orig = [(layer.keys[0, :, s0:s1].to("cpu", copy=True), layer.values[0, :, s0:s1].to("cpu", copy=True))
            for layer in pkv.layers]
    num_layers, H, D = len(orig), orig[0][0].shape[0], orig[0][0].shape[-1]

    tmp_dir = out_dir + ".partial"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(os.path.join(tmp_dir, "kv"))
    os.makedirs(os.path.join(tmp_dir, "modes"))

    ans = OPTIONS.index(item["answer"]) if item.get("answer") in OPTIONS else None
    summary = {"modes": {}}
    ref_hidden = ref_logprobs = None
    for mode in modes:
        with torch.inference_mode():
            for l, layer in enumerate(pkv.layers):
                k, v = orig[l][0].to(layer.keys.device), orig[l][1].to(layer.keys.device)
                if mode != "fp16":
                    kq, vq = quant(mode, l, k.float(), v.float())
                    k, v = kq.to(layer.keys.dtype), vq.to(layer.values.dtype)
                layer.keys[0, :, s0:s1] = k
                layer.values[0, :, s0:s1] = v
            capture.mode = "text" if mode == "fp16" else None
            try:
                out = model(post, past_key_values=pkv, position_ids=pos, output_hidden_states=True)
            finally:
                capture.mode = None
        hidden = torch.stack([h[0] for h in out.hidden_states]).to("cpu", torch.float16)  # [layers + 1, Q, hidden]
        logprobs = F.log_softmax(out.logits[0, -1].float(), dim=-1).cpu()
        if mode == "fp16":
            ref_hidden, ref_logprobs = hidden.float(), logprobs
            for l, layer in enumerate(pkv.layers):  # full FP16 cache with the question tokens, before cropping
                torch.save({"k": layer.keys[0].to("cpu", save_dtype), "v": layer.values[0].to("cpu", save_dtype),
                            "q_text": capture.text[l].to(save_dtype),
                            "q_vision": torch.cat(capture.vision[l], dim=1).to(save_dtype),
                            "q_vision_pos": torch.cat(capture.vision_got[l])},
                           os.path.join(tmp_dir, "kv", f"layer_{l:02d}.pt"))
        pkv.crop(L0)
        del out
        opt = logprobs[option_ids]
        pred = OPTIONS[int(opt.argmax())]
        top_id = int(logprobs.argmax())
        entry = {
            "pred_option": pred,
            "correct": ans is not None and pred == OPTIONS[ans],
            "top_token_id": top_id,
            "top_token_is_option": top_id in option_ids,
            "option_probs": opt.exp().tolist(),
            "option_mass": float(opt.exp().sum()),
        }
        if ans is not None:  # log-prob of the answer minus the best wrong option
            entry["answer_margin"] = float(opt[ans] - torch.cat([opt[:ans], opt[ans + 1:]]).max())
        if mode != "fp16":
            entry["kl_fp16_mode_last"] = float((ref_logprobs.exp() * (ref_logprobs - logprobs)).sum())
            h, r = hidden.float(), ref_hidden
            entry["hidden_cos_mean"] = F.cosine_similarity(h, r, dim=-1).mean(dim=1).tolist()  # per layer
            entry["hidden_cos_last"] = F.cosine_similarity(h[:, -1], r[:, -1], dim=-1).tolist()
            entry["hidden_rel_err_last"] = ((h[:, -1] - r[:, -1]).norm(dim=-1)
                                            / r[:, -1].norm(dim=-1).clamp_min(1e-9)).tolist()
        summary["modes"][mode] = entry
        torch.save({"hidden": hidden, "logprobs_last": logprobs, "option_logprobs": opt},
                   os.path.join(tmp_dir, "modes", f"{mode}.pt"))

    # Leave the cache as FP16 (a caller may keep using it)
    with torch.inference_mode():
        for l, layer in enumerate(pkv.layers):
            layer.keys[0, :, s0:s1] = orig[l][0].to(layer.keys.device)
            layer.values[0, :, s0:s1] = orig[l][1].to(layer.values.device)

    torch.save(token_metadata(input_ids, vid, system_size, grid_rows, grid_cols, rope_all, L0 + Q),
               os.path.join(tmp_dir, "tokens.pt"))
    meta = {
        "video": item.get("video"), "video_name": item.get("video_name"), "duration": item.get("duration"),
        "question": item.get("questions"), "choices": item.get("choices"), "answer": item.get("answer"),
        "task_type": item.get("task_type"), "frames": frames, "tokens_per_frame": T,
        "grid_rows": grid_rows, "grid_cols": grid_cols, "system_tokens": system_size,
        "vision_tokens": s1 - s0, "question_tokens": Q, "cache_len": L0 + Q, "layers": num_layers,
        "kv_heads": H, "head_dim": D, "vision_query_samples": n_q, "prefill_time": prefill_time,
        "save_dtype": str(save_dtype).replace("torch.", ""), "option_token_ids": list(option_ids),
        "modes": list(modes),
    }
    with open(os.path.join(tmp_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(tmp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp_dir, out_dir)
    return summary


def pick_videos(data, per_duration):
    """The first per_duration videos of each duration (scripts/analysis/analyze_kv_quant.py's choice)"""
    picked, seen = [], set()
    for dur in ("short", "medium", "long"):
        for x in data:
            if x["duration"] == dur and x["video"] not in seen and sum(
                    p["duration"] == dur for p in picked) < per_duration:
                picked.append(x)
                seen.add(x["video"])
    return picked


def git_state(path):
    head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True,
                                text=True).stdout.strip())
    return {"commit": head, "dirty": dirty}


def main():
    from vkv.qwen_inference_ovu import OfflineVideoEval

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_duration", type=int, default=3)
    ap.add_argument("--modes", default=",".join(ALL_MODES), help="Comma-separated, fp16 first")
    ap.add_argument("--oscar_rotation_dir", default=None, help=f"Needed for {', '.join(ROTATION_MODES)}")
    ap.add_argument("--vision_query_samples", type=int, default=4096)
    ap.add_argument("--save_dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    modes = args.modes.split(",")
    unknown = set(modes) - set(ALL_MODES)
    if unknown or modes[0] != "fp16":
        ap.error(f"--modes must start with fp16 and use {ALL_MODES} (unknown: {sorted(unknown)})")
    if any(m in ROTATION_MODES for m in modes) and not args.oscar_rotation_dir:
        ap.error("--oscar_rotation_dir is needed for the OSCAR modes")
    os.makedirs(args.out, exist_ok=True)

    ev = OfflineVideoEval(args.model_path, max_frames_num=768, block_size=32, compress_frame_num=0,
                          compression_method="none", load_dumped=True, video_max_pixels=0,
                          video_total_pixels=24576 * 28 * 28)
    cfg = getattr(ev.model.config, "text_config", ev.model.config)
    num_layers, head_dim = cfg.num_hidden_layers, cfg.hidden_size // cfg.num_attention_heads
    quant = Quantizers(None, head_dim)
    if args.oscar_rotation_dir:
        quant.rot = load_rotation_parts(args.oscar_rotation_dir, num_layers, head_dim)
        torch.save(quant.rot, os.path.join(args.out, "oscar_rotations.pt"))
    capture = QueryCapture(ev.model)
    capture.install()
    option_ids = [ev.processor.tokenizer.convert_tokens_to_ids(o) for o in OPTIONS]

    run_meta = {
        "args": vars(args), "modes": modes, "repo": git_state(ROOT),
        "oscar": git_state(os.path.join(ROOT, "third_party", "OSCAR")),
        "oscar_clip": {"k": OSCAR_CLIP_K, "v": OSCAR_CLIP_V}, "minmax": {"group": 64, "key_channel_norm": True},
        "key_centering": "per-channel mean of the video's vision keys (fp16), modes ending in c / containing 2c",
        "settings": {"block_size": 32, "compression": "none (full KV)", "max_frames": 768, "video_max_pixels": 0,
                     "video_total_pixels": 24576 * 28 * 28},
    }
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(run_meta, f, indent=1)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("Written by scripts/analysis/dump_kv_analysis.py.\n\n```\n" + __doc__.strip() + "\n```\n")

    data = ev.load_dataset("videomme", None).data
    index_path = os.path.join(args.out, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else []
    done = {e["dir"] for e in index}
    for i, item in enumerate(pick_videos(data, args.per_duration)):
        name = f"{i:02d}_{item['duration']}_{os.path.splitext(os.path.basename(item['video']))[0]}"
        if name in done:
            print(f"[{i + 1}] {name} already saved", flush=True)
            continue
        start = time.time()
        inputs = ev.prepare_video_input(item["video"], format_question(item, "videomme"))
        summary = dump_video(ev, capture, quant, inputs, item, os.path.join(args.out, name), modes, option_ids,
                             getattr(torch, args.save_dtype), args.vision_query_samples, args.seed + i)
        index.append({"dir": name, "duration": item["duration"], "video": item["video"],
                      "correct": {m: s["correct"] for m, s in summary["modes"].items()}})
        with open(index_path, "w") as f:
            json.dump(index, f, indent=1)
        line = " ".join(f"{m}={s['pred_option']}{'+' if s['correct'] else '-'}" for m, s in summary["modes"].items())
        print(f"[{i + 1}] {name}: answer {item['answer']} | {line} ({time.time() - start:.0f}s)", flush=True)
        del inputs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
