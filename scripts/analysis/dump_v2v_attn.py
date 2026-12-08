"""
Video-to-video attention dump: every video token as the query, all tokens as keys (Full KV, Qwen2-VL-7B).

    python scripts/analysis/dump_v2v_attn.py --model_path <Qwen2-VL-7B-Instruct> \
        --out /data/dlehddnjs245/tmp/attn_kv_1118_v2v --slot 1 --expect_video needle_11.mp4

Same model, sampling and cache as the qt_vdim dump (scripts/analysis/dump_qt_vdim.sbatch, attn_kv_1117_qt_vdim):
max_frames 768 (-> 384 frame groups), total_pixels 24576*28*28, no pooling, low_mem_prefill on, Full KV
(no eviction, fp16/bf16 cache), prefill block 32 frames, slots from scripts/analysis/attn_kv_maps_videos.json
(slot 1 = MLVU 2_needle/needle_11.mp4 Q206, slot 3 = Video-MME long TGom0uiW130).

The prefill attention hooks hand every forward's video query rows to scripts/analysis/v2v_math.py (V2VAccumulator),
which computes causal softmax rows in chunks (default 32 rows x 28 heads x N keys, fp32) and keeps
only reductions. Writes $OUT/slotXX_<dataset>/fullkv/
  v2v_<tag>.npz       (tag = selected layers, L00-27 by default; arrays [Ls, ...] over meta 'layers')
    frame_prob    [Ls, Hq, F, F] fp16   M[i, j] = mean over query tokens of frame i of sum_{k in frame j} P
    frame_pv      [Ls, Hq, F, F] fp16   same with P_k * ||v_k|| renormalised per query row (output share)
    system_prob / first_prob / other_prob  [Ls, Hq, F] fp32  per query frame: mass on all system tokens
                  (0..system_end-1), on key 0 alone, on anything else (0 for video queries, a check)
    system_pv / first_pv / other_pv        [Ls, Hq, F] fp32  same for the P*||v|| version
    key_mean_prob [Ls, Hq, N] fp32      sum over all video query rows of P[:, k] / number of video rows
    key_visible_queries [N] int32       video rows that can see key k (causal); mean over those =
                                        key_mean_prob * n_video_rows / key_visible_queries
    v_norm        [L, Hkv, N] fp16      L2 norm of cache V per token and KV head (all layers)
    summary_<x>_{prob,pv} [Ls, Hq]      x = diag, prev, near2, video, diag_frac, prev_frac (v2v_math.frame_summaries)
    token_type [N] int8 (0 system, 1 vision, 2 text), token_frame [N] int32, layers [Ls]
  v2v_meta_<tag>.json frames, tokens per frame, token ranges, shapes, checks, timings, git commit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

from attn_kv_math import segment_bounds, token_metadata  # noqa: E402
from dump_attn_kv_maps import (  # noqa: E402
    DEFAULT_MANIFEST,
    DEFAULT_MAX_FRAMES,
    DEFAULT_TOTAL_PIXELS,
    AttentionHooks,
    _save_npz_atomic,
    apply_mode_settings,
    git_state,
    load_manifest,
    resolve_item,
)
from v2v_math import V2VAccumulator, frame_summaries, key_visible_queries, layer_tag, parse_layers  # noqa: E402

V2V_KIND = "v2v (video-token queries: frame x frame attention, P*||v|| share, key means, V norms)"


def video_layout(input_ids: torch.Tensor, video_grid_thw: torch.Tensor, video_token_id: int, merge: int = 2) -> dict:
    """Token ranges of one video prompt (same convention as analyze_qt_vdim)."""
    frames = int(video_grid_thw[0, 0].item())
    grid_rows = int(video_grid_thw[0, 1].item() // merge)
    grid_cols = int(video_grid_thw[0, 2].item() // merge)
    is_vid = input_ids[0] == video_token_id
    mask_idx = is_vid.nonzero(as_tuple=True)[0]
    if mask_idx.numel() == 0:
        raise RuntimeError("no video tokens in the prompt")
    system_size = int(mask_idx[0])  # system prompt + <|vision_start|>
    n_vis = int(is_vid.sum())
    if int(mask_idx[-1]) - int(mask_idx[0]) + 1 != n_vis:
        raise RuntimeError("video tokens are not contiguous")
    if n_vis % frames:
        raise RuntimeError(f"{n_vis} video tokens not divisible by {frames} frames")
    tpf = n_vis // frames
    if tpf != grid_rows * grid_cols:
        raise RuntimeError(f"tokens_per_frame {tpf} != {grid_rows}*{grid_cols}")
    inst_size = int(input_ids[0, int(mask_idx[-1]) + 2:].shape[-1] + 1)
    n_post = int(input_ids.shape[1] - int(mask_idx[-1]) - 1)
    total_len = system_size + n_vis + n_post
    return {"frames": frames, "grid_rows": grid_rows, "grid_cols": grid_cols, "tokens_per_frame": tpf,
            "system_size": system_size, "inst_size": inst_size, "vision_tokens": n_vis, "post_tokens": n_post,
            "video_start": system_size, "video_end": system_size + n_vis, "total_len": total_len,
            "bounds": segment_bounds(system_size, n_vis, n_post)}


def run_v2v(ev, hooks: AttentionHooks, inputs, item: dict, out_dir: str, *, layers_spec: str, row_chunk: int,
            rel_tol: float, formatted_question: str, slot: int) -> dict:
    model = ev.model
    input_ids = inputs["input_ids"]
    lay = video_layout(input_ids, inputs["video_grid_thw"], model.config.video_token_id)
    cfg = getattr(model.config, "text_config", model.config)
    n_q_heads, n_kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    n_layers = hooks.n_layers
    layers = parse_layers(layers_spec, n_layers)
    tag = layer_tag(layers)
    npz_name, meta_name = f"v2v_{tag}.npz", f"v2v_meta_{tag}.json"
    meta_path = os.path.join(out_dir, meta_name)
    if os.path.isfile(meta_path) and os.path.isfile(os.path.join(out_dir, npz_name)):
        print(f"v2v: {meta_path} already saved; skipping (use a new --out to redo)", flush=True)
        with open(meta_path) as f:
            return json.load(f)
    if os.path.exists(os.path.join(out_dir, npz_name)) or os.path.exists(meta_path):
        raise RuntimeError(f"partial v2v output for {tag} in {out_dir}; use a new --out instead of overwriting")
    total_len, vs, ve = lay["total_len"], lay["video_start"], lay["video_end"]
    F, T = lay["frames"], lay["tokens_per_frame"]
    q_start = lay["bounds"]["question_start"]
    print(f"v2v: slot {slot} N={total_len} system={lay['system_size']} video={vs}..{ve - 1} frames={F} "
          f"tokens_per_frame={T} ({lay['grid_rows']}x{lay['grid_cols']}) post={lay['post_tokens']} "
          f"layers={tag} heads={n_q_heads}/{n_kv_heads} row_chunk={row_chunk}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    acc = V2VAccumulator(layers, n_q_heads, n_kv_heads, total_len, system_size=lay["system_size"], video_start=vs,
                         frames=F, tokens_per_frame=T, row_chunk=row_chunk, rel_tol=rel_tol, log_every=1)
    restore = (hooks.collect_attn2d, hooks.capture_pre_rope)
    hooks.collect_attn2d, hooks.capture_pre_rope = False, False
    hooks.total_len = total_len
    hooks.reset()
    hooks.v2v = acc
    hooks.mode = "prefill"
    hooks.begin_forward()
    t0 = time.time()
    try:
        with torch.inference_mode():
            from transformers import DynamicCache
            pkv, pos_full = ev._block_wise_prefill(
                inputs, input_ids, DynamicCache(), lay["system_size"], lay["inst_size"],
                T, input_ids.shape[1] - lay["system_size"] - lay["inst_size"], F,
            )
    finally:
        hooks.mode = None
        hooks.v2v = None
    prefill_s = time.time() - t0
    if pkv.get_seq_length() != q_start:
        raise RuntimeError(f"cache after prefill {pkv.get_seq_length()} != question_start {q_start}: not Full KV")

    # Question tokens: only to get their V norms (video queries cannot see them: causal)
    post = input_ids[:, lay["video_end"]:]
    pos = torch.arange(post.shape[1], device=post.device).expand(1, -1)
    pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
    t1 = time.time()
    with torch.inference_mode():
        _ = model(post, past_key_values=pkv, position_ids=pos)
    question_s = time.time() - t1
    if pkv.get_seq_length() != total_len:
        raise RuntimeError(f"cache_len {pkv.get_seq_length()} != {total_len}")

    t2 = time.time()
    res = acc.finalize()
    v_norm = torch.stack([pkv.layers[i].values[0].float().norm(dim=-1).cpu() for i in range(n_layers)])
    if tuple(v_norm.shape) != (n_layers, n_kv_heads, total_len):
        raise RuntimeError(f"v_norm shape {tuple(v_norm.shape)}")
    tokens = token_metadata(input_ids, model.config.video_token_id, lay["system_size"], lay["grid_rows"],
                            lay["grid_cols"], None, total_len)
    payload = {
        "frame_prob": res["p_frame"].half(), "frame_pv": res["pv_frame"].half(),
        "system_prob": res["p_system"].float(), "first_prob": res["p_first"].float(),
        "other_prob": res["p_other"].float(),
        "system_pv": res["pv_system"].float(), "first_pv": res["pv_first"].float(),
        "other_pv": res["pv_other"].float(),
        "key_mean_prob": res["key_mean_prob"].float(),
        "key_visible_queries": key_visible_queries(total_len, vs, ve),
        "v_norm": v_norm.half(),
        "token_type": tokens["type"], "token_frame": tokens["frame"],
        "layers": torch.tensor(layers),
    }
    summ = {}
    for kind, name in (("prob", "p_frame"), ("pv", "pv_frame")):
        for key, val in frame_summaries(res[name]).items():
            payload[f"summary_{key}_{kind}"] = val.float()
            summ[f"{key}_{kind}"] = val.mean(-1).tolist()  # per layer, mean over heads
    for kind in ("prob", "pv"):
        p = "p" if kind == "prob" else "pv"
        summ[f"system_{kind}"] = res[f"{p}_system"].mean(dim=(1, 2)).tolist()
        summ[f"first_{kind}"] = res[f"{p}_first"].mean(dim=(1, 2)).tolist()
    other_max = float(max(res["p_other"].abs().max(), res["pv_other"].abs().max()))
    finalize_s = time.time() - t2
    t3 = time.time()
    size = _save_npz_atomic(os.path.join(out_dir, npz_name), payload)
    save_s = time.time() - t3
    worst = {str(layer): max(e["rel_l2_err"] for e in acc.pv_check[layer]) for layer in layers}
    meta = {
        "kind": V2V_KIND,
        "slot": slot,
        "video": item.get("video"),
        "dataset": item.get("dataset"),
        "question_id": item.get("question_id"),
        "question": item.get("questions"),
        "formatted_question": formatted_question,
        "frames": F,
        "tokens_per_frame": T,
        "grid_rows": lay["grid_rows"],
        "grid_cols": lay["grid_cols"],
        "token_ranges": {
            "system": [0, lay["system_size"]],
            "first_system_token": 0,
            "video": [vs, ve],
            "frame_f": f"[{vs} + f*{T}, {vs} + (f+1)*{T})",
            "question_and_rest": [ve, total_len],
            "note": "half-open [start, end); system includes <|vision_start|>; question part starts with "
                    "<|vision_end|>",
        },
        "system_tokens": lay["system_size"],
        "vision_tokens": lay["vision_tokens"],
        "question_tokens": lay["post_tokens"],
        "cache_len": total_len,
        "segment_bounds": lay["bounds"],
        "video_query_rows": ve - vs,
        "layers": layers,
        "n_layers_model": n_layers,
        "query_heads": n_q_heads,
        "kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "gqa": f"query head h uses KV head h // {n_q_heads // n_kv_heads}",
        "definitions": {
            "P": "causal softmax(q k^T * scaling) of a video query row over keys 0..N-1, recomputed in fp32 "
                 "from the hooked post-RoPE Q/K of the Full-KV prefill (zeros after the query position)",
            "frame_prob[l,h,i,j]": "mean over the T query tokens of frame i of sum_{k in frame j} P (j > i: 0)",
            "frame_pv[l,h,i,j]": "same with P_k*||v_k|| / sum_k' P_k'*||v_k'|| per query row (v of KV head h//7)",
            "system/first/other": "per query frame mean mass on keys 0..system_end-1 / key 0 / any non-video "
                                  "non-system key; frame_* + system + other = 1 per row",
            "key_mean_prob[l,h,k]": "sum over all video query rows of P[k] / video_query_rows",
            "summary_*": "v2v_math.frame_summaries over query frames: diag = same frame, prev = frame i-1, "
                         "near2 = frames i-1 and i-2, video = all frames, *_frac = divided by the row's video mass",
        },
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
                   for k, v in payload.items()},
        "summary_per_layer_mean_over_heads": summ,
        "checks": {
            "prob_rowsum_minmax": {str(k): v for k, v in acc.rowsum.items()},
            "pv_check_rel_l2_worst": worst,
            "pv_check_rel_tol": rel_tol,
            "other_mass_max": other_max,
            "rows_per_frame": T,
        },
        "file": npz_name,
        "file_bytes": size,
        "timings_s": {"prefill_with_v2v": prefill_s, "question_forward": question_s, "finalize": finalize_s,
                      "save": save_s},
        "video_grid_thw": inputs["video_grid_thw"][0].tolist(),
        "repo": git_state(ROOT),
        "config": {"layers": layers, "row_chunk": row_chunk, "rel_tol": rel_tol},
    }
    tmp = meta_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    os.replace(tmp, meta_path)
    hooks.collect_attn2d, hooks.capture_pre_rope = restore
    del pkv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def main():
    from vkv.dataset_utils import format_question
    from vkv.qwen_inference_ovu import OfflineVideoEval

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", default="/data/dlehddnjs245/tmp/attn_kv_1118_v2v")
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--expect_video", default="", help="Basename the slot must resolve to (guard)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--layers", default="all", help="'all', '0-13', '14-27', '3,5'")
    ap.add_argument("--row_chunk", type=int, default=32, help="Video query rows per softmax chunk (x Hq x N fp32)")
    ap.add_argument("--rel_tol", type=float, default=0.05, help="Relative L2 tolerance for o == P·V")
    ap.add_argument("--max_frames", type=int, default=DEFAULT_MAX_FRAMES)
    ap.add_argument("--video_total_pixels", type=int, default=DEFAULT_TOTAL_PIXELS)
    ap.add_argument("--video_max_pixels", type=int, default=0)
    ap.add_argument("--fullkv_block_size", type=int, default=32, help="Prefill chunk (frames); no eviction")
    args = ap.parse_args()
    if not os.path.realpath(args.out).startswith("/data/dlehddnjs245/"):
        ap.error("--out must resolve to a path under /data/dlehddnjs245/")
    if args.row_chunk < 1 or not 0 < args.rel_tol < 1:
        ap.error("--row_chunk >= 1 and 0 < --rel_tol < 1")
    manifest = load_manifest(args.manifest)
    if not 0 <= args.slot < len(manifest):
        ap.error(f"--slot {args.slot} out of range 0..{len(manifest) - 1}")
    entry = manifest[args.slot]

    ev = OfflineVideoEval(
        args.model_path,
        max_frames_num=args.max_frames,
        block_size=args.fullkv_block_size,
        compress_frame_num=0,
        compression_method="none",
        load_dumped=True,
        video_max_pixels=args.video_max_pixels,
        video_total_pixels=args.video_total_pixels,
        low_mem_prefill="on",
        adaptive_pooling=False,
        kv_bits=16,
        tar_ratio=0.5,  # unused with compression none; same values as dump_attn_kv_maps.py defaults
        query_ratio=0.125,
    )
    parse_layers(args.layers, len(ev.model.model.language_model.layers))  # fail before loading the video
    item = resolve_item(ev, entry)
    item["dataset"] = entry["dataset"]
    if args.expect_video and os.path.basename(item["video"]) != args.expect_video:
        raise RuntimeError(f"slot {args.slot} resolved to {item['video']}, expected {args.expect_video}")
    formatted = format_question(item, entry["dataset"])
    inputs = ev.prepare_video_input(item["video"], formatted, is_first_sample=True)
    apply_mode_settings(ev, "fullkv", args.fullkv_block_size, 0, 0.5, 0.125)

    hooks = AttentionHooks(ev.model, collect_attn2d=False)
    hooks.install()
    try:
        slot_dir = os.path.join(args.out, f"slot{args.slot:02d}_{entry['dataset']}")
        mode_dir = os.path.join(slot_dir, "fullkv")
        os.makedirs(mode_dir, exist_ok=True)
        with open(os.path.join(args.out, f"run_slot{args.slot:02d}_{args.layers.replace(',', '_')}.json"), "w") as f:
            json.dump({"args": {k: (os.path.basename(v.rstrip("/")) if k == "model_path" else v)
                                for k, v in vars(args).items()},
                       "repo": git_state(ROOT), "manifest_entry": entry}, f, indent=2, ensure_ascii=False)
        print(f"slot {args.slot} starting v2v video={item.get('video')}", flush=True)
        meta = run_v2v(ev, hooks, inputs, item, mode_dir, layers_spec=args.layers, row_chunk=args.row_chunk,
                       rel_tol=args.rel_tol, formatted_question=formatted, slot=args.slot)
        print(f"slot {args.slot} v2v done file={meta['file']} bytes={meta['file_bytes']} "
              f"timings={meta['timings_s']} checks={json.dumps(meta['checks'])[:600]}", flush=True)
    finally:
        hooks.uninstall()


if __name__ == "__main__":
    main()
