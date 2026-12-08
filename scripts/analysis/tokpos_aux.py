"""
Per video of a question list: original frames, patch grid, and full-KV (no eviction) key / value statistics for
figures of FP16 vs INT4 (KIVI) coverage. Separate from the eval: nothing here changes qwen_inference_ovu results.

For each video, <out>/<question_id>.npz with
  frames            [n_raw, H, W, 3] uint8   frames after Qwen2-VL resizing (token frame i = raw frames 2i, 2i+1)
  grid_t/grid_h/grid_w                       token frames and merged patch grid (tokens per frame = grid_h * grid_w)
  cos_k_{fp16,int4} [L, F-1, gh, gw] f16     cosine (head mean) of each patch's cached key / value with the same
  cos_v_{fp16,int4}                          patch of the previous token frame (keys post-RoPE, as TaR uses them)
  static_{fp16,int4} [F, gh, gw] bool        TaR-style judgment: layer- and head-mean key cosine to the previous
                                             frame >= that frame's median (tar_ratio 0.5 share); frame 0 False
  static_cos_{k,v}_{fp16,int4} [L] f32       mean of cos over static patches per layer; dynamic_* the same for the rest
INT4 = KIVI-style fake quant then dequant: keys per channel over groups of G consecutive vision tokens, values per
token over groups of G channels (G = --group_size, 64).
The actual in-run kept / evicted positions are in the eval's retained_tokens/<question_id>.npz.
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qwen_vl_utils import process_vision_info  # noqa: E402
import vkv.qwen_inference_ovu as Q  # noqa: E402


def fq_keys(k, bits, g):
    """k [H, n, D] -> per-channel min-max over groups of g tokens (last partial group on its own)"""
    if bits not in (2, 4, 8) or g <= 0:
        raise ValueError("bits must be 2, 4 or 8 and group_size must be positive")
    H, n, D = k.shape
    out = torch.empty_like(k)
    qmax = (1 << bits) - 1
    for s in range(0, n, g):
        x = k[:, s:s + g].float()
        lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
        sc = ((hi - lo) / qmax).clamp_min(1e-12)
        out[:, s:s + g] = (((x - lo) / sc).round().clamp(0, qmax) * sc + lo).to(k.dtype)
    return out


def fq_values(v, bits, g):
    if bits not in (2, 4, 8) or g <= 0 or v.shape[-1] % g:
        raise ValueError("bits must be 2, 4 or 8 and group_size must divide head_dim")
    H, n, D = v.shape
    qmax = (1 << bits) - 1
    x = v.float().reshape(H, n, D // g, g)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    sc = ((hi - lo) / qmax).clamp_min(1e-12)
    return (((x - lo) / sc).round().clamp(0, qmax) * sc + lo).reshape(H, n, D).to(v.dtype)


def adj_cos(x, F, T):
    """x [H, F*T, D] -> [F-1, T] head-mean cosine with the previous frame"""
    x = x.float().reshape(x.shape[0], F, T, -1)
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-9)
    return (x[:, 1:] * x[:, :-1]).sum(-1).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--question_list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block_size", type=int, default=23)
    ap.add_argument("--video_total_pixels", type=int, default=19267584)
    ap.add_argument("--max_frames_num", type=int, default=768)
    ap.add_argument("--bits", type=int, default=4, choices=(2, 4, 8))
    ap.add_argument("--group_size", type=int, default=64)
    a = ap.parse_args()
    if a.block_size <= 0 or a.group_size <= 0:
        ap.error("block_size and group_size must be positive")
    os.makedirs(a.out, exist_ok=True)
    ev = Q.OfflineVideoEval(a.model_path, max_frames_num=a.max_frames_num, load_dumped=True,
                            video_max_pixels=0, video_total_pixels=a.video_total_pixels, kv_bits=16)
    ds = ev.load_dataset("videomme", None)
    qids = Q.read_video_list(a.question_list)
    items, missing = Q.filter_by_question_list(ds.data, qids)
    if missing:
        raise ValueError(f"question IDs missing from the dataset: {missing}")
    print(f"{len(items)} questions", flush=True)
    for item in items:
        qid = item["question_id"]
        path = os.path.join(a.out, f"{qid}.npz")
        if os.path.exists(path):
            print(f"{qid} done, skip", flush=True)
            continue
        vpath = item["video"]
        inputs = ev.prepare_video_input(vpath, item["questions"], is_first_sample=True)
        thw = inputs["video_grid_thw"][0].tolist()
        F, gh, gw = thw[0], thw[1] // 2, thw[2] // 2
        if F < 2:
            raise ValueError("adjacent-frame analysis requires at least two token frames")
        T = gh * gw
        ids = inputs["input_ids"]
        vid = (ids[0] == ev.model.config.video_token_id).nonzero(as_tuple=True)[0]
        sys_size = int(vid[0])
        if len(vid) != F * T:
            raise ValueError(f"video token count {len(vid)} does not match {F} frames x {T} tokens")
        pos_full, _ = ev.model.model.get_rope_index(ids, video_grid_thw=inputs["video_grid_thw"])
        cache = None
        with torch.inference_mode():
            emb_all = ev.model.model.get_input_embeddings()(ids)
            sys_emb = emb_all[:, :sys_size]
            for f0 in range(0, F, a.block_size):
                f1 = min(F, f0 + a.block_size)
                ve = ev._visual_encoding_block(inputs["pixel_values_videos"], inputs["video_grid_thw"], f0, f1, F)
                ve = ve.to(sys_emb.device, sys_emb.dtype).unsqueeze(0)
                if f0 == 0:
                    e, s0 = torch.cat([sys_emb, ve], 1), 0
                else:
                    e, s0 = ve, sys_size + f0 * T
                out = ev.model.model(position_ids=pos_full[:, :, s0:sys_size + f1 * T], past_key_values=cache,
                                     inputs_embeds=e, use_cache=True)
                cache = out.past_key_values
            L = len(cache.layers)
            res = {k: np.zeros((L, F - 1, gh, gw), np.float16) for k in
                   ("cos_k_fp16", "cos_v_fp16", "cos_k_int4", "cos_v_int4")}
            for layer_idx in range(L):
                k = cache.layers[layer_idx].keys[0, :, sys_size:sys_size + F * T]
                v = cache.layers[layer_idx].values[0, :, sys_size:sys_size + F * T]
                kq, vq = fq_keys(k, a.bits, a.group_size), fq_values(v, a.bits, a.group_size)
                for name, x in (("cos_k_fp16", k), ("cos_v_fp16", v), ("cos_k_int4", kq), ("cos_v_int4", vq)):
                    res[name][layer_idx] = adj_cos(x, F, T).reshape(F - 1, gh, gw).cpu().numpy().astype(np.float16)
        del cache
        torch.cuda.empty_cache()
        for p in ("fp16", "int4"):
            km = res[f"cos_k_{p}"].astype(np.float32).mean(0)  # [F-1, gh, gw]
            med = np.median(km.reshape(F - 1, -1), axis=1)[:, None, None]
            st = np.zeros((F, gh, gw), bool)
            st[1:] = km >= med
            res[f"static_{p}"] = st
            for kv in ("k", "v"):
                c = res[f"cos_{kv}_{p}"].astype(np.float32)
                m = st[1:][None]
                res[f"static_cos_{kv}_{p}"] = (c * m).sum((1, 2, 3)) / max(m.sum(), 1)
                res[f"dynamic_cos_{kv}_{p}"] = (c * ~m).sum((1, 2, 3)) / max((~m).sum(), 1)
        # Frames exactly as the processor saw them (resized), from qwen_vl_utils
        ele = {"type": "video", "video": vpath, "max_frames": a.max_frames_num, "total_pixels": a.video_total_pixels}
        _, video = process_vision_info([{"role": "user", "content": [ele]}])
        fr = video[0].clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        meta = dict(question_id=qid, video_name=str(item["video_name"]), video_path=vpath, grid_t=F, grid_h=gh,
                    grid_w=gw, token_per_frame=T, system_size=sys_size, temporal_patch_size=2,
                    n_raw_frames=fr.shape[0], bits=a.bits, group_size=a.group_size,
                    git_commit=Q.git_repo_state()["commit"], model_path=a.model_path)
        tmp = path + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, frames=fr, **meta, **res)
        os.replace(tmp, path)
        layers = sorted({0, L // 2, L - 1})
        print(f"{qid}: F={F} grid={gh}x{gw} raw={fr.shape} saved {path} "
              f"static_cos_k layers={layers} fp16={res['static_cos_k_fp16'][layers]} "
              f"int4={res['static_cos_k_int4'][layers]}", flush=True)


if __name__ == "__main__":
    main()
