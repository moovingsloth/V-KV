"""
Why INT4 KV storage helps and INT2 hurts: measure quantization error on real Qwen2-VL-7B Video-MME caches.

For each video the full KV cache is prefilled block by block (no compression, paper sampling), then the question
tokens run once with an attention hook that, per layer, compares the attention of the question queries over
  - the full FP16 cache (reference),
  - K and/or V quantized to INT4 / INT2 with the exact quant_kv routines (groups of 64, key channel normalization),
  - equal-byte caches: FP16 top-N vision tokens vs INT4 top-3.46N vs INT2 top-6.10N (ranked by value norm, the
    VaN half of InfiniPot-V), at the paper's 6K / 3K budgets (34 / 17 frames after compression).
System and question tokens always stay FP16. Writes per-layer metrics (JSON) and value samples (NPZ).

    python scripts/analyze_kv_quant.py --model_path <Qwen2-VL-7B> --out results/kv_quant_analysis
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
from transformers import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qwen_inference_ovu import OfflineVideoEval  # noqa: E402
from dataset_utils import format_question  # noqa: E402
from quant_kv import quantize_groups, dequantize_groups, quant_token_bytes  # noqa: E402

GROUP = 64
BITS = (4, 2)
BUDGET_FRAMES = {"6K": 34, "3K": 17}
SAMPLE_LAYERS = (1, 14, 27)


def qdq(x, bits):
    """Quantize-dequantize along the last dim, groups of 64 (float32 in/out)"""
    packed, scale, zero = quantize_groups(x, bits, GROUP)
    return dequantize_groups(packed, scale, zero, bits, torch.float32, GROUP)


def channel_stats(k):
    """quant_kv key normalization: per-channel mean/std over tokens, std floored at 0.1 * median std"""
    mean = k.mean(dim=1, keepdim=True)
    std = k.std(dim=1, keepdim=True)
    std = torch.maximum(std, 0.1 * std.median(dim=-1, keepdim=True).values).clamp_min(1e-4)
    return mean, std


def qdq_key(k, bits):
    mean, std = channel_stats(k)
    return qdq((k - mean) / std, bits) * std + mean


def sqnr_db(x, xhat):
    return float(10 * torch.log10(x.pow(2).sum() / (x - xhat).pow(2).sum().clamp_min(1e-20)))


class Analyzer:
    def __init__(self, n_rep):
        self.active = False
        self.n_rep = n_rep
        self.vis = None          # (start, end) of vision tokens in the cache
        self.T = None
        self.rows = []
        self.samples = {}
        self.meta = {}

    def attend_head(self, qh, kh, vh, scaling, keeph=None):
        """qh [n_rep, Q, D] queries sharing one KV head, kh/vh [L, D]; keeph bool [L]. Causal over the last Q keys."""
        Q, L = qh.shape[1], kh.shape[0]
        logits = torch.einsum("hqd,kd->hqk", qh, kh) * scaling
        mask = torch.ones(Q, L, dtype=torch.bool, device=qh.device).tril(L - Q)
        if keeph is not None:
            mask = mask & keeph.unsqueeze(0)
        p = logits.masked_fill_(~mask.unsqueeze(0), float("-inf")).softmax(-1)
        return torch.einsum("hqk,kd->hqd", p, vh), p

    def hook(self, module, query, key, value, scaling):
        # One KV head (n_rep query heads) at a time keeps the [heads, Q, L] attention small on a 24 GB GPU
        layer = module.layer_idx
        q, k, v = query[0].float(), key[0].float(), value[0].float()
        s0, s1 = self.vis
        T, nv, Hk = self.T, s1 - s0, k.shape[0]
        kv_, vv_ = k[:, s0:s1], v[:, s0:s1]
        row = {"video": self.meta["video"], "duration": self.meta["duration"], "layer": layer, "n_vision": nv,
               "tokens_per_frame": T}

        quant, kfull, vfull = {}, {}, {}
        for b in BITS:
            kq_raw, kq, vq = qdq(kv_, b), qdq_key(kv_, b), qdq(vv_, b)
            quant[b] = (kq, vq)
            row[f"sqnr_k_raw_int{b}"] = sqnr_db(kv_, kq_raw)
            row[f"sqnr_k_int{b}"] = sqnr_db(kv_, kq)
            row[f"sqnr_v_int{b}"] = sqnr_db(vv_, vq)
            kfull[b], vfull[b] = k.clone(), v.clone()
            kfull[b][:, s0:s1], vfull[b][:, s0:s1] = kq, vq
            del kq_raw

        # Equal bytes: FP16 N tokens vs INT4 / INT2 with as many tokens as the same bytes buy (VaN ranking)
        order = vv_.norm(dim=-1).argsort(dim=-1, descending=True)
        fp16_b = 2 * k.shape[-1] * 2
        ratio = {16: 1.0, 4: fp16_b / quant_token_bytes(k.shape[-1], 4, GROUP),
                 2: fp16_b / quant_token_bytes(k.shape[-1], 2, GROUP)}
        keeps = {}
        for bname, C in BUDGET_FRAMES.items():
            n16 = min(nv, C * T)
            for b in (16, 4, 2):
                n = min(nv, int(n16 * ratio[b]))
                keep = torch.ones_like(k[..., 0], dtype=torch.bool)
                keep[:, s0:s1] = False
                keep.scatter_(1, s0 + order[:, :n], True)
                keeps[(bname, b)] = keep
                row[f"eq_{bname}_int{b}_tokens"] = n

        # name -> (keys, values, keep mask)
        variants = {}
        for b in BITS:
            variants[f"err_k_int{b}"] = (kfull[b], v, None)
            variants[f"err_v_int{b}"] = (k, vfull[b], None)
            variants[f"err_kv_int{b}"] = (kfull[b], vfull[b], None)
        for (bname, b), keep in keeps.items():
            kk, vv = (k, v) if b == 16 else (kfull[b], vfull[b])
            variants[f"eq_{bname}_int{b}_err"] = (kk, vv, keep)
            if b < 16:  # same tokens in FP16: separates eviction from quantization noise
                variants[f"eq_{bname}_int{b}_fp16tok_err"] = (k, v, keep)

        acc = {name: 0.0 for name in variants}
        for b in BITS:
            acc[f"kl_kv_int{b}"] = acc[f"top64_overlap_int{b}"] = 0.0
        for key_ in keeps:
            acc[f"eq_{key_[0]}_int{key_[1]}_mass"] = 0.0
        topn = min(64, nv)
        for h in range(Hk):
            qh = q[h * self.n_rep:(h + 1) * self.n_rep]
            ref, p_ref = self.attend_head(qh, k[h], v[h], scaling)
            ref_norm = ref.norm(dim=-1).clamp_min(1e-9)
            p_vis = p_ref[..., s0:s1]
            vis_mass = p_vis.sum(-1).clamp_min(1e-12)
            top_ref = p_vis.topk(topn, -1).indices
            for name, (kk, vv, keep) in variants.items():
                o, p = self.attend_head(qh, kk[h], vv[h], scaling, None if keep is None else keep[h])
                acc[name] += float(((o - ref).norm(dim=-1) / ref_norm).mean()) / Hk
                if name.startswith("err_kv_int"):
                    b = name[-1]
                    acc[f"kl_kv_int{b}"] += float((p_ref * (p_ref.clamp_min(1e-12).log()
                                                            - p.clamp_min(1e-12).log())).sum(-1).mean()) / Hk
                    top_q = p[..., s0:s1].topk(topn, -1).indices
                    acc[f"top64_overlap_int{b}"] += float(
                        (top_ref.unsqueeze(-1) == top_q.unsqueeze(-2)).any(-1).float().mean()) / Hk
                del o, p
            for (bname, b), keep in keeps.items():
                # Attention mass the kept vision tokens carry in the full-cache attention
                acc[f"eq_{bname}_int{b}_mass"] += float(
                    ((p_vis * keep[h, s0:s1]).sum(-1) / vis_mass).mean()) / Hk
            del ref, p_ref, p_vis
        row.update(acc)
        self.rows.append(row)
        if self.meta.get("sample") and layer in SAMPLE_LAYERS:
            g = torch.Generator(device="cpu").manual_seed(layer)
            idx = torch.randint(0, nv, (4000,), generator=g)
            mean, std = channel_stats(kv_)
            self.samples[f"L{layer}_k"] = kv_[:, idx].cpu().numpy().astype(np.float16)
            self.samples[f"L{layer}_knorm"] = ((kv_ - mean) / std)[:, idx].cpu().numpy().astype(np.float16)
            self.samples[f"L{layer}_v"] = vv_[:, idx].cpu().numpy().astype(np.float16)
            self.samples[f"L{layer}_k_absmax_ch"] = kv_.abs().amax(1).cpu().numpy()
            self.samples[f"L{layer}_v_absmax_ch"] = vv_.abs().amax(1).cpu().numpy()
            for b in BITS:
                kq, vq = quant[b]
                self.samples[f"L{layer}_kerr_int{b}"] = (kq - kv_)[:, idx].cpu().numpy().astype(np.float16)
                self.samples[f"L{layer}_verr_int{b}"] = (vq - vv_)[:, idx].cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", default="results/kv_quant_analysis")
    ap.add_argument("--per_duration", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ev = OfflineVideoEval(args.model_path, max_frames_num=768, block_size=32, compress_frame_num=0,
                          compression_method="none", load_dumped=True, video_max_pixels=0,
                          video_total_pixels=24576 * 28 * 28)
    cfg = ev.model.config.text_config if hasattr(ev.model.config, "text_config") else ev.model.config
    an = Analyzer(cfg.num_attention_heads // cfg.num_key_value_heads)
    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def wrapped(module, query, key, value, attention_mask, *a, **kw):
        if an.active and hasattr(module, "layer_idx"):
            with torch.no_grad():
                an.hook(module, query, key, value, kw.get("scaling") or module.scaling)
        return orig(module, query, key, value, attention_mask, *a, **kw)
    AttentionInterface.register("flash_attention_2", wrapped)

    data = ev.load_dataset("videomme", None).data
    picked, seen = [], set()
    for dur in ("short", "medium", "long"):
        for x in data:
            if x["duration"] == dur and x["video"] not in seen and sum(p["duration"] == dur for p in picked) < args.per_duration:
                picked.append(x)
                seen.add(x["video"])

    sampled = set()
    for i, item in enumerate(picked):
        inputs = ev.prepare_video_input(item["video"], format_question(item, "videomme"))
        input_ids = inputs["input_ids"]
        vid = ev.model.config.video_token_id
        frames = inputs["video_grid_thw"][0, 0].item()
        mask_idx = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
        system_size = input_ids[0, :mask_idx[0] - 1].shape[-1] + 1
        inst_size = input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1
        T = int((input_ids == vid).sum() // frames)
        with torch.inference_mode():
            pkv, pos_full = ev._block_wise_prefill(inputs, input_ids, DynamicCache(), system_size, inst_size,
                                                    T, input_ids.shape[1] - system_size - inst_size, frames)
            post = input_ids[:, mask_idx[-1] + 1:]
            pos = torch.arange(post.shape[-1], device=post.device).expand(1, -1)
            pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
            an.vis, an.T = (system_size, system_size + frames * T), T
            # Value samples from the first video of each duration
            an.meta = {"video": os.path.basename(item["video"]), "duration": item["duration"],
                       "sample": item["duration"] not in sampled}
            sampled.add(item["duration"])
            an.active = True
            ev.model(post, past_key_values=pkv, position_ids=pos)
            an.active = False
        if an.samples:
            np.savez_compressed(os.path.join(args.out, f"samples_{i:02d}_{item['duration']}.npz"), **an.samples)
            an.samples = {}
        print(f"[{i + 1}/{len(picked)}] {item['duration']} {an.meta['video']}: {frames} frames x {T} tokens", flush=True)
        del pkv
        torch.cuda.empty_cache()
        with open(os.path.join(args.out, "metrics.json"), "w") as f:  # after every video, so partial runs keep data
            json.dump(an.rows, f)

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(an.rows, f)
    print(f"wrote {len(an.rows)} layer rows to {args.out}/metrics.json")


if __name__ == "__main__":
    main()
