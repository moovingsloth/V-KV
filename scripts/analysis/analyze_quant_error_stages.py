"""
Quantization error at every stage (OSCAR Figure 2 style) on real Qwen2-VL-7B Video-MME caches: FP16, INT4, INT2,
Hadamard-only INT2 and OSCAR INT2.

Same 9 videos and prefill as scripts/analysis/analyze_kv_quant.py (full KV, paper sampling). Only the vision tokens are
quantized; system and question tokens stay FP16. Per layer and mode:
  (a) relative MSE of the quantized vision keys and values,           ||x^ - x||^2 / ||x||^2
  (b) KL(p_FP16 || p_q) of the question tokens' attention over the whole cache (mean over query heads and tokens),
  (c) relative MSE of the attention-block output after o_proj (W_O) for the question tokens,
(a)-(c) on clean FP16 inputs of that layer; then
  (d) relative MSE of the question tokens' hidden states after each decoder layer, with the quantized cache used in
      every layer of one forward pass (errors propagate).
Modes: int4 / int2 = quant_kv min-max in groups of 64 with key channel normalization (the default INT path),
oscar2 = quant_kv.oscar_quantize with the calibrated per-layer rotations, 0.96 / 0.92 clipping and the per-channel key
mean subtracted first (the default of --kv_quantizer oscar), had2 = the same without the calibrated part: a plain
Hadamard rotation (OSCAR's data-free --method hadamard) and no clipping. FP16 is the reference (error 0).

    python scripts/analysis/analyze_quant_error_stages.py --model_path <Qwen2-VL-7B> --oscar_rotation_dir <rotations> \
        --out results/quant_error_stages
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
from transformers import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vkv.qwen_inference_ovu import OfflineVideoEval  # noqa: E402
from vkv.dataset_utils import format_question  # noqa: E402
from vkv.quant_kv import load_oscar_rotations, OSCAR_K_ROTATION, OSCAR_V_ROTATION, OSCAR_CLIP_K, OSCAR_CLIP_V  # noqa: E402
from analyze_kv_quant import qdq, qdq_key, qdq_oscar  # noqa: E402

MODES = ("int4", "int2", "had2", "oscar2")


def hadamard(n):
    """Orthonormal Sylvester Hadamard matrix [n, n] (OSCAR's build_hadamard)"""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n ** 0.5


def rel_mse(x, xhat):
    return float((xhat - x).pow(2).sum() / x.pow(2).sum().clamp_min(1e-20))


class Stages:
    def __init__(self, n_rep, rot_k, rot_v):
        self.n_rep, self.rot_k, self.rot_v = n_rep, rot_k, rot_v
        self.mode = None         # None: off; "fp16": reference pass with metrics (a)-(c); else: quantized pass
        self.vis = None          # (start, end) of the vision tokens in the cache
        self.rows = {}           # layer -> metrics of the current video

    def quantize(self, layer, k, v, mode):
        """k, v [Hk, N, D] float32 vision keys / values -> dequantized copies"""
        if mode == "int4":
            return qdq_key(k, 4), qdq(v, 4)
        if mode == "int2":
            return qdq_key(k, 2), qdq(v, 2)
        mean = k.mean(dim=1, keepdim=True)
        if mode == "had2":
            h = hadamard(k.shape[-1]).to(k.device)
            return qdq_oscar(k - mean, h, 0.0) + mean, qdq_oscar(v, h, 0.0)
        rk, rv = self.rot_k[layer].to(k.device), self.rot_v[layer].to(k.device)
        return qdq_oscar(k - mean, rk, OSCAR_CLIP_K) + mean, qdq_oscar(v, rv, OSCAR_CLIP_V)

    def replace(self, module, key, value):
        """Quantized pass: the cache the attention sees has its vision part quantized"""
        s0, s1 = self.vis
        kq, vq = self.quantize(module.layer_idx, key[0, :, s0:s1].float(), value[0, :, s0:s1].float(), self.mode)
        key, value = key.clone(), value.clone()
        key[0, :, s0:s1], value[0, :, s0:s1] = kq.to(key.dtype), vq.to(value.dtype)
        return key, value

    def measure(self, module, query, key, value, scaling):
        """Reference pass: metrics (a)-(c) for every mode on this layer's clean inputs"""
        layer = module.layer_idx
        q, k, v = query[0].float(), key[0].float(), value[0].float()
        s0, s1 = self.vis
        Hk, Q, L = k.shape[0], q.shape[1], k.shape[1]
        mask = torch.ones(Q, L, dtype=torch.bool, device=q.device).tril(L - Q)
        w_o = module.o_proj.weight.float()
        row = {"layer": layer, "n_vision": s1 - s0, "n_query": Q}

        def attend(kk, vv, ref_p=None):
            """-> post-W_O output [Q, hidden], per-head probabilities (reference) or mean KL against ref_p"""
            out, probs, kl = [], [], 0.0
            for h in range(Hk):  # one KV head at a time keeps [heads, Q, L] small on a 24 GB GPU
                qh = q[h * self.n_rep:(h + 1) * self.n_rep]
                p = (torch.einsum("hqd,kd->hqk", qh, kk[h]) * scaling).masked_fill_(~mask, float("-inf")).softmax(-1)
                out.append(torch.einsum("hqk,kd->hqd", p, vv[h]))
                if ref_p is None:
                    probs.append(p)
                else:
                    pr = ref_p[h]
                    kl += float((pr * (pr.clamp_min(1e-12).log() - p.clamp_min(1e-12).log())).sum(-1).mean()) / Hk
                del p
            o = torch.cat(out).transpose(0, 1).reshape(Q, -1)  # [Q, H * D], query heads in order
            return F.linear(o, w_o), (probs if ref_p is None else kl)

        ref_out, ref_p = attend(k, v)
        for mode in MODES:
            kq, vq = self.quantize(layer, k[:, s0:s1], v[:, s0:s1], mode)
            row[f"relmse_k_{mode}"] = rel_mse(k[:, s0:s1], kq)
            row[f"relmse_v_{mode}"] = rel_mse(v[:, s0:s1], vq)
            kk, vv = k.clone(), v.clone()
            kk[:, s0:s1], vv[:, s0:s1] = kq, vq
            out, row[f"kl_{mode}"] = attend(kk, vv, ref_p)
            row[f"relmse_attn_{mode}"] = rel_mse(ref_out, out)
            del kq, vq, kk, vv, out
        self.rows[layer] = row


def decoder_layers(model, n_layers):
    for name, mod in model.named_modules():
        if name.endswith("layers") and "visual" not in name and isinstance(mod, torch.nn.ModuleList) \
                and len(mod) == n_layers:
            return mod
    raise RuntimeError("decoder layers not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--oscar_rotation_dir", required=True, help="scripts/calibration/oscar_calibrate.py output")
    ap.add_argument("--out", default="results/quant_error_stages")
    ap.add_argument("--per_duration", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ev = OfflineVideoEval(args.model_path, max_frames_num=768, block_size=32, compress_frame_num=0,
                          compression_method="none", load_dumped=True, video_max_pixels=0,
                          video_total_pixels=24576 * 28 * 28)
    cfg = ev.model.config.text_config if hasattr(ev.model.config, "text_config") else ev.model.config
    n_layers, head_dim = cfg.num_hidden_layers, cfg.hidden_size // cfg.num_attention_heads
    rot_k, rot_v = (load_oscar_rotations(os.path.join(args.oscar_rotation_dir, name), n_layers, head_dim)
                    for name in (OSCAR_K_ROTATION, OSCAR_V_ROTATION))
    st = Stages(cfg.num_attention_heads // cfg.num_key_value_heads, rot_k, rot_v)
    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def wrapped(module, query, key, value, attention_mask, *a, **kw):
        if st.mode is not None and hasattr(module, "layer_idx"):
            with torch.no_grad():
                if st.mode == "fp16":
                    st.measure(module, query, key, value, kw.get("scaling") or module.scaling)
                else:
                    key, value = st.replace(module, key, value)
        return orig(module, query, key, value, attention_mask, *a, **kw)
    AttentionInterface.register("flash_attention_2", wrapped)

    hidden = {}  # layer -> output hidden states of the question tokens (current pass)

    def grab(idx):
        def hook(_mod, _inp, out):
            if st.mode is not None:
                hidden[idx] = (out[0] if isinstance(out, tuple) else out)[0].float()
        return hook
    for i, layer in enumerate(decoder_layers(ev.model, n_layers)):
        layer.register_forward_hook(grab(i))

    data = ev.load_dataset("videomme", None).data
    picked, seen = [], set()
    for dur in ("short", "medium", "long"):
        for x in data:
            if x["duration"] == dur and x["video"] not in seen and sum(p["duration"] == dur for p in picked) < args.per_duration:
                picked.append(x)
                seen.add(x["video"])

    rows = []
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
            past_len = pkv.get_seq_length()
            st.vis, st.rows = (system_size, system_size + frames * T), {}
            ref = None
            for mode in ("fp16",) + MODES:
                st.mode = mode
                ev.model(post, past_key_values=pkv, position_ids=pos)
                st.mode = None
                pkv.crop(past_len)  # drop the question tokens this pass appended
                if ref is None:
                    ref = dict(hidden)
                else:
                    for layer, h in hidden.items():
                        st.rows[layer][f"relmse_hidden_{mode}"] = rel_mse(ref[layer], h)
                hidden.clear()
        for layer in sorted(st.rows):
            rows.append({"video": os.path.basename(item["video"]), "duration": item["duration"],
                         "tokens_per_frame": T, **st.rows[layer]})
        print(f"[{i + 1}/{len(picked)}] {item['duration']} {os.path.basename(item['video'])}: "
              f"{frames} frames x {T} tokens, {post.shape[-1]} question tokens", flush=True)
        del pkv, ref
        torch.cuda.empty_cache()
        with open(os.path.join(args.out, "metrics.json"), "w") as f:  # after every video, so partial runs keep data
            json.dump(rows, f)
    print(f"wrote {len(rows)} layer rows to {args.out}/metrics.json")


if __name__ == "__main__":
    main()
