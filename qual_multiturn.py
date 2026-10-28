"""Multi-turn qualitative eval (paper Figure A1 style): one video, one cache, three questions in one conversation.

Conditions reuse OfflineVideoEval (block prefill, InfiniPot-V compression, KIVI/OSCAR quant caches).
--snapkv_budget N (with --compression_method none): full prefill, then SnapKV-style compression guided by the
first question only (observation window = Q1 prompt tokens, avg-pool 7, per-KV-head top-N over video tokens),
then the multi-turn conversation on the compressed cache. --snapkv_budget_from <json> reads the cache length of
another run's result so the budget matches it.
"""
import argparse, json, sys, time
import torch
import torch.nn.functional as F
from qwen_inference_ovu import OfflineVideoEval, build_parser

def main():
    p = build_parser()
    p.add_argument("--video", required=True)
    p.add_argument("--questions", required=True, help="json list of question strings")
    p.add_argument("--out", required=True)
    p.add_argument("--cond", required=True)
    p.add_argument("--snapkv_budget", type=int, default=0)
    p.add_argument("--snapkv_budget_from", default=None)
    p.add_argument("--snapkv_pool", type=int, default=7)
    a = p.parse_args(["--dataset", "mlvu"] + sys.argv[1:])
    qs = json.load(open(a.questions))
    ev = OfflineVideoEval(model_path=a.model_path, max_frames_num=a.max_frames_num, block_size=a.block_size,
        compress_frame_num=a.compress_frame_num, compression_method=a.compression_method, tar_ratio=a.tar_ratio,
        query_ratio=a.query_ratio, adaptive_pooling=a.adaptive_pooling, load_dumped=False, verbose=True,
        kv_bits=a.kv_bits, low_mem_prefill=a.low_mem_prefill, video_max_pixels=a.video_max_pixels,
        video_total_pixels=a.video_total_pixels, kv_quantizer=a.kv_quantizer, oscar_rotation_dir=a.oscar_rotation_dir,
        kivi_residual=a.kivi_residual, kivi_group_size=a.kivi_group_size)
    model, tok = ev.model, ev.processor.tokenizer
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    budget = a.snapkv_budget
    if a.snapkv_budget_from:
        budget = json.load(open(a.snapkv_budget_from))["cache_len_after_prefill"]
    rec = {"cond": a.cond, "video": a.video, "args": vars(a), "turns": []}

    def greedy(cache, ids, pos):
        out = []
        for _ in range(ev.MAX_GEN_TOKENS):
            L = ids.shape[1]
            pid = (torch.arange(L, device=ids.device) + pos).view(1, 1, -1).expand(3, 1, -1)
            with torch.no_grad():
                o = model(ids, past_key_values=cache, position_ids=pid)
            cache = o[1]; pos += L
            nxt = o[0][:, -1, :].argmax(-1)
            if nxt.item() == eos: break
            out.append(nxt.item()); ids = nxt.view(1, 1)
        return cache, pos, tok.decode(out, skip_special_tokens=True)

    def snapkv(cache, obs_ids, pos, sys_size):
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb
        sec = model.config.rope_scaling["mrope_section"]
        layers = model.model.language_model.layers
        T = cache.get_seq_length(); keep = {}
        hooks = []
        def mk(i):
            def pre(mod, args, kw):
                h = kw.get("hidden_states", args[0] if args else None)
                cos, sin = kw["position_embeddings"]
                b, L, _ = h.shape; hd = mod.head_dim
                q = mod.q_proj(h).view(b, L, -1, hd).transpose(1, 2)
                q, _ = apply_multimodal_rotary_pos_emb(q, q, cos, sin, sec)
                k = cache.layers[i].keys[:, :, :T]
                g = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(g, 1)
                att = torch.softmax((q.float() @ k.float().transpose(-1, -2)) / hd ** 0.5, -1)  # b,H,L,T
                s = att.sum(2).view(b, -1, g, T).mean(2)  # b,kvH,T
                s = F.avg_pool1d(s, a.snapkv_pool, 1, a.snapkv_pool // 2)
                s[..., :sys_size] = float("inf")  # always keep system prompt
                s[..., T - 1] = float("inf")      # and the last prefill token
                n = min(budget, T)
                keep[i] = s.topk(n, -1).indices.sort(-1).values
            return pre
        for i, l in enumerate(layers):
            hooks.append(l.self_attn.register_forward_pre_hook(mk(i), with_kwargs=True))
        L = obs_ids.shape[1]
        pid = (torch.arange(L, device=obs_ids.device) + pos).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            model(obs_ids, past_key_values=cache, position_ids=pid)
        for h in hooks: h.remove()
        for i, lay in enumerate(cache.layers):
            idx = keep[i].unsqueeze(-1).expand(-1, -1, -1, lay.keys.shape[-1])
            lay.keys = lay.keys[:, :, :T].gather(2, idx).contiguous()
            lay.values = lay.values[:, :, :T].gather(2, idx).contiguous()
        torch.cuda.empty_cache()
        return cache, T

    def multiturn(inputs, cache, position_ids_full):
        input_ids = inputs["input_ids"]
        vid = (input_ids[0] == model.config.video_token_id).nonzero(as_tuple=True)[0]
        q1_ids = input_ids[:, vid[-1] + 1:]
        pos = int(position_ids_full[0, 0, -1]) + 1
        rec["cache_len_after_prefill"] = int(cache.get_seq_length())
        if budget:
            cache, T = snapkv(cache, q1_ids, pos, int(vid[0]))
            rec["snapkv"] = {"budget": budget, "cache_len_before": T, "cache_len_after": int(cache.get_seq_length())}
        ids = q1_ids
        for t, q in enumerate(qs):
            if t > 0:
                s = f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                ids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            t0 = time.time()
            cache, pos, ans = greedy(cache, ids, pos)
            rec["turns"].append({"q": q, "answer": ans, "sec": round(time.time() - t0, 2),
                                 "cache_len": int(cache.get_seq_length())})
            print(f"[{a.cond}] Q{t+1}: {q}\n  A: {ans}", flush=True)
        return rec["turns"][0]["answer"]

    ev._generation_stage = multiturn
    inputs = ev.prepare_video_input(a.video, qs[0])
    rec["video_grid_thw"] = inputs["video_grid_thw"].tolist()
    t0 = time.time()
    ev.block_process(inputs)
    rec["stats"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in ev.last_stats.items()}
    rec["total_sec"] = round(time.time() - t0, 1)
    rec["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    json.dump(rec, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("saved", a.out)

if __name__ == "__main__":
    main()
