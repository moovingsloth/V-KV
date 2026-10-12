"""
Error -> accuracy hook: per Video-MME question, how far does INT4 / INT2 storage of the KV cache move the answer
query's attention away from FP16, and is the answer still correct?

Per video, InfiniPot-V FP16 eviction prefills the cache once at the 6K budget (default 46 / 34 frames = 6K at 130
tokens per frame, the reading of docs/int4_vs_fp16_eviction.md; --kv_budget 6000 for the token reading). The
compression is query-agnostic (the question comes after the video), so every question of the video starts from the
same cache. Then, per question and mode:
  - fp16: the FP16 cache as is (reference),
  - int4 / int2: the same cache with every vision token quantized -> dequantized once by quant_kv.KeptKVQuantizer
    (groups of 64, fp16 scale / zero point, per-channel key normalization; system and question tokens stay FP16),
    i.e. --kept_kv_bits applied to the final cache. Same tokens as FP16, only their precision differs, so the
    attention distributions are over the same keys and their KL is defined.
Each mode answers with the greedy decoding of qwen_inference_ovu.py (correct = extracted letter == ground truth).

KL definition (nats). At the first forward of the FP16 answer generation (all prompt tokens after the video:
vision end, question, assistant header), a hook on every decoder layer l takes the FP16 queries and, per query head
h and query token t, compares
    p_ref = softmax(q_t K_fp16^T * scale)    p_b = softmax(q_t K_b^T * scale)     (causal, all cache + prompt keys)
where K_b is the layer's key cache with the vision tokens replaced by their INT-b round trip (computed exactly as for
the cache the int-b mode decodes from). Logged per (question, mode):
  kl          mean over layers and query heads of KL(p_ref || p_b) at the last prompt token, the query whose output
              produces the first answer token (the option letter)            <- primary
  kl_prompt   the same, also averaged over all prompt tokens after the video
  kl_layers   per-layer values of kl
  attn_out_err  mean relative L2 error ||o_b - o_ref|| / ||o_ref|| of the attention output at the last prompt token
              (o = p V; captures the value error, which the KL does not see)
Queries are FP16 in both terms (teacher forcing per layer), so a layer's KL does not include error propagated from
earlier layers. fp16 rows carry 0 for the error fields.

Output: <out>/<shard tag>.jsonl, one line per (question, mode); a question's lines are written together, so an
interrupted run resumes after its last finished question. Correlations: scripts/analyze_kl_accuracy.py.

    python scripts/kl_accuracy_corr.py --model_path <Qwen2-VL-7B> --data_path <videomme> --out results/kl_accuracy
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

MODES = {"int4": 4, "int2": 2}
PAPER_TOTAL_PIXELS = 24576 * 28 * 28


def attention_divergence(q, k_ref, v_ref, k_quant, v_quant, scaling):
    """
    q [Hq, Q, D]: the last Q tokens of the sequence; k_*, v_* [Hk, L, D], L >= Q (GQA: query head i uses KV head
    i // (Hq / Hk)); causal with the queries at the last Q key positions.
    Returns (kl, out_err), both [Hq, Q] float32: KL(p_ref || p_quant) in nats over each query's attention
    distribution, and ||o_quant - o_ref|| / ||o_ref|| of the attention outputs.
    """
    Hq, Q, _ = q.shape
    Hk, L, _ = k_ref.shape
    n_rep = Hq // Hk
    allowed = torch.ones(Q, L, dtype=torch.bool, device=q.device).tril(L - Q)
    kl = torch.empty(Hq, Q, dtype=torch.float32, device=q.device)
    out_err = torch.empty_like(kl)
    for h in range(Hq):  # one query head at a time keeps the [Q, L] scores small (L reaches 46K tokens)
        g = h // n_rep
        qh = q[h].float()
        logp = []
        outs = []
        for k, v in ((k_ref[g], v_ref[g]), (k_quant[g], v_quant[g])):
            scores = (qh @ k.float().T * scaling).masked_fill(~allowed, float("-inf"))
            lp = torch.log_softmax(scores, dim=-1)
            logp.append(lp)
            outs.append(lp.exp() @ v.float())
        p_ref = logp[0].exp()
        # Masked keys have p_ref = 0 and log p = -inf on both sides: their term is 0, not nan
        terms = torch.where(allowed, p_ref * (logp[0] - logp[1]), torch.zeros((), device=q.device))
        kl[h] = terms.sum(dim=-1)
        out_err[h] = (outs[1] - outs[0]).norm(dim=-1) / outs[0].norm(dim=-1).clamp_min(1e-9)
    return kl, out_err


class KLProbe:
    """Attention hook: at the first forward after start(), every layer compares FP16 and INT-b vision keys"""

    def __init__(self, num_layers, modes, key_channel_norm=True):
        self.num_layers = num_layers
        self.modes = modes  # name -> bits
        self.key_channel_norm = key_channel_norm
        self.active = False

    def start(self, cache, sys_len):
        """cache: the FP16 cache after prefill (system + vision tokens), left untouched by the generation"""
        from quant_kv import KeptKVQuantizer
        self.cache = cache
        self.vis = (sys_len, cache.get_seq_length())
        # Fresh quantizers like the ones whose finalize() builds the decoding caches (key stats from all vision tokens)
        self.quant = {m: KeptKVQuantizer(self.num_layers, b, key_channel_norm=self.key_channel_norm)
                      for m, b in self.modes.items()}
        self.pending = set(range(self.num_layers))
        self.layers = {m: [None] * self.num_layers for m in self.modes}
        self.active = True

    def hook(self, module, query, key, value, scaling):
        layer = module.layer_idx
        if layer not in self.pending:
            return
        self.pending.discard(layer)
        s0, s1 = self.vis
        # Quantize the cache's own tensors (same values, shape and strides as KeptKVQuantizer.finalize sees on the
        # copy the int-b mode decodes from), so the KL is measured on exactly the keys that mode attends to
        cached = self.cache.layers[layer]
        k, v = cached.keys[:, :, s0:], cached.values[:, :, s0:]
        for mode, quant in self.quant.items():
            quant._new_tokens(layer, k)
            k_hat, v_hat = quant._roundtrip(layer, k, v)
            k_q = torch.cat([key[:, :, :s0], k_hat, key[:, :, s1:]], dim=2)
            v_q = torch.cat([value[:, :, :s0], v_hat, value[:, :, s1:]], dim=2)
            kl, out_err = attention_divergence(query[0], key[0], value[0], k_q[0], v_q[0], scaling)
            self.layers[mode][layer] = {"kl": kl[:, -1].mean().item(), "kl_prompt": kl.mean().item(),
                                        "attn_out_err": out_err[:, -1].mean().item()}
            del k_hat, v_hat, k_q, v_q
        if not self.pending:
            self.active = False

    def result(self, mode):
        rows = self.layers[mode]
        if any(r is None for r in rows):
            raise RuntimeError(f"KL hook saw only {sum(r is not None for r in rows)} of {self.num_layers} layers")
        out = {key: sum(r[key] for r in rows) / len(rows) for key in ("kl", "kl_prompt", "attn_out_err")}
        out["kl_layers"] = [r["kl"] for r in rows]
        return out


def install_probe(probe):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    orig = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]

    def wrapped(module, query, key, value, attention_mask, *a, **kw):
        if probe.active and hasattr(module, "layer_idx"):
            probe.hook(module, query, key, value, kw.get("scaling") or module.scaling)
        return orig(module, query, key, value, attention_mask, *a, **kw)
    AttentionInterface.register("flash_attention_2", wrapped)


def clone_cache(cache):
    """A DynamicCache holding copies of every layer's keys and values (the generation appends to it)"""
    from transformers import DynamicCache
    out = DynamicCache()
    for i, layer in enumerate(cache.layers):
        out.update(layer.keys.clone(), layer.values.clone(), i)
    return out


def question_ids(data):
    """<video_name>-<k>: k-th question (1-based) of the video in dataset order"""
    seen = {}
    ids = []
    for item in data:
        seen[item["video_name"]] = seen.get(item["video_name"], 0) + 1
        ids.append(f"{item['video_name']}-{seen[item['video_name']]}")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--out", default="results/kl_accuracy")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--block_size", type=int, default=46)
    ap.add_argument("--compress_frame_num", type=int, default=34)
    ap.add_argument("--kv_budget", type=int, default=0,
                    help="Token reading of the budget (e.g. 6000): per video block_size = M // tokens per frame, "
                         "compress_frame_num = compress_ratio * block_size (overrides both)")
    ap.add_argument("--compress_ratio", type=float, default=0.75)
    ap.add_argument("--max_frames_num", type=int, default=768)
    ap.add_argument("--tar_ratio", type=float, default=0.5)
    ap.add_argument("--query_ratio", type=float, default=0.125)
    ap.add_argument("--adaptive_pooling", action="store_true")
    ap.add_argument("--video_max_pixels", type=int, default=0)
    ap.add_argument("--video_total_pixels", type=int, default=PAPER_TOTAL_PIXELS)
    ap.add_argument("--limit", type=int, default=0, help="Only the first N questions of the shard (smoke test)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    args = ap.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        ap.error(f"--shard_index must be in [0, {args.num_shards})")

    from transformers import DynamicCache
    from qwen_inference_ovu import OfflineVideoEval, shard_by_video
    from dataset_utils import format_question, extract_answer
    from quant_kv import KeptKVQuantizer

    ev = OfflineVideoEval(args.model_path, max_frames_num=args.max_frames_num, block_size=args.block_size,
                          compress_frame_num=args.compress_frame_num, compression_method="infinipot-v",
                          tar_ratio=args.tar_ratio, query_ratio=args.query_ratio,
                          adaptive_pooling=args.adaptive_pooling, load_dumped=True,
                          video_max_pixels=args.video_max_pixels, video_total_pixels=args.video_total_pixels)
    num_layers = len(ev.model.model.language_model.layers)
    modes = {m: MODES[m] for m in args.modes}
    probe = KLProbe(num_layers, modes, ev.key_channel_norm)
    install_probe(probe)

    data = ev.load_dataset("videomme", args.data_path).data
    for item, qid in zip(data, question_ids(data)):
        item["question_id"] = qid
    data = shard_by_video(data, args.num_shards, args.shard_index)
    if args.limit:
        data = data[:args.limit]

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {json.loads(line)["question_id"] for line in f if line.strip()}
        print(f"Resuming: {len(done)} questions already done in {out_path}", flush=True)
    config = {"block_size": args.block_size, "compress_frame_num": args.compress_frame_num,
              "kv_budget": args.kv_budget, "max_frames": args.max_frames_num, "query_ratio": args.query_ratio,
              "tar_ratio": args.tar_ratio, "adaptive_pooling": args.adaptive_pooling,
              "model": os.path.basename(args.model_path.rstrip("/"))}
    print(f"{len(data)} questions ({len(done)} done), modes {list(modes)}, config {config} -> {out_path}", flush=True)

    vid_token = ev.model.config.video_token_id
    cur_video, cache = None, None
    for i, item in enumerate(data):
        if item["question_id"] in done:
            continue
        t0 = time.time()
        with torch.inference_mode():
            inputs = ev.prepare_video_input(item["video"], format_question(item, "videomme"))
            input_ids = inputs["input_ids"]
            frames = inputs["video_grid_thw"][0, 0].item()
            mask_idx = (input_ids[0] == vid_token).nonzero(as_tuple=True)[0]
            system_size = input_ids[0, :mask_idx[0] - 1].shape[-1] + 1  # as OfflineVideoEval.block_process
            inst_size = input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1
            T = int((input_ids == vid_token).sum() // frames)
            if item["video"] != cur_video:
                if args.kv_budget > 0:  # as OfflineVideoEval.evaluate_dataset
                    ev.block_size = max(2, args.kv_budget // T)
                    ev.compress_frame_num = max(1, round(ev.block_size * args.compress_ratio))
                cache = None
                torch.cuda.empty_cache()
                cache, _ = ev._block_wise_prefill(inputs, input_ids, DynamicCache(), system_size, inst_size, T,
                                                  input_ids.shape[1] - system_size - inst_size, frames)
                cur_video = item["video"]
            # Generation positions follow this question's length (see OfflineVideoEval._generation_stage)
            pos_full, _ = ev.model.model.get_rope_index(input_ids, video_grid_thw=inputs["video_grid_thw"])
            n_vis = cache.get_seq_length() - system_size

            answers = {}
            # One copy at a time: the FP16 cache plus one working copy is the peak (2x the KV)
            for mode, bits in modes.items():
                qcache = clone_cache(cache)
                KeptKVQuantizer(num_layers, bits, key_channel_norm=ev.key_channel_norm).finalize(qcache, system_size)
                answers[mode] = ev._generation_stage(inputs, qcache, pos_full)
                del qcache
            probe.start(cache, system_size)
            fcache = clone_cache(cache)
            answers["fp16"] = ev._generation_stage(inputs, fcache, pos_full)
            del fcache
            if probe.active:
                raise RuntimeError("KL hook did not run on every layer during the answer generation")

        base = {"question_id": item["question_id"], "video_name": item["video_name"], "duration": item["duration"],
                "task_type": item["task_type"], "question": item["questions"], "ground_truth": item["answer"],
                "frames": frames, "token_per_frame": T, "n_vision_tokens": n_vis,
                "n_prompt_tokens": input_ids.shape[1] - int(mask_idx[-1]) - 1, "config": config}
        preds = {m: extract_answer(r, "videomme") for m, r in answers.items()}
        fp16_correct = int(preds["fp16"] == item["answer"])
        rows = [{**base, "mode": "fp16", "kv_bits": 16, "kl": 0.0, "kl_prompt": 0.0, "attn_out_err": 0.0,
                 "kl_layers": [0.0] * num_layers, "correct": fp16_correct, "fp16_correct": fp16_correct,
                 "predicted_answer": preds["fp16"], "model_response": answers["fp16"]}]
        for mode, bits in modes.items():
            rows.append({**base, "mode": mode, "kv_bits": bits, **probe.result(mode),
                         "correct": int(preds[mode] == item["answer"]), "fp16_correct": fp16_correct,
                         "predicted_answer": preds[mode], "model_response": answers[mode]})
        with open(out_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        summary = " ".join(f"{r['mode']}:{r['correct']}/kl={r['kl']:.4f}" for r in rows)
        print(f"[{i + 1}/{len(data)}] {item['question_id']} {time.time() - t0:.1f}s {summary}", flush=True)
        del inputs

    print(f"done: {out_path}", flush=True)


if __name__ == "__main__":
    main()
