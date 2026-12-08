"""
Error -> accuracy hook: per Video-MME question, how far does INT4 / INT2 storage of the KV cache move the answer
query's attention away from FP16, and is the answer still correct?

Per video, InfiniPot-V FP16 eviction prefills the cache once at the 6K budget (default 46 / 34 frames = 6K at 130
tokens per frame, the reading of docs/int4_vs_fp16_eviction.md; --kv_budget 6000 for the token reading). The
compression is query-agnostic (the question comes after the video), so every question of the video starts from the
same cache. Then, per question and mode:
  - fp16: the FP16 cache as is (reference),
  - int4: the same cache with every vision token quantized -> dequantized once by quant_kv.KeptKVQuantizer
    (groups of 64, fp16 scale / zero point, per-channel key normalization), i.e. --kept_kv_bits 4 applied to the
    final cache,
  - int2_oscar: the same vision tokens through OSCAR INT2 instead (docs/oscar_int2.md): QuantKVLayer.roundtrip of
    the cache qwen_inference_ovu.py builds for --kv_bits 2 --kv_quantizer oscar, i.e. per-channel key mean
    subtracted, per-layer rotation from --oscar_rotation_dir, per-row clip (--oscar_clip_k / --oscar_clip_v, in
    (0, 1)), one min-max group per row with fp32 scale / zero point. int2_oscar is always centered and clipped
    (--no_oscar_center_keys, clip ratios outside (0, 1) and ratios that clip at the row max at head_dim 128, i.e.
    >= 127/128, are rejected). INT2 is only run with OSCAR: plain
    min-max INT2 is not a mode.
System and question tokens stay FP16. Same tokens as FP16, only their precision differs, so the attention
distributions are over the same keys and their KL is defined. Key statistics come from all vision tokens of the
cache (a fresh quantizer per question, as KeptKVQuantizer.finalize).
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
  topk_retention  mean over layers and query heads of |top-k(p_ref) & top-k(p_b)| / k at the last prompt token (the
              query of kl): the share of the k keys FP16 attends to most that the INT-b attention also ranks in its
              top k (--topk, default 32; k = min(--topk, number of keys), logged as topk_k)
  topk_retention_layers  per-layer values of topk_retention
Queries are FP16 in both terms (teacher forcing per layer), so a layer's KL does not include error propagated from
earlier layers. fp16 rows carry 0 for the error fields and 1 for the retention.

Output: <out>/<shard tag>.jsonl, one line per (question, mode), and <out>/<shard tag>.config.json, the settings the
records were made with. Rerunning into the same --out resumes: a config that differs from the saved one is refused
(start a new --out), and a question is skipped only if its fp16 row and a row of every requested mode are on disk.
A truncated final line (interrupted write) is cut off and its question recomputed; analyze_kl_accuracy.py keeps the
last record of a (question, mode). Correlations: scripts/analysis/analyze_kl_accuracy.py.

    python scripts/analysis/kl_accuracy_corr.py --model_path <Qwen2-VL-7B> --data_path <videomme> --out results/kl_accuracy \
        --oscar_rotation_dir <dir with k_rotation_qqt_r_h_pbr.pt, v_rotation_sst_r_h_pbr.pt>
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from vkv.quant_kv import (KeptKVQuantizer, OSCAR_CLIP_K, OSCAR_CLIP_V, OSCAR_K_ROTATION,  # noqa: E402
                      OSCAR_V_ROTATION, oscar_clip_index)

HEAD_DIM = 128  # Qwen2-VL-7B; the OSCAR clip ratios are checked against it before the model loads

MODES = {"int4": (4, "minmax"), "int2_oscar": (2, "oscar")}  # name -> (bits, quantizer)
PAPER_TOTAL_PIXELS = 24576 * 28 * 28


def topk_retention(attn_ref, attn_quant, k):
    """
    attn_* [..., n]: attention over the same n keys (probabilities, log probabilities or scores: only the ranking
    counts). Returns [...] float32, |top-k(attn_ref) & top-k(attn_quant)| / k with k = min(k, n).
    """
    k = min(k, attn_ref.shape[-1])
    top_ref = attn_ref.topk(k, dim=-1).indices
    top_quant = attn_quant.topk(k, dim=-1).indices
    return (top_ref.unsqueeze(-1) == top_quant.unsqueeze(-2)).any(-1).float().sum(-1) / k


def attention_divergence(q, k_ref, v_ref, k_quant, v_quant, scaling, topk=0):
    """
    q [Hq, Q, D]: the last Q tokens of the sequence; k_*, v_* [Hk, L, D], L >= Q (GQA: query head i uses KV head
    i // (Hq / Hk)); causal with the queries at the last Q key positions.
    Returns (kl, out_err), both [Hq, Q] float32: KL(p_ref || p_quant) in nats over each query's attention
    distribution, and ||o_quant - o_ref|| / ||o_ref|| of the attention outputs. With topk > 0 also a third [Hq]
    float32: topk_retention of the last query (which sees all L keys) with k = min(topk, L).
    """
    Hq, Q, _ = q.shape
    Hk, L, _ = k_ref.shape
    n_rep = Hq // Hk
    allowed = torch.ones(Q, L, dtype=torch.bool, device=q.device).tril(L - Q)
    kl = torch.empty(Hq, Q, dtype=torch.float32, device=q.device)
    out_err = torch.empty_like(kl)
    retention = torch.empty(Hq, dtype=torch.float32, device=q.device)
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
        if topk > 0:
            retention[h] = topk_retention(logp[0][-1], logp[1][-1], topk)
    return (kl, out_err, retention) if topk > 0 else (kl, out_err)


class KeptRoundTrip:
    """
    INT round trip of the vision tokens of a finished FP16 cache, fresh per question (key statistics from all its
    vision tokens):
      minmax: quant_kv.KeptKVQuantizer
      oscar: QuantKVLayer.roundtrip of `codec`, a QuantizedKVCache with quantizer "oscar" (rotation, key centering,
             per-row clip of --kv_quantizer oscar); OfflineVideoEval._new_quant_cache builds it
    """

    def __init__(self, num_layers, bits, quantizer="minmax", key_channel_norm=True, codec=None):
        self.quantizer = quantizer
        if quantizer == "minmax":
            self.kept = KeptKVQuantizer(num_layers, bits, key_channel_norm=key_channel_norm)
        elif quantizer == "oscar":
            if codec is None or codec.quantizer != "oscar" or codec.bits != bits or len(codec.layers) != num_layers:
                raise ValueError(f"quantizer oscar needs an INT{bits} QuantizedKVCache codec with quantizer oscar "
                                 f"and {num_layers} layers")
            self.codec = codec  # QuantKVLayer only holds a weak reference to it
        else:
            raise ValueError(f"Unknown quantizer: {quantizer}")

    def roundtrip(self, layer, k, v):
        """k, v [1, H, n, D]: all vision tokens of the layer, once per question -> same shape and dtype"""
        if self.quantizer == "minmax":
            self.kept._new_tokens(layer, k)
            return self.kept._roundtrip(layer, k, v)
        return self.codec.layers[layer].roundtrip(k, v)

    def finalize(self, cache, sys_len):
        """Replace the vision tokens of every layer of cache by their round trip, in place"""
        if self.quantizer == "minmax":
            self.kept.finalize(cache, sys_len)
            return
        for i, layer in enumerate(cache.layers):
            k, v = layer.keys[:, :, sys_len:], layer.values[:, :, sys_len:]
            if k.shape[2] == 0:
                continue
            k_hat, v_hat = self.roundtrip(i, k, v)
            layer.keys = torch.cat([layer.keys[:, :, :sys_len], k_hat], dim=2)
            layer.values = torch.cat([layer.values[:, :, :sys_len], v_hat], dim=2)


class KLProbe:
    """Attention hook: at the first forward after start(), every layer compares FP16 and INT-b vision keys"""

    def __init__(self, num_layers, modes, key_channel_norm=True, new_codec=None, topk=32):
        """
        modes: name -> (bits, quantizer) as MODES; new_codec(sys_len, bits) -> a fresh OSCAR QuantizedKVCache
        (needed by "oscar" modes, e.g. OfflineVideoEval._new_quant_cache); topk: k of topk_retention
        """
        self.num_layers = num_layers
        self.topk = topk
        self.modes = modes
        self.key_channel_norm = key_channel_norm
        self.new_codec = new_codec
        self.active = False

    def new_roundtrip(self, mode, sys_len):
        """The quantizer of `mode` for one question; main() builds the decoding caches with it too"""
        bits, quantizer = self.modes[mode]
        codec = self.new_codec(sys_len, bits) if quantizer == "oscar" else None
        return KeptRoundTrip(self.num_layers, bits, quantizer, self.key_channel_norm, codec)

    def start(self, cache, sys_len):
        """cache: the FP16 cache after prefill (system + vision tokens), left untouched by the generation"""
        self.cache = cache
        self.vis = (sys_len, cache.get_seq_length())
        # Fresh quantizers like the ones whose finalize() builds the decoding caches (key stats from all vision tokens)
        self.quant = {m: self.new_roundtrip(m, sys_len) for m in self.modes}
        self.pending = set(range(self.num_layers))
        self.layers = {m: [None] * self.num_layers for m in self.modes}
        self.topk_k = None  # k used by topk_retention: min(topk, keys the last prompt token sees)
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
        self.topk_k = min(self.topk, key.shape[2])
        for mode, quant in self.quant.items():
            k_hat, v_hat = quant.roundtrip(layer, k, v)
            k_q = torch.cat([key[:, :, :s0], k_hat, key[:, :, s1:]], dim=2)
            v_q = torch.cat([value[:, :, :s0], v_hat, value[:, :, s1:]], dim=2)
            kl, out_err, retention = attention_divergence(query[0], key[0], value[0], k_q[0], v_q[0], scaling,
                                                          topk=self.topk)
            self.layers[mode][layer] = {"kl": kl[:, -1].mean().item(), "kl_prompt": kl.mean().item(),
                                        "attn_out_err": out_err[:, -1].mean().item(),
                                        "topk_retention": retention.mean().item()}
            del k_hat, v_hat, k_q, v_q
        if not self.pending:
            self.active = False

    def result(self, mode):
        rows = self.layers[mode]
        if any(r is None for r in rows):
            raise RuntimeError(f"KL hook saw only {sum(r is not None for r in rows)} of {self.num_layers} layers")
        out = {key: sum(r[key] for r in rows) / len(rows)
               for key in ("kl", "kl_prompt", "attn_out_err", "topk_retention")}
        out["kl_layers"] = [r["kl"] for r in rows]
        out["topk_retention_layers"] = [r["topk_retention"] for r in rows]
        out["topk_k"] = self.topk_k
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


def run_config(args):
    """Every setting that changes the records (not --limit or the paths): a resumed file must have been made with it"""
    config = {"model": os.path.basename(args.model_path.rstrip("/")), "dataset": "videomme",
              "modes": sorted(set(args.modes)), "block_size": args.block_size,
              "compress_frame_num": args.compress_frame_num, "kv_budget": args.kv_budget,
              "compress_ratio": args.compress_ratio, "max_frames": args.max_frames_num, "tar_ratio": args.tar_ratio,
              "query_ratio": args.query_ratio, "adaptive_pooling": args.adaptive_pooling,
              "video_max_pixels": args.video_max_pixels, "video_total_pixels": args.video_total_pixels,
              "num_shards": args.num_shards, "shard_index": args.shard_index, "topk": args.topk,
              "kv_quantizers": {m: MODES[m][1] for m in sorted(set(args.modes))}, "oscar": None}
    if uses_oscar(args.modes):
        rot_dir = args.oscar_rotation_dir
        config["oscar"] = {"rotation_dir": os.path.abspath(rot_dir) if rot_dir else None,
                           "k_rotation": OSCAR_K_ROTATION, "v_rotation": OSCAR_V_ROTATION,
                           "clip_k": args.oscar_clip_k, "clip_v": args.oscar_clip_v,
                           "center_keys": not args.no_oscar_center_keys}
    return json.loads(json.dumps(config))  # as read back from disk


def uses_oscar(modes):
    return any(MODES[m][1] == "oscar" for m in modes)


def check_oscar_args(ap, args):
    """
    An OSCAR mode is centered + clipped OSCAR (docs/oscar_int2.md) and needs both rotation files; checked before the
    model loads
    """
    if not uses_oscar(args.modes):
        return
    if args.no_oscar_center_keys:
        ap.error("int2_oscar always centers the keys; drop --no_oscar_center_keys")
    for flag, ratio in (("--oscar_clip_k", args.oscar_clip_k), ("--oscar_clip_v", args.oscar_clip_v)):
        if not 0.0 < ratio < 1.0:  # <= 0 turns clipping off, >= 1 clips at the row max (no-op); NaN fails too
            ap.error(f"int2_oscar always clips; {flag} must be in (0, 1), got {ratio}")
        if oscar_clip_index(ratio, HEAD_DIM) >= HEAD_DIM - 1:  # e.g. 0.999: the threshold is the row max (no-op)
            ap.error(f"int2_oscar always clips; {flag} {ratio} clips at the row max for head_dim {HEAD_DIM}, "
                     f"use a ratio < {(HEAD_DIM - 1) / HEAD_DIM}")
    if not args.oscar_rotation_dir:
        ap.error("int2_oscar needs --oscar_rotation_dir")
    missing = [name for name in (OSCAR_K_ROTATION, OSCAR_V_ROTATION)
               if not os.path.isfile(os.path.join(args.oscar_rotation_dir, name))]
    if missing:
        ap.error(f"--oscar_rotation_dir {args.oscar_rotation_dir} has no {' / '.join(missing)}")


def check_config(config_path, jsonl_path, config):
    """Save config next to the JSONL, or exit if the saved one differs (resuming would mix two experiments)"""
    if os.path.exists(config_path):
        with open(config_path) as f:
            saved = json.load(f)
        if saved != config:
            diff = {k: {"saved": saved.get(k), "requested": config.get(k)}
                    for k in sorted(set(saved) | set(config)) if saved.get(k) != config.get(k)}
            sys.exit(f"{config_path} was written with other settings: {json.dumps(diff)}\n"
                     "Refusing to resume into it; use another --out (or RUN_DIR).")
        return
    if os.path.exists(jsonl_path) and os.path.getsize(jsonl_path) > 0:
        sys.exit(f"{jsonl_path} has no {os.path.basename(config_path)}, so its settings cannot be checked; "
                 "refusing to resume into it, use another --out (or RUN_DIR).")
    tmp = config_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(config, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, config_path)


def load_finished(path, config, modes):
    """
    Returns (done, partial) question ids of the JSONL at path: done has the fp16 row and a row of every mode in modes,
    partial has some rows but not all (to recompute). A final line without its newline is the rest of an interrupted
    write: it is cut off the file, so the next append starts on a new line. Exits on a row made with another config.
    """
    if not os.path.exists(path):
        return set(), set()
    with open(path, "rb") as f:
        data = f.read()
    end = data.rfind(b"\n") + 1
    if end < len(data):
        print(f"Cutting a truncated final line ({len(data) - end} bytes) off {path}", flush=True)
        with open(path, "r+b") as f:
            f.truncate(end)
    have = {}
    for n, line in enumerate(data[:end].decode().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{path}:{n} is not valid JSON ({e}); only the final line may be truncated") from None
        if row.get("config") != config:
            sys.exit(f"{path}:{n} ({row.get('question_id')}) was written with config {row.get('config')}, "
                     f"not {config}; refusing to resume into it, use another --out (or RUN_DIR).")
        have.setdefault(row["question_id"], set()).add(row["mode"])
    need = {"fp16", *modes}
    done = {q for q, m in have.items() if need <= m}
    return done, set(have) - done


def build_parser():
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
    ap.add_argument("--oscar_rotation_dir", default=None,
                    help=f"Directory with {OSCAR_K_ROTATION} / {OSCAR_V_ROTATION} (scripts/calibration/oscar_calibrate.py); "
                         "required by int2_oscar")
    ap.add_argument("--oscar_clip_k", type=float, default=OSCAR_CLIP_K,
                    help="OSCAR key clip ratio, in (0, 1) with int2_oscar")
    ap.add_argument("--oscar_clip_v", type=float, default=OSCAR_CLIP_V,
                    help="OSCAR value clip ratio, in (0, 1) with int2_oscar")
    ap.add_argument("--no_oscar_center_keys", action="store_true",
                    help="OSCAR as published: do not subtract the per-channel key mean (rejected with int2_oscar)")
    ap.add_argument("--topk", type=int, default=32,
                    help="k of topk_retention (the top-k FP16 keys of the last prompt token kept by INT-b attention)")
    ap.add_argument("--limit", type=int, default=0, help="Only the first N questions of the shard (smoke test)")
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        ap.error(f"--shard_index must be in [0, {args.num_shards})")
    if args.topk < 1:
        ap.error(f"--topk must be >= 1, got {args.topk}")
    check_oscar_args(ap, args)

    # Resume check before the model loads, so a mismatched rerun fails fast
    os.makedirs(args.out, exist_ok=True)
    tag = f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
    out_path = os.path.join(args.out, f"{tag}.jsonl")
    config = run_config(args)
    check_config(os.path.join(args.out, f"{tag}.config.json"), out_path, config)
    done, partial = load_finished(out_path, config, args.modes)
    if done or partial:
        print(f"Resuming {out_path}: {len(done)} questions done, {len(partial)} incomplete (recomputed)", flush=True)

    from transformers import DynamicCache
    from vkv.qwen_inference_ovu import OfflineVideoEval, shard_by_video
    from vkv.dataset_utils import format_question, extract_answer

    # kv_quantizer only shapes ev._new_quant_cache (the int2_oscar codec, with the rotations loaded and checked
    # here); the FP16 prefill does not use it
    ev = OfflineVideoEval(args.model_path, max_frames_num=args.max_frames_num, block_size=args.block_size,
                          compress_frame_num=args.compress_frame_num, compression_method="infinipot-v",
                          tar_ratio=args.tar_ratio, query_ratio=args.query_ratio,
                          adaptive_pooling=args.adaptive_pooling, load_dumped=True,
                          video_max_pixels=args.video_max_pixels, video_total_pixels=args.video_total_pixels,
                          kv_quantizer="oscar" if uses_oscar(args.modes) else "minmax",
                          oscar_rotation_dir=args.oscar_rotation_dir, oscar_clip_k=args.oscar_clip_k,
                          oscar_clip_v=args.oscar_clip_v, oscar_center_keys=not args.no_oscar_center_keys)
    num_layers = len(ev.model.model.language_model.layers)
    modes = {m: MODES[m] for m in args.modes}
    probe = KLProbe(num_layers, modes, ev.key_channel_norm, new_codec=ev._new_quant_cache, topk=args.topk)
    install_probe(probe)

    data = ev.load_dataset("videomme", args.data_path).data
    for item, qid in zip(data, question_ids(data)):
        item["question_id"] = qid
    data = shard_by_video(data, args.num_shards, args.shard_index)
    if args.limit:
        data = data[:args.limit]

    print(f"{len(data)} questions ({sum(item['question_id'] in done for item in data)} done), modes {list(modes)}, "
          f"config {config} -> {out_path}", flush=True)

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
            for mode in modes:
                qcache = clone_cache(cache)
                probe.new_roundtrip(mode, system_size).finalize(qcache, system_size)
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
        rows = [{**base, "mode": "fp16", "kv_bits": 16, "kv_quantizer": None, "kl": 0.0, "kl_prompt": 0.0,
                 "attn_out_err": 0.0, "kl_layers": [0.0] * num_layers, "topk_retention": 1.0,
                 "topk_retention_layers": [1.0] * num_layers, "topk_k": probe.topk_k, "correct": fp16_correct,
                 "fp16_correct": fp16_correct, "predicted_answer": preds["fp16"], "model_response": answers["fp16"]}]
        for mode, (bits, quantizer) in modes.items():
            rows.append({**base, "mode": mode, "kv_bits": bits, "kv_quantizer": quantizer, **probe.result(mode),
                         "correct": int(preds[mode] == item["answer"]), "fp16_correct": fp16_correct,
                         "predicted_answer": preds[mode], "model_response": answers[mode]})
        # A crash mid-write leaves a prefix of these rows: load_finished recomputes the question on the next run
        with open(out_path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
            f.flush()
            os.fsync(f.fileno())
        summary = " ".join(f"{r['mode']}:{r['correct']}/kl={r['kl']:.4f}/top{r['topk_k']}={r['topk_retention']:.3f}"
                           for r in rows)
        print(f"[{i + 1}/{len(data)}] {item['question_id']} {time.time() - t0:.1f}s {summary}", flush=True)
        del inputs

    print(f"done: {out_path}", flush=True)


if __name__ == "__main__":
    main()
