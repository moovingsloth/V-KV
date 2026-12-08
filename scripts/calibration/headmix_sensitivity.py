"""
Stage 1 of head-wise mixed precision (docs/headmix.md): how much each KV head suffers from INT2

    python scripts/calibration/headmix_sensitivity.py --model_path <Qwen2-VL-7B-Instruct> --data_path <MLVU> \
        --oscar_rotation_dir <.../mlvu_v8_t4096> --shard_index 0 --num_shards 16 [--dump_evict_scores]

Settings are the 6K pooling-on InfiniPot-V baselines (block 46, compress 34, 768 frames, video_total_pixels 19267584,
video_max_pixels 0, query_ratio 0.125, tar_ratio 0.5, adaptive pooling) through the real INT path
(--kv_bits mixed): the baseline has all KV heads 4-bit KIVI (group 64); variant h has KV head h (flat index
layer * num_kv_heads + kv_head) 2-bit OSCAR and every other head 4-bit.

Videos: the 8 MLVU videos of the OSCAR calibration (calibration.json of --oscar_rotation_dir, else
oscar_calibrate.pick_videos with --num_videos 8; --video_list overrides), one question each: the first question of
the video in dataset order (what pick_videos takes). For each video: one streaming prefill per configuration, then a
single forward over the tokens after the video (<|vision_end|>, the question, the assistant prefix) against the
compressed cache; no generation. Per (video, head):
  attn_out_mse      mean squared difference of the attention module output (after o_proj, the term added to the
                    residual stream) of the head's layer, baseline vs variant, over those tokens and hidden units
  attn_out_rel      the same squared difference / the baseline's squared norm
  attn_head_mse     the same before o_proj, over the query heads of the KV head (GQA group)
  last_hidden_mse   the same for the last layer's hidden state (after the final norm)
  kl_full           KL(p_base || p_var) over the full vocabulary at the first answer position
  kl_options        the same over the option letters only (softmax of their logits)
  argmax_changed / answer_changed: the full-vocabulary argmax / the best option letter changed
  kept_tokens_head, kv_bytes ...: the variant cache after the prefill (cache.stats() before the answer-prefix forward)
Measured cost, in the baseline row and every variant row (measurements, not part of the fingerprint): prefill_s
(streaming prefill), total_s (prefill + answer-prefix forward; the baseline's includes the video attention pass),
peak_mem_alloc_bytes / peak_mem_reserved_bytes (torch.cuda.max_memory_allocated / _reserved, peak stats reset at the
start of each run; None without CUDA). Wall times are read after torch.cuda.synchronize().
The layers before the head's layer see identical caches in both runs, so attn_out_mse isolates the head's cache.

Baseline pass only, per video (row "video_attention"): the video attention share and normalized temporal entropy of
every query head and KV head on the compressed all-4-bit cache, with the definitions of the 11/16 full-KV dump
(scripts/analysis/dump_attn_kv_maps.py at attn-kv-maps b9040df, query_mean of attn.npz; .headmix_ctx notes 11/17):
  question tokens   every token after the last video token (<|vision_end|>, the question, the assistant prefix),
                    i.e. the tokens of the answer-prefix forward
  weights           softmax(q k^T * scaling) of each question token over the whole cache after that forward
                    (system, kept video tokens dequantized, question tokens), without a causal mask, as the dump;
                    averaged over the question tokens and rounded to float16 per key, as query_mean is stored
  video share       sum of those weights over the video tokens (query head); KV head = mean of its 7 query heads
  entropy           entropy (bits) of the per-frame video weight renormalised by the video share, / log2(frames of
                    the video); undefined (None) for a query head with video share 0, and then for its KV head
Computed in the attention call of each layer from the question queries (two passes over key tiles: log-sum-exp,
then weights binned per frame); no attention matrix is stored.

Outputs (resume-safe: finished (video, head) pairs are skipped; the baseline is recomputed per task, it is
deterministic): <out_dir>/shards/<tag>.jsonl (one row per baseline and variant) and <tag>.json (meta).
Provenance: the meta is written before the first row with the experiment fingerprint (experiment_fingerprint:
settings incl. git commit, OSCAR rotation file hashes, model, video and question identities; plus the head range)
and every row carries its sha256. A resume with another fingerprint is refused (exit 1, the differing fields
listed); the stored meta is never replaced, only finished_pairs and runs (one entry per run) are updated. A record
cut off by a killed task (incomplete last line) is dropped before appending again.
--dump_evict_scores (baseline pass only, once per video): <out_dir>/evict_dump/<video>.npz (EvictionRecorder).
Merge with scripts/calibration/headmix_aggregate.py.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Callable, Optional

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.dataset_utils import format_question  # noqa: E402
from headmix_aggregate import canonical_sha256, read_jsonl  # noqa: E402
from vkv.qwen_inference_ovu import OfflineVideoEval, git_repo_state, read_video_list  # noqa: E402
from vkv.quant_kv import MixedKVLayer, QuantKVLayer  # noqa: E402

DEFAULT_OUT_DIR = "/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity"
BASELINE_TOPK = 10  # full-vocabulary top-k of the baseline answer distribution, recorded for the cross-shard check
METRICS = ("attn_out_mse", "attn_out_rel", "attn_head_mse", "last_hidden_mse", "kl_full", "kl_options",
           "argmax_changed", "answer_changed")


# ---------------------------------------------------------------------------
# Heads and videos
# ---------------------------------------------------------------------------

def head_range(num_heads: int, head_start: Optional[int] = None, head_end: Optional[int] = None,
               shard_index: Optional[int] = None, num_shards: Optional[int] = None) -> list:
    """Flat KV head indices of this task: [head_start, head_end), or contiguous shard_index of num_shards"""
    if num_shards is not None:
        if not 0 <= (shard_index or 0) < num_shards:
            raise ValueError(f"shard_index must be in [0, {num_shards})")
        per = math.ceil(num_heads / num_shards)
        return list(range(min(num_heads, shard_index * per), min(num_heads, (shard_index + 1) * per)))
    start = 0 if head_start is None else head_start
    end = num_heads if head_end is None else head_end
    if not 0 <= start < end <= num_heads:
        raise ValueError(f"head range [{start}, {end}) is not within [0, {num_heads})")
    return list(range(start, end))


def variant_bits(num_layers: int, num_kv_heads: int, flat: Optional[int]) -> torch.Tensor:
    """All heads 4-bit; KV head `flat` (layer * num_kv_heads + kv_head) 2-bit; None = the all-4 baseline"""
    bits = torch.full((num_layers, num_kv_heads), 4, dtype=torch.int64)
    if flat is not None:
        bits[flat // num_kv_heads, flat % num_kv_heads] = 2
    return bits


def first_question(dataset, video_name: str, task_type: Optional[str] = None):
    for item in dataset.data:
        if str(item["video_name"]) == video_name and (task_type is None or item["task_type"] == task_type):
            return item
    return None


def select_videos(dataset, rotation_dir: Optional[str], video_list: Optional[str], num_videos: int):
    """(items: the first question of each video, source label). --video_list > calibration.json > pick_videos"""
    if video_list:
        names = read_video_list(video_list)
        items = [first_question(dataset, name) for name in names]
        missing = [n for n, it in zip(names, items) if it is None]
        if missing:
            raise SystemExit(f"--video_list {video_list}: not in the dataset: {', '.join(missing)}")
        return items, f"video_list:{os.path.abspath(video_list)}"
    calib = os.path.join(rotation_dir, "calibration.json") if rotation_dir else None
    if calib and os.path.exists(calib):
        with open(calib) as f:
            listed = json.load(f).get("videos", [])
        if listed:
            items = [first_question(dataset, os.path.basename(v["video"]), v.get("task_type")) for v in listed]
            missing = [v["video"] for v, it in zip(listed, items) if it is None]
            if missing:
                raise SystemExit(f"{calib}: videos not in the dataset: {', '.join(missing)}")
            return items[:num_videos], f"calibration.json:{os.path.abspath(calib)}"
    from oscar_calibrate import pick_videos
    return pick_videos(dataset, num_videos), f"oscar_calibrate.pick_videos({num_videos})"


def option_letter_ids(tokenizer, n_options: int) -> list:
    """Token id of each option letter A, B, ... (single tokens in the Qwen2 tokenizer)"""
    ids = []
    for i in range(n_options):
        tok = tokenizer.encode(chr(ord("A") + i), add_special_tokens=False)
        if len(tok) != 1:
            raise ValueError(f"option letter {chr(ord('A') + i)} is not a single token: {tok}")
        ids.append(tok[0])
    return ids


# ---------------------------------------------------------------------------
# Answer-prefix forward with captures
# ---------------------------------------------------------------------------

class Capture:
    """Forward hooks: attention output (after o_proj) and o_proj input of some layers, last hidden state (after
    the final norm), during the answer-prefix forward only"""

    def __init__(self, model, layers):
        lm = model.model.language_model
        self.handles = []
        self.attn_out, self.pre_o = {}, {}
        self.last_hidden = None
        for l in sorted(set(layers)):
            attn = lm.layers[l].self_attn
            self.handles.append(attn.register_forward_hook(self._out_hook(l)))
            self.handles.append(attn.o_proj.register_forward_pre_hook(self._pre_hook(l)))
        self.handles.append(lm.norm.register_forward_hook(self._norm_hook))

    def _out_hook(self, l):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            self.attn_out[l] = out[0].float().cpu()
        return hook

    def _pre_hook(self, l):
        def hook(module, args):
            self.pre_o[l] = args[0][0].float().cpu()
        return hook

    def _norm_hook(self, module, args, output):
        self.last_hidden = output[0].float().cpu()

    def remove(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------------------
# Video attention share and temporal entropy (baseline pass)
# ---------------------------------------------------------------------------

def _frame_bins(pos: torch.Tensor, sys_len: int, token_per_frame: int, frames: int) -> torch.Tensor:
    """Frame index of each global position; `frames` for non-video tokens (system, question)"""
    rel = pos.long() - sys_len
    video = (rel >= 0) & (rel < frames * token_per_frame)
    return torch.where(video, rel.clamp(min=0) // token_per_frame, torch.full_like(rel, frames))


def _key_tiles(layer: QuantKVLayer, dtype, k_tile: int):
    """(keys [H, n, D], global positions [H, n]) of every stored token: FP16 part, then dequantized tiles"""
    H = layer.fp_k.shape[1]
    yield layer.fp_k[0], layer.fp_positions().view(1, -1).expand(H, -1)
    for t0 in range(0, layer.num_quant(), k_tile):
        t1 = min(layer.num_quant(), t0 + k_tile)
        k, _ = layer.dequant_range(t0, t1, dtype)
        yield k[0], layer.pos[0, :, t0:t1]


def frame_attention_mass(layer, query: torch.Tensor, scaling: float, sys_len: int, token_per_frame: int,
                         frames: int, k_tile: int = 4096) -> torch.Tensor:
    """
    Mean attention weight of the query tokens per frame: query [1, Hq, Sq, D] (the tokens just appended to `layer`,
    a QuantKVLayer or MixedKVLayer) -> [Hq, frames + 1] float64 on the CPU, column `frames` = non-video keys.
    Weights: non-causal softmax over every stored key (the 11/16 dump's definition), mean over the Sq query tokens,
    rounded to float16 per key (like query_mean in attn.npz), summed per frame.
    """
    if isinstance(layer, MixedKVLayer):
        n_rep = query.shape[1] // layer.num_kv_heads
        out = torch.zeros(query.shape[1], frames + 1, dtype=torch.float64)
        for (_, heads, group), (_, q_idx) in zip(layer.groups, layer._indices(query.device, n_rep)):
            out[q_idx.cpu()] = frame_attention_mass(group, query.index_select(1, q_idx), scaling, sys_len,
                                                    token_per_frame, frames, k_tile)
        return out
    _, Hq, Sq, D = query.shape
    H = layer.fp_k.shape[1]
    n_rep = Hq // H
    q = query[0].float().reshape(H, n_rep * Sq, D)  # query heads h * n_rep .. read KV head h
    lse = None
    for k, _ in _key_tiles(layer, query.dtype, k_tile):
        part = torch.logsumexp(torch.matmul(q, k.float().transpose(1, 2)) * scaling, dim=-1)
        lse = part if lse is None else torch.logaddexp(lse, part)
    mass = torch.zeros(H, n_rep, frames + 1, dtype=torch.float64, device=query.device)
    for k, pos in _key_tiles(layer, query.dtype, k_tile):
        w = torch.exp(torch.matmul(q, k.float().transpose(1, 2)) * scaling - lse.unsqueeze(-1))
        w = w.view(H, n_rep, Sq, -1).mean(dim=2).half().double()  # [H, n_rep, n]
        bins = _frame_bins(pos, sys_len, token_per_frame, frames).view(H, 1, -1).expand(-1, n_rep, -1)
        mass.scatter_add_(2, bins, w)
    return mass.reshape(Hq, frames + 1).cpu()


def video_attention_summary(mass: torch.Tensor, num_kv_heads: int) -> dict:
    """
    mass [layers, Hq, frames + 1] (frame_attention_mass per layer) -> video share and normalized temporal entropy per
    query head [layers][Hq] and per KV head [layers][kv heads] (mean of its query heads); None where undefined
    """
    frames = mass.shape[-1] - 1
    video = mass[..., :frames]
    share = video.sum(-1)
    p = video / share.unsqueeze(-1).clamp_min(1e-300)
    ent = -(torch.where(p > 0, p * torch.log2(p.clamp_min(1e-300)), torch.zeros_like(p))).sum(-1)
    norm = ent / math.log2(frames) if frames > 1 else torch.full_like(ent, float("nan"))
    norm = torch.where(share > 0, norm, torch.full_like(norm, float("nan")))
    L, Hq = share.shape
    share_kv = share.view(L, num_kv_heads, -1).mean(-1)
    ent_kv = norm.view(L, num_kv_heads, -1).mean(-1)  # NaN if any query head of the KV head is undefined

    def lists(t):
        return [[None if math.isnan(x) else round(x, 6) for x in row] for row in t.tolist()]
    return {"frames": frames, "vis_share_kv": lists(share_kv), "entropy_kv": lists(ent_kv),
            "vis_share_q": lists(share), "entropy_q": lists(norm),
            "n_undefined_q": int(torch.isnan(norm).sum()), "n_undefined_kv": int(torch.isnan(ent_kv).sum())}


class VideoAttention:
    """
    While installed, every attention call on a QuantizedKVCache / HeadMixKVCache layer records
    frame_attention_mass of its query tokens (the answer-prefix forward), per decoder layer
    """

    def __init__(self, model, sys_len: int, token_per_frame: int, frames: int):
        lm = model.model.language_model
        self.layer_of = {id(layer.self_attn): i for i, layer in enumerate(lm.layers)}
        self.mass = [None] * len(lm.layers)
        self.dims = (sys_len, token_per_frame, frames)
        self.query_tokens = None
        self._originals = {}

    def install(self, names=("flash_attention_2", "sdpa")):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
        for name in names:
            original = ALL_ATTENTION_FUNCTIONS[name]
            self._originals[name] = original

            def forward(module, query, key, value, attention_mask, *args, _original=original, **kwargs):
                layer = self.layer_of.get(id(module))
                if layer is not None and isinstance(key, (QuantKVLayer, MixedKVLayer)):
                    scaling = kwargs.get("scaling")
                    self.mass[layer] = frame_attention_mass(
                        key, query, module.scaling if scaling is None else scaling, *self.dims)
                    self.query_tokens = query.shape[2]
                return _original(module, query, key, value, attention_mask, *args, **kwargs)
            AttentionInterface.register(name, forward)

    def remove(self):
        from transformers.modeling_utils import AttentionInterface
        for name, original in self._originals.items():
            AttentionInterface.register(name, original)
        self._originals = {}

    def summary(self, num_kv_heads: int) -> dict:
        missing = [i for i, m in enumerate(self.mass) if m is None]
        if missing:
            raise RuntimeError(f"no video attention recorded for layers {missing}")
        return {**video_attention_summary(torch.stack(self.mass), num_kv_heads), "question_tokens": self.query_tokens}


def stream_dims(ev, inputs):
    """(system_size, token_per_frame, total_frames) as in OfflineVideoEval.block_process"""
    input_ids = inputs["input_ids"]
    video_token_id = ev.model.config.video_token_id
    frames = int(inputs["video_grid_thw"][0, 0].item())
    mask = (input_ids[0] == video_token_id).nonzero(as_tuple=True)[0]
    system_size = input_ids[0, :mask[0] - 1].shape[-1] + 1
    token_per_frame = int((input_ids == video_token_id).sum() // frames)
    return system_size, token_per_frame, frames


def answer_forward(ev, inputs, cache, position_ids_full, layers, video_attention: Optional[VideoAttention] = None):
    """
    The first forward of OfflineVideoEval._generation_stage (every token after the video) against `cache`, with
    captures at `layers` (and video_attention installed during it, if given). Returns (logits at the last position
    [vocab] fp32, Capture)
    """
    input_ids = inputs["input_ids"]
    mask = (input_ids[0] == ev.model.config.video_token_id).nonzero(as_tuple=True)[0]
    post = input_ids[:, mask[-1] + 1:]
    pos = torch.arange(post.shape[1], device=post.device) + position_ids_full[0, 0, -1] + 1
    pos = pos.view(1, 1, -1).expand(3, 1, -1)
    capture = Capture(ev.model, layers)
    if video_attention is not None:
        video_attention.install()
    try:
        with torch.inference_mode():
            logits = ev.model(post, past_key_values=cache, position_ids=pos).logits[0, -1].float().cpu()
    finally:
        capture.remove()
        if video_attention is not None:
            video_attention.remove()
    return logits, capture


def compare(base: dict, var: dict, layer: int, kv_head: int, n_rep: int, letter_ids: list) -> dict:
    """Metrics of a variant vs the baseline; base / var: {"logits", "attn_out", "pre_o", "last_hidden"} (CPU fp32)"""
    a_b, a_v = base["attn_out"][layer], var["attn_out"][layer]
    out = {
        "attn_out_mse": float((a_v - a_b).pow(2).mean()),
        "attn_out_rel": float((a_v - a_b).pow(2).sum() / a_b.pow(2).sum().clamp_min(1e-30)),
        "last_hidden_mse": float((var["last_hidden"] - base["last_hidden"]).pow(2).mean()),
    }
    # o_proj input [tokens, query heads * head_dim]; query heads kv_head * n_rep .. + n_rep - 1 read this KV head
    S, D = base["pre_o"][layer].shape[0], base["head_dim"]
    heads = slice(kv_head * n_rep, (kv_head + 1) * n_rep)
    p_b = base["pre_o"][layer].view(S, -1, D)[:, heads]
    p_v = var["pre_o"][layer].view(S, -1, D)[:, heads]
    out["attn_head_mse"] = float((p_v - p_b).pow(2).mean())
    lp_b = torch.log_softmax(base["logits"].double(), -1)
    lp_v = torch.log_softmax(var["logits"].double(), -1)
    out["kl_full"] = float((lp_b.exp() * (lp_b - lp_v)).sum())
    ids = torch.tensor(letter_ids)
    lo_b = torch.log_softmax(base["logits"][ids].double(), -1)
    lo_v = torch.log_softmax(var["logits"][ids].double(), -1)
    out["kl_options"] = float((lo_b.exp() * (lo_b - lo_v)).sum())
    out["argmax_base"], out["argmax_var"] = int(base["logits"].argmax()), int(var["logits"].argmax())
    out["argmax_changed"] = out["argmax_base"] != out["argmax_var"]
    out["answer_base"] = chr(ord("A") + int(lo_b.argmax()))
    out["answer_var"] = chr(ord("A") + int(lo_v.argmax()))
    out["answer_changed"] = out["answer_base"] != out["answer_var"]
    return out


# ---------------------------------------------------------------------------
# One video
# ---------------------------------------------------------------------------

def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _run_config(ev, inputs, head_bits, layers, dump: bool = False, video_attention: bool = False):
    """
    Prefill with head_bits and the answer-prefix forward -> (captures dict, cache stats, cost, dump);
    video_attention: also the captures' "video_attention" (VideoAttention.summary).
    cost (measurements of this run, not settings): prefill_s (streaming prefill), total_s (prefill + answer-prefix
    forward, incl. the video attention pass if requested), peak_mem_alloc_bytes / peak_mem_reserved_bytes
    (torch.cuda.max_memory_allocated / _reserved since a reset at the start of the run; None without CUDA). Wall
    times are read after torch.cuda.synchronize()
    """
    system_size, T, frames = stream_dims(ev, inputs)
    ev.set_head_bits(head_bits)
    ev.dump_evict = dump
    cuda = torch.cuda.is_available()
    _sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    try:
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], system_size, T, frames)
    finally:
        ev.dump_evict = False
    _sync()
    prefill_s = time.time() - start
    num_kv_heads = ev._kv_shape()[1]
    # Storage of the prefill: the answer-prefix forward appends its tokens to the cache, which stats() would count
    # as retained vision tokens (and bytes)
    stats = cache.stats()
    vattn = VideoAttention(ev.model, system_size, T, frames) if video_attention else None
    logits, cap = answer_forward(ev, inputs, cache, pos_full, layers, vattn)
    _sync()
    cost = {"prefill_s": prefill_s, "total_s": time.time() - start,
            "peak_mem_alloc_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
            "peak_mem_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cuda else None}
    stats.update(num_compressions=sum(e["compressed"] for e in ev.last_block_log),
                 max_kv_bytes_before_compress=max(e["bytes_after_insert"] for e in ev.last_block_log))
    text_config = getattr(ev.model.config, "text_config", ev.model.config)
    head_dim = text_config.hidden_size // text_config.num_attention_heads
    out = {"logits": logits, "attn_out": cap.attn_out, "pre_o": cap.pre_o, "last_hidden": cap.last_hidden,
           "head_dim": head_dim}
    if vattn is not None:
        out["video_attention"] = vattn.summary(num_kv_heads)
    evict = ev.last_evict_dump if dump else None
    ev.last_evict_dump = None
    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, stats, cost, evict


def save_evict_dump(path: str, dump: dict, meta: dict) -> dict:
    """np.savez_compressed via a temporary file; returns raw and file sizes"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = dict(dump)
    arrays["meta"] = np.array(json.dumps({**json.loads(str(dump["meta"])), **meta}))
    raw = sum(a.nbytes for a in arrays.values())
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return {"evict_dump_raw_bytes": int(raw), "evict_dump_file_bytes": os.path.getsize(path)}


def run_video(ev, item: dict, inputs, heads: list, letter_ids: list, done: set, emit: Callable[[dict], None],
              dump_path: Optional[str] = None) -> int:
    """Baseline + one variant per unfinished head of `heads`; emit(row) per configuration. Returns variants run"""
    num_layers, num_kv_heads, _ = ev._kv_shape()
    text_config = getattr(ev.model.config, "text_config", ev.model.config)
    n_rep = text_config.num_attention_heads // num_kv_heads
    todo = [h for h in heads if (str(item["video_name"]), h) not in done]
    dump = dump_path is not None and not os.path.exists(dump_path)
    if not todo and not dump:
        return 0
    key = {"video": str(item["video_name"]), "task_type": item.get("task_type"), "question_id": item.get("question_id"),
           "ground_truth": item.get("answer")}
    layers = [h // num_kv_heads for h in todo]
    base, stats, cost, evict = _run_config(ev, inputs, variant_bits(num_layers, num_kv_heads, None), layers,
                                           dump, video_attention=True)
    system_size, T, frames = stream_dims(ev, inputs)
    lo = torch.log_softmax(base["logits"][torch.tensor(letter_ids)].double(), -1)
    # Every task recomputes this baseline: headmix_aggregate.py checks the shards agree on these distributions
    top = torch.softmax(base["logits"].double(), -1).topk(BASELINE_TOPK)
    row = {"kind": "baseline", **key, "answer": chr(ord("A") + int(lo.argmax())), "argmax": int(base["logits"].argmax()),
           "option_logprobs": [round(float(x), 6) for x in lo], "option_probs": lo.exp().tolist(),
           "topk_ids": top.indices.tolist(), "topk_probs": top.values.tolist(), "frames": frames, "token_per_frame": T,
           "system_tokens": system_size, "n_vision_tokens": frames * T, **cost,
           "kv_bytes": stats["kv_bytes"], "retained_vision_tokens_per_head": stats["retained_vision_tokens_per_head"],
           "num_compressions": stats["num_compressions"], "video_attention": base["video_attention"]}
    row["correct"] = row["answer"] == item.get("answer")
    if evict is not None:
        row.update(save_evict_dump(dump_path, evict, {**key, "head_bits": "all 4-bit KIVI (baseline)",
                                                      "frames": frames}))
        print(f"  eviction dump {dump_path}: {row['evict_dump_raw_bytes'] / 2**20:.1f} MiB raw, "
              f"{row['evict_dump_file_bytes'] / 2**20:.1f} MiB compressed", flush=True)
    emit(row)
    for flat in todo:
        layer, kv_head = divmod(flat, num_kv_heads)
        var, vstats, vcost, _ = _run_config(ev, inputs, variant_bits(num_layers, num_kv_heads, flat), [layer])
        kept = vstats["retained_vision_tokens_per_kv_head"]
        others = [kept[layer][h] for h in range(num_kv_heads) if h != kv_head]
        metrics = compare(base, var, layer, kv_head, n_rep, letter_ids)
        emit({"kind": "variant", **key, "flat_head": flat, "layer": layer, "kv_head": kv_head, **metrics,
              "kept_tokens_head": kept[layer][kv_head],
              "kept_tokens_layer_others_mean": sum(others) / len(others) if others else None,
              "kept_tokens_base": stats["retained_vision_tokens_per_kv_head"][layer][kv_head],
              "kv_bytes": vstats["kv_bytes"], "kv_bytes_2bit": vstats["kv_bytes_2bit"],
              "kv_bytes_base": stats["kv_bytes"], **vcost})
        print(f"  head {flat} (layer {layer}, kv {kv_head}): KL {metrics['kl_full']:.3e}, attn MSE "
              f"{metrics['attn_out_mse']:.3e}, kept {kept[layer][kv_head]} vs "
              f"{stats['retained_vision_tokens_per_kv_head'][layer][kv_head]} at 4-bit", flush=True)
    return len(todo)


class JsonlWriter:
    """emit(row): append one JSON line (plus the `extra` fields) and flush it to disk (resume-safe)"""

    def __init__(self, path: str, extra: Optional[dict] = None):
        self.path = path
        self.extra = extra or {}
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, row: dict):
        with open(self.path, "a") as f:
            f.write(json.dumps({**row, **self.extra}) + "\n")
            f.flush()
            os.fsync(f.fileno())


def finished_pairs(path: str) -> set:
    """(video, flat_head) of the variant rows already in a shard's jsonl (an incomplete last record not counted)"""
    if not os.path.exists(path):
        return set()
    return {(row["video"], row["flat_head"]) for row in read_jsonl(path) if row.get("kind") == "variant"}


# ---------------------------------------------------------------------------
# Provenance of a shard: experiment fingerprint
# ---------------------------------------------------------------------------

def file_sha256(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tracked_dirty(path: Optional[str] = None) -> bool:
    """True if a tracked file of this repo is modified (untracked files are ignored, like `git status -uno`)"""
    root = path or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    r = subprocess.run(["git", "-C", root, "status", "--porcelain", "-uno"], capture_output=True, text=True)
    return bool(r.stdout.strip()) if r.returncode == 0 else False


def experiment_fingerprint(ev, args, videos: list, source: str) -> dict:
    """
    Everything a stage-1 measurement depends on except the head range: the evaluator's settings (model path, block,
    compress, max frames, pixels, ratios, pooling, KIVI group / residual, OSCAR rotation dir and options, git
    commit and dirty flag), the sha256 of the OSCAR rotation files and calibration.json, the model shape, and the
    identity of every (video, question)
    """
    from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION
    num_layers, num_kv_heads, head_dim = ev._kv_shape()
    rot = args.oscar_rotation_dir
    settings = dict(ev.experiment_config(args.dataset))
    if "git_dirty" in settings:
        # Only modified tracked files change what runs; untracked files (logs, notes) must not block a resume or give
        # concurrent shards different experiment hashes (review 2, Codex). Same rule as the submit wrappers (-uno).
        settings["git_dirty"] = tracked_dirty()
    return {
        "settings": settings,
        "oscar_rotation_sha256": {name: file_sha256(os.path.join(rot, name))
                                  for name in (OSCAR_K_ROTATION, OSCAR_V_ROTATION, "calibration.json")},
        "model": {"path": args.model_path, "num_layers": num_layers, "num_kv_heads": num_kv_heads,
                  "head_dim": head_dim},
        "video_source": source,
        "videos": [{"video": str(v["video_name"]), "video_path": v.get("video"), "task_type": v.get("task_type"),
                    "question_id": v.get("question_id"), "answer": v.get("answer"),
                    "question_sha256": hashlib.sha256(format_question(v, args.dataset).encode()).hexdigest()}
                   for v in videos],
    }


def _differences(stored, current, prefix: str = "") -> list:
    """Dotted paths where two JSON values differ"""
    if isinstance(stored, dict) and isinstance(current, dict):
        out = []
        for k in sorted(set(stored) | set(current), key=str):
            out += _differences(stored.get(k), current.get(k), f"{prefix}{k}.")
        return out
    if isinstance(stored, list) and isinstance(current, list) and len(stored) == len(current):
        out = []
        for i, (a, b) in enumerate(zip(stored, current)):
            out += _differences(a, b, f"{prefix.rstrip('.')}[{i}].")
        return out
    if stored != current:
        return [f"{prefix.rstrip('.')}: {json.dumps(stored)[:80]} (stored) != {json.dumps(current)[:80]} (now)"]
    return []


def open_shard(jsonl: str, meta_path: str, meta: dict) -> tuple:
    """
    (meta, finished pairs) of a shard for the run described by `meta` (which holds "fingerprint" = {"experiment",
    "heads"}). First run: the meta, with fingerprint_sha256 and experiment_sha256, is written before any row and
    is not rewritten later except for the progress fields (finished_pairs, runs). Resume: the stored fingerprint
    must equal this run's and every row must carry it, otherwise SystemExit naming the differences (the shard was
    measured with other settings, code, rotations, videos or heads: move it away or use another OUT_DIR); an
    incomplete last record is dropped first (read_jsonl repair).
    """
    fp_sha = canonical_sha256(meta["fingerprint"])
    rows = read_jsonl(jsonl, repair=True) if os.path.exists(jsonl) else []
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            stored = json.load(f)
        if "fingerprint" not in stored:
            raise SystemExit(f"refusing to resume {jsonl}: {meta_path} has no experiment fingerprint (written by an "
                             f"older headmix_sensitivity.py); move the shard away or use another OUT_DIR")
        if canonical_sha256(stored["fingerprint"]) != fp_sha:
            diff = _differences(stored["fingerprint"], meta["fingerprint"])
            raise SystemExit(f"refusing to resume {jsonl}: it was measured with another experiment fingerprint "
                             f"({len(diff)} differences; move the shard away or use another OUT_DIR):\n  " +
                             "\n  ".join(diff[:20]))
        meta = stored
    elif rows:
        raise SystemExit(f"refusing to resume {jsonl}: {len(rows)} rows but no {meta_path}, so their settings are "
                         f"unknown; move the shard away or use another OUT_DIR")
    else:
        meta = {**meta, "fingerprint_sha256": fp_sha,
                "experiment_sha256": canonical_sha256(meta["fingerprint"]["experiment"]), "runs": []}
    foreign = sum(row.get("fingerprint") != fp_sha for row in rows)
    if foreign:
        raise SystemExit(f"refusing to resume {jsonl}: {foreign} of {len(rows)} rows carry another fingerprint than "
                         f"{meta_path} ({fp_sha[:12]})")
    write_meta(meta_path, meta)
    return meta, {(r["video"], r["flat_head"]) for r in rows if r.get("kind") == "variant"}


def write_meta(path: str, meta: dict):
    with open(path + ".tmp", "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(path + ".tmp", path)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True)
    p.add_argument("--dataset", default="mlvu")
    p.add_argument("--data_path", default=None)
    p.add_argument("--oscar_rotation_dir", required=True, help="OSCAR rotations of the 2-bit heads (mlvu_v8_t4096)")
    p.add_argument("--out_dir", default=None, help=f"default: $OUT_DIR or {DEFAULT_OUT_DIR}")
    p.add_argument("--video_list", default=None, help="video_name per line (overrides calibration.json)")
    p.add_argument("--num_videos", type=int, default=8)
    p.add_argument("--head_start", type=int, default=None)
    p.add_argument("--head_end", type=int, default=None)
    p.add_argument("--shard_index", type=int, default=None)
    p.add_argument("--num_shards", type=int, default=None)
    p.add_argument("--dump_evict_scores", action="store_true",
                   help="Baseline pass only: save every vision token's eviction score per layer / KV head "
                        "(<out_dir>/evict_dump/<video>.npz, ~tens of MB per video)")
    p.add_argument("--kivi_group_size", type=int, default=64)
    p.add_argument("--max_frames_num", type=int, default=768)
    p.add_argument("--block_size", type=int, default=46)
    p.add_argument("--compress_frame_num", type=int, default=34)
    p.add_argument("--query_ratio", type=float, default=0.125)
    p.add_argument("--tar_ratio", type=float, default=0.5)
    p.add_argument("--video_max_pixels", type=int, default=0)
    p.add_argument("--video_total_pixels", type=int, default=19267584)
    p.add_argument("--no_load_dumped", action="store_true", help="Do not use the preprocessed video dumps")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if (args.num_shards is None) != (args.shard_index is None):
        parser.error("--shard_index and --num_shards go together")
    if args.num_shards is not None and (args.head_start is not None or args.head_end is not None):
        parser.error("use either --shard_index / --num_shards or --head_start / --head_end")
    out_dir = args.out_dir or os.environ.get("OUT_DIR") or DEFAULT_OUT_DIR

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model_path)
    text_config = getattr(config, "text_config", config)
    num_layers, num_kv_heads = text_config.num_hidden_layers, text_config.num_key_value_heads
    heads = head_range(num_layers * num_kv_heads, args.head_start, args.head_end, args.shard_index, args.num_shards)
    if args.num_shards is not None:
        tag = f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}"
    else:
        tag = f"heads_{heads[0]:03d}_{heads[-1] + 1:03d}"
    jsonl = os.path.join(out_dir, "shards", f"{tag}.jsonl")
    meta_path = os.path.join(out_dir, "shards", f"{tag}.json")

    ev = OfflineVideoEval(
        model_path=args.model_path, max_frames_num=args.max_frames_num, block_size=args.block_size,
        compress_frame_num=args.compress_frame_num, compression_method="infinipot-v", tar_ratio=args.tar_ratio,
        query_ratio=args.query_ratio, adaptive_pooling=True, load_dumped=not args.no_load_dumped,
        video_max_pixels=args.video_max_pixels, video_total_pixels=args.video_total_pixels, kv_bits="mixed",
        head_bits=variant_bits(num_layers, num_kv_heads, None), kivi_group_size=args.kivi_group_size,
        oscar_rotation_dir=args.oscar_rotation_dir,
    )
    ev._load_oscar_rotations()  # fail before the first video if the rotations are unusable
    dataset = ev.load_dataset(args.dataset, args.data_path)
    videos, source = select_videos(dataset, args.oscar_rotation_dir, args.video_list, args.num_videos)
    os.makedirs(os.path.dirname(jsonl), exist_ok=True)
    fingerprint = {"experiment": experiment_fingerprint(ev, args, videos, source), "heads": heads}
    meta = {"tag": tag, "heads": heads, "videos": [str(v["video_name"]) for v in videos],
            "video_tasks": [v["task_type"] for v in videos], "video_source": source, "args": vars(args),
            "out_dir": out_dir, "num_layers": num_layers, "num_kv_heads": num_kv_heads, "metrics": list(METRICS),
            "git": git_repo_state(), "settings": ev.experiment_config(args.dataset), "started": time.time(),
            "fingerprint": fingerprint}
    # Refuses a shard measured with another fingerprint; on resume the stored meta is kept, only progress changes
    meta, done = open_shard(jsonl, meta_path, meta)
    emit = JsonlWriter(jsonl, extra={"fingerprint": meta["fingerprint_sha256"]})
    run = {"started": time.time(), "pairs_at_start": len(done), "git": git_repo_state(),
           "dump_evict_scores": args.dump_evict_scores}
    meta["runs"].append(run)
    print(f"{tag}: heads {heads[0]}..{heads[-1]}, {len(videos)} videos ({source}), {len(done)} pairs done, "
          f"fingerprint {meta['fingerprint_sha256'][:12]}, out {out_dir}", flush=True)
    t0 = time.time()
    for i, item in enumerate(videos):
        dump_path = (os.path.join(out_dir, "evict_dump", f"{str(item['video_name']).replace(os.sep, '_')}.npz")
                     if args.dump_evict_scores else None)
        pending = [h for h in heads if (str(item["video_name"]), h) not in done]
        if not pending and (dump_path is None or os.path.exists(dump_path)):
            print(f"[{i + 1}/{len(videos)}] {item['video_name']}: done", flush=True)
            continue
        start = time.time()
        inputs = ev.prepare_video_input(item["video"], format_question(item, args.dataset), i == 0)
        letters = option_letter_ids(ev.processor.tokenizer, len(item["choices"]))
        n = run_video(ev, item, inputs, heads, letters, done, emit, dump_path)
        print(f"[{i + 1}/{len(videos)}] {item['task_type']} {item['video_name']}: {n} variants in "
              f"{time.time() - start:.0f}s", flush=True)
        del inputs
        meta["finished_pairs"] = len(finished_pairs(jsonl))
        run["elapsed_s"] = time.time() - t0
        write_meta(meta_path, meta)
    meta["finished_pairs"] = len(finished_pairs(jsonl))
    run.update(elapsed_s=time.time() - t0, finished=time.time())
    write_meta(meta_path, meta)
    expected = len(heads) * len(videos)
    print(f"{tag}: {meta['finished_pairs']}/{expected} (video, head) pairs in {jsonl}", flush=True)
    if meta["finished_pairs"] < expected:
        sys.exit(1)


if __name__ == "__main__":
    main()
