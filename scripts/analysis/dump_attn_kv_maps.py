"""
Dump layer- and head-wise attention maps plus K/V distributions for Qwen2-VL-7B.

    python scripts/analysis/dump_attn_kv_maps.py --model_path <Qwen2-VL-7B-Instruct> \
        --out /data/dlehddnjs245/tmp/attn_kv_1116 --slot 0

Default settings match the InfiniPot-V Full-KV eval path used with the 6K/3K
paper sampling (max_frames 768, total_pixels 24576*28*28, pooling off,
low_mem_prefill on, compression none). Slot 0 is always MLVU 3_ego/ego_82.mp4
(scripts/analysis/attn_kv_maps_videos.json). Slots 1-3 are one more MLVU video and two
Video-MME videos.

For each cache mode (fp16 Full KV, and optionally InfiniPot-V 6K compression)
the script prefills one video, runs the question tokens, then writes:

  meta.json              video path, question, choices, answer, subtitle path,
                         grid, segment bounds, settings, git commit
  question.txt           formatted prompt
  subtitle.srt           copied when the dataset provides a subtitle file
  frames/frame_XXXX.jpg  every model-input frame (qwen-vl-utils sampling)
  tokens.npz             type, frame, row, col, rope_pos, input_ids
  attn.npz               last-token and question-mean weights [layers, Hq, L],
                         question-token weights downsampled over keys
                         [layers, Hq, Q, bins], optional 256x256 block map
                         [layers, Hq, bins, bins], per-head mass and entropy
  kv_dist.npz            per layer × KV head, for K post-RoPE, K pre-RoPE, V:
                         channel abs mean/max, token L2, quantiles, ~20k samples
  summary.json           shapes, timings, output sizes

Attention weights are computed as softmax(Q K^T / sqrt(d)) from hooks, in
tiles, because SDPA/FlashAttention do not return weights. Queries of the
question tokens are captured at the question forward; keys come from the
FP16 cache (post-M-RoPE). Pre-RoPE K is recorded by wrapping
apply_multimodal_rotary_pos_emb.

--qt_vdim (Full KV only) instead writes, for every layer, the softmax rows of
all question tokens (qt_prob_LXX.npz, [Q, Hq, N] fp16), the cache V of one KV
head and the per-head attention output before o_proj (qt_vdim.npz), and checks
o == P·V for --qt_vdim_head on every layer before saving (scripts/analysis/dump_qt_vdim.sbatch).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))

from attn_kv_math import (  # noqa: E402
    QUANTILES,
    TOKEN_SYSTEM,
    TOKEN_TEXT,
    TOKEN_VISION,
    accumulate_block_map,
    attn_output_from_probs,
    check_head_output,
    chunked_attn_weights,
    compressed_token_metadata,
    finalize_block_map,
    kv_distribution,
    parse_index_ranges,
    qtfig2_check_rows,
    qtfig2_query_positions,
    qt_vdim_raw_bytes,
    segment_bounds,
    selected_attn_rows,
    segment_mass_and_entropy,
    token_metadata,
)
from vkv.dataset_utils import format_question, get_default_data_path  # noqa: E402

DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_kv_maps_videos.json")
DEFAULT_TOTAL_PIXELS = 24576 * 28 * 28
DEFAULT_MAX_FRAMES = 768
DEFAULT_OUT = "/data/dlehddnjs245/tmp/attn_kv_1116"
SLOT0_VIDEO_REL = "3_ego/ego_82.mp4"


def git_state(path: str) -> dict:
    head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    branch = subprocess.run(["git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"commit": head, "branch": branch, "dirty": dirty}


def load_manifest(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    videos = data["videos"] if isinstance(data, dict) else data
    videos = sorted(videos, key=lambda x: int(x["slot"]))
    if [int(v["slot"]) for v in videos] != list(range(len(videos))):
        raise ValueError(f"manifest slots must be 0..n-1, got {[v['slot'] for v in videos]}")
    slot0 = videos[0]
    rel = slot0.get("video_rel", "").replace("\\", "/").lstrip("/")
    if slot0.get("dataset") != "mlvu" or rel != SLOT0_VIDEO_REL:
        raise ValueError(f"slot 0 must be MLVU {SLOT0_VIDEO_REL}, got dataset={slot0.get('dataset')} video_rel={rel}")
    return videos


def _video_basename_match(path: str, video_rel: str) -> bool:
    norm = path.replace("\\", "/")
    rel = video_rel.replace("\\", "/").lstrip("/")
    return norm.endswith("/" + rel) or norm.endswith(rel) or os.path.basename(norm) == os.path.basename(rel)


def resolve_item(ev, entry: dict):
    """Map a manifest entry to one EvalDataset item (question + paths)."""
    dataset = entry["dataset"]
    data = ev.load_dataset(dataset, entry.get("data_path")).data
    if dataset == "mlvu":
        rel = entry["video_rel"]
        matches = [x for x in data if _video_basename_match(x["video"], rel)]
        if not matches:
            raise FileNotFoundError(
                f"MLVU video {rel} not found in {get_default_data_path('mlvu')} "
                f"(looked at {len(data)} items). Check INFINIPOT_DATA."
            )
        matches.sort(key=lambda x: (str(x.get("question_id") or ""), str(x.get("questions") or "")))
        idx = int(entry.get("question_index", 0))
        if idx < 0 or idx >= len(matches):
            raise IndexError(f"{rel} has {len(matches)} questions, question_index={idx}")
        item = dict(matches[idx])
        item["n_questions_for_video"] = len(matches)
        item["question_index"] = idx
        return item
    if dataset == "videomme":
        duration = entry["duration"]
        in_dur = [x for x in data if x.get("duration") == duration]
        seen, unique = set(), []
        for x in in_dur:
            if x["video"] in seen:
                continue
            seen.add(x["video"])
            unique.append(x)
        idx = int(entry.get("index_in_duration", 0))
        if idx < 0 or idx >= len(unique):
            raise IndexError(f"Video-MME duration={duration} has {len(unique)} videos, index={idx}")
        item = dict(unique[idx])
        item["question_index"] = 0
        return item
    raise ValueError(f"unsupported dataset {dataset}")


def _to_pil_frame(frame):
    from PIL import Image
    if hasattr(frame, "convert"):
        return frame.convert("RGB")
    if torch.is_tensor(frame):
        arr = frame.detach().cpu()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = arr.permute(1, 2, 0)
        arr = arr.numpy()
    else:
        arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.dtype != np.uint8:
        amax = float(arr.max()) if arr.size else 1.0
        arr = np.clip(arr, 0, 1 if amax <= 1.5 else 255)
        if arr.max() <= 1.5:
            arr = arr * 255.0
        arr = arr.astype(np.uint8)
    return Image.fromarray(arr)


def save_input_frames(messages, frame_dir: str, quality: int = 95) -> dict:
    """Save every frame that qwen-vl-utils feeds the processor (same sampling as the model)."""
    from qwen_vl_utils import process_vision_info

    os.makedirs(frame_dir, exist_ok=True)
    _, video = process_vision_info(messages)
    if video is None:
        raise RuntimeError("process_vision_info returned no video")
    if torch.is_tensor(video):
        frames = [video[i] for i in range(video.shape[0])]
    elif isinstance(video, (list, tuple)) and video and torch.is_tensor(video[0]) and video[0].ndim == 4:
        frames = [video[0][i] for i in range(video[0].shape[0])]
    else:
        frames = list(video)
    paths, sizes = [], []
    for i, fr in enumerate(frames):
        img = _to_pil_frame(fr)
        rel = f"frames/frame_{i:04d}.jpg"
        img.save(os.path.join(frame_dir, f"frame_{i:04d}.jpg"), format="JPEG", quality=quality, optimize=True)
        paths.append(rel)
        sizes.append(list(img.size))  # [w, h]
    return {"n_frames": len(paths), "paths": paths, "sizes_wh": sizes, "jpeg_quality": quality}


def copy_subtitle(item: dict, dest: str) -> str | None:
    src = item.get("subtitle")
    if not src or not os.path.isfile(src):
        return None
    shutil.copy2(src, dest)
    return os.path.basename(dest)


class AttentionHooks:
    """Capture question-token queries (post-RoPE), pre-RoPE K, and an optional 256×256 running map."""

    def __init__(self, model, n_bins: int = 256, collect_attn2d: bool = True, q_chunk: int = 32, k_tile: int = 4096):
        layers = model.model.language_model.layers
        self.layer_of = {id(layer.self_attn): i for i, layer in enumerate(layers)}
        self.n_layers = len(layers)
        self.n_bins = n_bins
        self.collect_attn2d = collect_attn2d
        self.q_chunk = q_chunk
        self.k_tile = k_tile
        self.scale = None
        self.total_len = None
        self.mode = None  # None, "prefill", "text"
        self._pre_i = 0
        self.reset()
        self._orig_attn = {}
        self._rope_wrapped = []
        self.qt = None  # Figure-2 style dump state (setup_qtfig2)
        self.qv = None  # question-token probs / per-head output state (setup_qt_vdim)
        self.v2v = None  # video-query statistics (scripts/analysis/v2v_math.py V2VAccumulator, dump_v2v_attn.py)
        self.capture_pre_rope = True

    def reset(self):
        n = self.n_layers
        self.text_q = [None] * n
        self.pre_rope_k = [[] for _ in range(n)]
        self.attn2d_sum = None
        self.attn2d_count = None
        self._pre_i = 0

    def begin_forward(self):
        self._pre_i = 0

    def _ensure_attn2d(self, n_heads: int, device):
        if not self.collect_attn2d or self.attn2d_sum is not None:
            return
        bins = self.n_bins
        self.attn2d_sum = torch.zeros(self.n_layers, n_heads, bins, bins, dtype=torch.float64, device="cpu")
        self.attn2d_count = torch.zeros(self.n_layers, bins, bins, dtype=torch.float64, device="cpu")

    def record_attn(self, module, query, key, scaling):
        layer = self.layer_of.get(id(module))
        if self.mode is None or layer is None:
            return
        # query: [B, Hq, S, D], key: [B, Hkv, L, D] (L includes past + new)
        n_new = query.shape[2]
        length = key.shape[2]
        if self.mode == "text":
            self.text_q[layer] = query[0].detach().to("cpu", dtype=torch.float16)
            q_start = length - n_new
        else:
            q_start = length - n_new
        if not self.collect_attn2d or self.total_len is None:
            return
        self._ensure_attn2d(query.shape[1], query.device)
        scale = float(scaling) if scaling is not None else (1.0 / (query.shape[-1] ** 0.5))
        q = query[0]
        k = key[0]
        for qs in range(0, n_new, self.q_chunk):
            qe = min(n_new, qs + self.q_chunk)
            attn = chunked_attn_weights(
                q[:, qs:qe], k, scale=scale, q_chunk=self.q_chunk, k_tile=self.k_tile,
                causal=True, q_offset=q_start + qs,
            )
            accumulate_block_map(
                self.attn2d_sum[layer], self.attn2d_count[layer],
                attn.cpu(), self.n_bins, q_start + qs, self.total_len,
            )
            del attn

    def setup_qtfig2(self, layers, query_pos: torch.Tensor, total_len: int, n_heads: int, head_dim: int,
                     row_chunk: int = 16, k_tile: int = 8192):
        """Allocate CPU buffers for attention output [N, Hq, D] and selected probability rows [R, Hq, N]."""
        pos = query_pos.to(torch.int64).cpu()
        if pos.numel() == 0 or bool((pos[1:] <= pos[:-1]).any()) or int(pos[-1]) >= total_len or int(pos[0]) < 0:
            raise ValueError("query_pos must be sorted, unique and inside [0, total_len)")
        layers = sorted(set(int(x) for x in layers))
        bad = [x for x in layers if x < 0 or x >= self.n_layers]
        if bad:
            raise ValueError(f"qtfig2 layers {bad} outside 0..{self.n_layers - 1}")
        n_rows = int(pos.numel())
        self.qt = {
            "layers": layers,
            "pos": pos,
            "total_len": int(total_len),
            "row_chunk": int(row_chunk),
            "k_tile": int(k_tile),
            "out": {x: torch.zeros(total_len, n_heads, head_dim, dtype=torch.float16) for x in layers},
            "filled": {x: torch.zeros(total_len, dtype=torch.bool) for x in layers},
            "prob": {x: torch.zeros(n_rows, n_heads, total_len, dtype=torch.float16) for x in layers},
            "rows_done": {x: torch.zeros(n_rows, dtype=torch.bool) for x in layers},
        }

    def record_qtfig2(self, module, query, key, out, scaling):
        qt = self.qt
        if qt is None or self.mode is None:
            return
        layer = self.layer_of.get(id(module))
        if layer is None or layer not in qt["out"]:
            return
        attn_output = out[0] if isinstance(out, (tuple, list)) else out
        n_heads, n_new = query.shape[1], query.shape[2]
        length = key.shape[2]
        q_start = length - n_new
        if length > qt["total_len"] or q_start < 0:
            raise RuntimeError(f"qtfig2 layer {layer}: key length {length} / new {n_new} outside N={qt['total_len']}")
        # FlashAttention-2 / SDPA interfaces return [B, S, Hq, D] (reshaped to Hq*D before o_proj)
        if tuple(attn_output.shape[:3]) != (1, n_new, n_heads):
            raise RuntimeError(f"qtfig2 layer {layer}: unexpected attention output shape {tuple(attn_output.shape)}")
        qt["out"][layer][q_start:length] = attn_output[0].detach().to("cpu", dtype=torch.float16)
        qt["filled"][layer][q_start:length] = True
        pos = qt["pos"]
        lo = int(torch.searchsorted(pos, q_start))
        hi = int(torch.searchsorted(pos, length))
        if hi <= lo:
            return
        scale = float(scaling) if scaling is not None else (1.0 / (query.shape[-1] ** 0.5))
        q0, k0 = query[0], key[0]
        step = qt["row_chunk"]
        for rs in range(lo, hi, step):
            re_ = min(hi, rs + step)
            rows = pos[rs:re_]
            local = (rows - q_start).to(q0.device)
            probs = selected_attn_rows(q0.index_select(1, local), k0, rows, scale=scale,
                                       row_chunk=step, k_tile=qt["k_tile"])
            qt["prob"][layer][rs:re_, :, :length] = probs.to("cpu", dtype=torch.float16)
            qt["rows_done"][layer][rs:re_] = True
            del probs

    def setup_qt_vdim(self, query_pos: torch.Tensor, total_len: int, n_heads: int, head_dim: int,
                      prob_heads: list[int], row_chunk: int = 16, k_tile: int = 8192):
        """Buffers for question-token rows on every layer: probs [R, len(prob_heads), N], output [R, Hq, D]."""
        pos = query_pos.to(torch.int64).cpu()
        if pos.numel() == 0 or bool((pos[1:] <= pos[:-1]).any()) or int(pos[-1]) >= total_len or int(pos[0]) < 0:
            raise ValueError("query_pos must be sorted, unique and inside [0, total_len)")
        heads = [int(h) for h in prob_heads]
        if not heads or sorted(set(heads)) != heads or heads[0] < 0 or heads[-1] >= n_heads:
            raise ValueError(f"prob_heads must be sorted unique heads in 0..{n_heads - 1}, got {prob_heads}")
        n_rows = int(pos.numel())
        n = self.n_layers
        self.qv = {
            "pos": pos,
            "total_len": int(total_len),
            "heads": heads,
            "row_chunk": int(row_chunk),
            "k_tile": int(k_tile),
            "prob": [torch.zeros(n_rows, len(heads), total_len, dtype=torch.float16) for _ in range(n)],
            "out": [torch.zeros(n_rows, n_heads, head_dim, dtype=torch.float16) for _ in range(n)],
            "rows_done": [torch.zeros(n_rows, dtype=torch.bool) for _ in range(n)],
        }

    def record_qt_vdim(self, module, query, key, out, scaling):
        qv = self.qv
        if qv is None or self.mode is None:
            return
        layer = self.layer_of.get(id(module))
        if layer is None:
            return
        attn_output = out[0] if isinstance(out, (tuple, list)) else out
        n_heads, n_new = query.shape[1], query.shape[2]
        length = key.shape[2]
        q_start = length - n_new
        if length > qv["total_len"] or q_start < 0:
            raise RuntimeError(f"qt_vdim layer {layer}: key length {length} / new {n_new} outside N={qv['total_len']}")
        pos = qv["pos"]
        lo = int(torch.searchsorted(pos, q_start))
        hi = int(torch.searchsorted(pos, length))
        if hi <= lo:
            return
        if tuple(attn_output.shape[:3]) != (1, n_new, n_heads):
            raise RuntimeError(f"qt_vdim layer {layer}: unexpected attention output shape {tuple(attn_output.shape)}")
        local_all = (pos[lo:hi] - q_start).to(attn_output.device)
        # attention output before o_proj, [B, S, Hq, D] -> rows [r, Hq, D]
        qv["out"][layer][lo:hi] = attn_output[0].index_select(0, local_all).detach().to("cpu", dtype=torch.float16)
        scale = float(scaling) if scaling is not None else (1.0 / (query.shape[-1] ** 0.5))
        q0, k0 = query[0], key[0]
        heads = torch.tensor(qv["heads"], device=q0.device)
        all_heads = len(qv["heads"]) == n_heads
        step = qv["row_chunk"]
        for rs in range(lo, hi, step):
            re_ = min(hi, rs + step)
            rows = pos[rs:re_]
            local = (rows - q_start).to(q0.device)
            probs = selected_attn_rows(q0.index_select(1, local), k0, rows, scale=scale,
                                       row_chunk=step, k_tile=qv["k_tile"])  # [r, Hq, length] fp32
            if not all_heads:
                probs = probs.index_select(1, heads)
            qv["prob"][layer][rs:re_, :, :length] = probs.to("cpu", dtype=torch.float16)
            qv["rows_done"][layer][rs:re_] = True
            del probs

    def record_v2v(self, module, query, key, value, out, scaling):
        """Video-query rows of a prefill forward -> V2VAccumulator (no-op unless self.v2v is set)."""
        acc = self.v2v
        if acc is None or self.mode != "prefill":
            return
        layer = self.layer_of.get(id(module))
        if not acc.wants(layer):
            return
        attn_output = out[0] if isinstance(out, (tuple, list)) else out
        acc.record(layer, query, key, value, attn_output, scaling)

    def record_pre_rope(self, k):
        # k: [B, Hkv, S, D] new tokens, pre-RoPE
        if self.mode is None or not self.capture_pre_rope:
            return
        layer = self._pre_i
        self._pre_i += 1
        if 0 <= layer < self.n_layers:
            self.pre_rope_k[layer].append(k[0].detach().to("cpu", dtype=torch.float16))

    def pre_rope_cat(self, layer: int) -> torch.Tensor:
        chunks = self.pre_rope_k[layer]
        if not chunks:
            raise RuntimeError(f"no pre-RoPE K captured for layer {layer}")
        return torch.cat(chunks, dim=1)

    def install(self):
        for name in list(ALL_ATTENTION_FUNCTIONS.keys()):
            original = ALL_ATTENTION_FUNCTIONS[name]
            self._orig_attn[name] = original

            def forward(module, query, key, value, attention_mask, *args, _original=original, **kwargs):
                scaling = kwargs.get("scaling")
                if scaling is None and args:
                    # some interfaces pass dropout, scaling as positional
                    pass
                self.record_attn(module, query, key, scaling)
                out = _original(module, query, key, value, attention_mask, *args, **kwargs)
                self.record_qtfig2(module, query, key, out, scaling)
                self.record_qt_vdim(module, query, key, out, scaling)
                self.record_v2v(module, query, key, value, out, scaling)
                return out

            AttentionInterface.register(name, forward)
        self._wrap_rope("transformers.models.qwen2_vl.modeling_qwen2_vl")
        self._wrap_rope("transformers.models.qwen2_5_vl.modeling_qwen2_5_vl")

    def _wrap_rope(self, module_name: str):
        try:
            mod = __import__(module_name, fromlist=["apply_multimodal_rotary_pos_emb"])
        except ImportError:
            return
        orig = getattr(mod, "apply_multimodal_rotary_pos_emb", None)
        if orig is None or getattr(orig, "_attn_kv_wrapped", False):
            return

        hooks = self

        def wrapped(q, k, cos, sin, mrope_section, unsqueeze_dim=1, _orig=orig):
            hooks.record_pre_rope(k)
            return _orig(q, k, cos, sin, mrope_section, unsqueeze_dim)

        wrapped._attn_kv_wrapped = True
        wrapped._attn_kv_orig = orig
        mod.apply_multimodal_rotary_pos_emb = wrapped
        self._rope_wrapped.append((mod, orig))

    def uninstall(self):
        for name, fn in self._orig_attn.items():
            AttentionInterface.register(name, fn)
        for mod, orig in self._rope_wrapped:
            mod.apply_multimodal_rotary_pos_emb = orig
        self._rope_wrapped.clear()
        self._orig_attn.clear()


def _save_npz(path: str, tensors: dict) -> None:
    payload = {}
    for key, val in tensors.items():
        if val is None:
            continue
        if torch.is_tensor(val):
            payload[key] = val.detach().cpu().numpy()
        else:
            payload[key] = np.asarray(val)
    np.savez_compressed(path, **payload)


def _dir_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def build_messages(video_path: str, question_text: str, max_frames: int, total_pixels: int, max_pixels: int):
    video_ele = {"type": "video", "video": video_path, "max_frames": max_frames}
    if max_pixels:
        video_ele["max_pixels"] = max_pixels
    if total_pixels:
        video_ele["total_pixels"] = total_pixels
    return [{"role": "user", "content": [video_ele, {"type": "text", "text": question_text}]}]


def analyze_one_mode(
    ev,
    hooks: AttentionHooks,
    inputs,
    item: dict,
    out_dir: str,
    *,
    mode_name: str,
    q_chunk: int,
    k_tile: int,
    n_bins: int,
    n_samples: int,
    seed: int,
    save_frames: bool,
    jpeg_quality: int,
    messages,
    formatted_question: str,
) -> dict:
    model = ev.model
    input_ids = inputs["input_ids"]
    vid = model.config.video_token_id
    frames = int(inputs["video_grid_thw"][0, 0].item())
    merge = 2
    grid_rows = int(inputs["video_grid_thw"][0, 1].item() // merge)
    grid_cols = int(inputs["video_grid_thw"][0, 2].item() // merge)
    mask_idx = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
    system_size = int(input_ids[0, :mask_idx[0] - 1].shape[-1] + 1)
    inst_size = int(input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1)
    tokens_per_frame = int((input_ids == vid).sum() // frames)
    if tokens_per_frame != grid_rows * grid_cols:
        raise RuntimeError(f"tokens_per_frame {tokens_per_frame} != {grid_rows}*{grid_cols}")
    vis_tokens = frames * tokens_per_frame
    post = input_ids[:, mask_idx[-1] + 1:]
    n_q = int(post.shape[1])
    total_len = system_size + vis_tokens + n_q
    hooks.total_len = total_len
    hooks.reset()
    # After InfiniPot-V eviction the cache index is no longer the original token index,
    # so a running 256x256 map would be mis-binned. Keep last-token / question maps only.
    restore_attn2d = hooks.collect_attn2d
    if mode_name != "fullkv":
        hooks.collect_attn2d = False

    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = out_dir + ".partial"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    cfg = getattr(model.config, "text_config", model.config)
    n_layers = cfg.num_hidden_layers
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    scale = head_dim ** -0.5

    hooks.mode = "prefill"
    hooks.begin_forward()
    t0 = time.time()
    try:
        with torch.inference_mode():
            from transformers import DynamicCache
            pkv, pos_full = ev._block_wise_prefill(
                inputs, input_ids, DynamicCache(), system_size, inst_size,
                tokens_per_frame, input_ids.shape[1] - system_size - inst_size, frames,
            )
    finally:
        hooks.mode = None
    prefill_s = time.time() - t0
    cache_after_prefill = pkv.get_seq_length()

    pos = torch.arange(n_q, device=post.device).expand(1, -1)
    pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
    hooks.mode = "text"
    hooks.begin_forward()
    t1 = time.time()
    try:
        with torch.inference_mode():
            _ = model(post, past_key_values=pkv, position_ids=pos)
    finally:
        hooks.mode = None
    question_s = time.time() - t1
    cache_len = pkv.get_seq_length()
    rope_all = torch.cat([pos_full[:, :, :cache_after_prefill], pos], dim=2)

    # Attention from captured question Q and cache K
    t2 = time.time()
    last_rows, mean_rows, q_down, masses, ents, maps2d = [], [], [], [], [], []
    for layer_i, cache_layer in enumerate(pkv.layers):
        k_post = cache_layer.keys[0].to(dtype=torch.float16)  # [Hkv, L, D]
        q_text = hooks.text_q[layer_i]
        if q_text is None:
            raise RuntimeError(f"no question queries captured at layer {layer_i}")
        q_text = q_text.to(k_post.device, dtype=torch.float16)
        if q_text.shape[1] != n_q or k_post.shape[1] != cache_len:
            raise RuntimeError(
                f"layer {layer_i} shape: q {tuple(q_text.shape)} k {tuple(k_post.shape)} expected Q={n_q} L={cache_len}"
            )
        attn_q = chunked_attn_weights(q_text, k_post, scale=scale, q_chunk=min(q_chunk, n_q), k_tile=k_tile)
        last = attn_q[:, -1, :]
        mean = attn_q.mean(dim=1)
        last_rows.append(last.cpu().half())
        mean_rows.append(mean.cpu().half())
        q_down.append(block_downsample_keys(attn_q, n_bins).cpu().half())
        # segment stats on last token and on the mean row
        del attn_q
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # If compression shortened the cache, input_ids[:cache_len] cuts the vision span mid-frame
    # (job 123124: e.g. 6035 vision ids vs 130 per frame), so token_metadata must not run on it.
    # Use the compressed cache layout [system | kept vision | question] instead.
    compressed = cache_len != total_len
    if compressed:
        tokens = compressed_token_metadata(system_size, cache_after_prefill, cache_len, rope_all)
    else:
        tokens = token_metadata(input_ids, vid, system_size, grid_rows, grid_cols, rope_all, cache_len)
    typ_for_mass = tokens["type"]

    for last, mean in zip(last_rows, mean_rows):
        st_last = segment_mass_and_entropy(last.float(), typ_for_mass)
        st_mean = segment_mass_and_entropy(mean.float(), typ_for_mass)
        masses.append(torch.stack([st_last["mass_system_vision_text"], st_mean["mass_system_vision_text"]], dim=0))
        ents.append(torch.stack([st_last["entropy"], st_mean["entropy"]], dim=0))

    if hooks.collect_attn2d and hooks.attn2d_sum is not None:
        attn2d = finalize_block_map(hooks.attn2d_sum, hooks.attn2d_count)
    else:
        attn2d = None
    hooks.collect_attn2d = restore_attn2d
    attn_s = time.time() - t2

    # K/V distributions (CPU)
    t3 = time.time()
    dist_payload = {"quantile_levels": torch.tensor(QUANTILES, dtype=torch.float32)}
    for layer_i, cache_layer in enumerate(pkv.layers):
        k_post = cache_layer.keys[0].detach().to("cpu", dtype=torch.float16)
        v = cache_layer.values[0].detach().to("cpu", dtype=torch.float16)
        k_pre = hooks.pre_rope_cat(layer_i)
        if k_pre.shape[1] != cache_len:
            # pre-RoPE is concatenated over forwards; should match. If not, still save and record.
            pass
        for name, tensor in (("k_post", k_post), ("k_pre", k_pre), ("v", v)):
            stats = kv_distribution(tensor, n_samples=n_samples, seed=seed + layer_i)
            for key, val in stats.items():
                if key == "quantile_levels":
                    continue
                dist_payload[f"L{layer_i:02d}_{name}_{key}"] = val
    dist_s = time.time() - t3

    frame_info = None
    if save_frames and messages is not None:
        try:
            frame_info = save_input_frames(messages, os.path.join(tmp_dir, "frames"), quality=jpeg_quality)
        except Exception as exc:  # noqa: BLE001 — record and keep the rest of the dump
            frame_info = {"error": f"{type(exc).__name__}: {exc}"}

    if formatted_question:
        with open(os.path.join(tmp_dir, "question.txt"), "w", encoding="utf-8") as f:
            f.write(formatted_question.rstrip() + "\n")
    subtitle_name = copy_subtitle(item, os.path.join(tmp_dir, "subtitle.srt"))

    _save_npz(os.path.join(tmp_dir, "tokens.npz"), {**tokens, "input_ids": input_ids[0, : min(input_ids.shape[1], total_len)].cpu()})
    attn_payload = {
        "last": torch.stack(last_rows, dim=0),          # [layers, Hq, L]
        "query_mean": torch.stack(mean_rows, dim=0),    # [layers, Hq, L]
        "query_binned": torch.stack(q_down, dim=0),     # [layers, Hq, Q, bins]
        "mass_last_mean": torch.stack(masses, dim=0),   # [layers, 2, Hq, 3]
        "entropy_last_mean": torch.stack(ents, dim=0),  # [layers, 2, Hq]
    }
    if attn2d is not None:
        attn_payload["map2d"] = attn2d.half()
    _save_npz(os.path.join(tmp_dir, "attn.npz"), attn_payload)
    _save_npz(os.path.join(tmp_dir, "kv_dist.npz"), dist_payload)

    if compressed:
        bounds = segment_bounds(system_size, cache_after_prefill - system_size, cache_len - cache_after_prefill)
    else:
        bounds = segment_bounds(system_size, vis_tokens, n_q)
    meta = {
        "mode": mode_name,
        "video": item.get("video"),
        "video_name": item.get("video_name") or os.path.basename(item.get("video") or ""),
        "dataset": item.get("dataset"),
        "task_type": item.get("task_type"),
        "duration": item.get("duration"),
        "question": item.get("questions"),
        "question_id": item.get("question_id"),
        "question_index": item.get("question_index"),
        "n_questions_for_video": item.get("n_questions_for_video"),
        "choices": item.get("choices"),
        "answer": item.get("answer"),
        "subtitle_src": item.get("subtitle"),
        "subtitle_saved": subtitle_name,
        "formatted_question": formatted_question,
        "frames_sampled": frames,
        "tokens_per_frame": tokens_per_frame,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "system_tokens": system_size,
        "vision_tokens": vis_tokens,
        "vision_tokens_kept": cache_after_prefill - system_size,
        "question_tokens": n_q,
        "cache_len": cache_len,
        "cache_after_prefill": cache_after_prefill,
        "compressed": compressed,
        "total_len_uncompressed": total_len,
        "segment_bounds": bounds,
        "layers": n_layers,
        "query_heads": n_q_heads,
        "kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "gqa_group": n_q_heads // n_kv_heads,
        "attn_bins": n_bins,
        "frames": frame_info,
        "video_grid_thw": inputs["video_grid_thw"][0].tolist(),
        "timings_s": {"prefill": prefill_s, "question_forward": question_s, "attention": attn_s, "kv_dist": dist_s},
        "pre_rope_k_len": [int(hooks.pre_rope_cat(i).shape[1]) for i in range(n_layers)],
    }
    with open(os.path.join(tmp_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    # Atomic replace of a finished directory
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp_dir, out_dir)
    meta["output_bytes"] = _dir_size(out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"output_bytes": meta["output_bytes"], "timings_s": meta["timings_s"],
                   "cache_len": cache_len, "compressed": compressed,
                   "frames_sampled": frames, "mode": mode_name}, f, indent=2)
    # Free GPU cache before a second mode
    del pkv, last_rows, mean_rows, q_down
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def _save_npz_atomic(path: str, payload: dict) -> int:
    """np.savez_compressed to path via a temp name in the same folder; returns the file size."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **{k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
                                  for k, v in payload.items()})
    os.replace(tmp, path)
    return os.path.getsize(path)


def analyze_qtfig2(
    ev,
    hooks: AttentionHooks,
    inputs,
    item: dict,
    out_dir: str,
    *,
    layers: list[int],
    extra_ranges: list[tuple[int, int]],
    row_chunk: int,
    k_tile: int,
    formatted_question: str,
    pv_rel_tol: float = 0.05,
) -> dict:
    """Quantizable Transformers Figure 2 style dump on the Full-KV cache.

    For each layer in `layers` writes qtfig2_L{layer}.npz with
      v          [N, Hkv, D] fp16   cache V (no RoPE on V)
      attn_out   [N, Hq, D]  fp16   per-head attention output P·V before o_proj, every query token
      prob       [R, Hq, N]  fp16   softmax rows of the selected queries (0 after the query position)
      query_pos  [R] int64, query_kind [R] uint8 (1 system, 2 frame centre, 4 question, 8 extra; OR'd),
      query_frame [R] int32 (-1 if not vision), token_type [N] int8, token_frame [N] int32
    plus qtfig2_meta.json (layout, selected rows, P·V reconstruction check, sizes, timings).
    Nothing is deleted; each file is written under a temp name and renamed.
    """
    model = ev.model
    input_ids = inputs["input_ids"]
    vid = model.config.video_token_id
    frames = int(inputs["video_grid_thw"][0, 0].item())
    merge = 2
    grid_rows = int(inputs["video_grid_thw"][0, 1].item() // merge)
    grid_cols = int(inputs["video_grid_thw"][0, 2].item() // merge)
    mask_idx = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
    system_size = int(input_ids[0, :mask_idx[0] - 1].shape[-1] + 1)
    inst_size = int(input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1)
    tokens_per_frame = int((input_ids == vid).sum() // frames)
    if tokens_per_frame != grid_rows * grid_cols:
        raise RuntimeError(f"tokens_per_frame {tokens_per_frame} != {grid_rows}*{grid_cols}")
    vis_tokens = frames * tokens_per_frame
    post = input_ids[:, mask_idx[-1] + 1:]
    n_q = int(post.shape[1])
    total_len = system_size + vis_tokens + n_q

    cfg = getattr(model.config, "text_config", model.config)
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // cfg.num_attention_heads

    sel = qtfig2_query_positions(system_size, frames, grid_rows, grid_cols, n_q, extra_ranges)
    if int(sel["total_len"]) != total_len:
        raise RuntimeError(f"layout mismatch {int(sel['total_len'])} != {total_len}")
    n_rows = int(sel["query_pos"].numel())
    print(f"qtfig2: N={total_len} rows={n_rows} layers={layers} system={system_size} frames={frames} "
          f"grid={grid_rows}x{grid_cols} question={n_q} extra={extra_ranges}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    restore_attn2d = hooks.collect_attn2d
    hooks.collect_attn2d = False  # the O(N^2) running map is not needed here and dominated 1116 prefill time
    hooks.total_len = total_len
    hooks.reset()
    restore_pre_rope = hooks.capture_pre_rope
    hooks.capture_pre_rope = False  # pre-RoPE K is not used here (saves ~1.3 GB host RAM)
    hooks.setup_qtfig2(layers, sel["query_pos"], total_len, n_q_heads, head_dim, row_chunk=row_chunk, k_tile=k_tile)

    hooks.mode = "prefill"
    hooks.begin_forward()
    t0 = time.time()
    try:
        with torch.inference_mode():
            from transformers import DynamicCache
            pkv, pos_full = ev._block_wise_prefill(
                inputs, input_ids, DynamicCache(), system_size, inst_size,
                tokens_per_frame, input_ids.shape[1] - system_size - inst_size, frames,
            )
    finally:
        hooks.mode = None
    prefill_s = time.time() - t0
    cache_after_prefill = pkv.get_seq_length()
    if cache_after_prefill != system_size + vis_tokens:
        raise RuntimeError(f"cache after prefill {cache_after_prefill} != {system_size + vis_tokens}: not a Full-KV cache")

    pos = torch.arange(n_q, device=post.device).expand(1, -1)
    pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
    hooks.mode = "text"
    hooks.begin_forward()
    t1 = time.time()
    try:
        with torch.inference_mode():
            _ = model(post, past_key_values=pkv, position_ids=pos)
    finally:
        hooks.mode = None
    question_s = time.time() - t1
    cache_len = pkv.get_seq_length()
    if cache_len != total_len:
        raise RuntimeError(f"cache_len {cache_len} != {total_len}")

    tokens = token_metadata(input_ids, vid, system_size, grid_rows, grid_cols, None, cache_len)
    qt = hooks.qt
    # Rows for the P·V reconstruction check: first / middle / last row of each kind, plus the last row
    check_idx = qtfig2_check_rows(sel["query_kind"])
    files, checks = {}, {}
    t2 = time.time()
    for layer in qt["layers"]:
        if not bool(qt["filled"][layer].all()):
            raise RuntimeError(f"layer {layer}: attention output missing for {int((~qt['filled'][layer]).sum())} tokens")
        if not bool(qt["rows_done"][layer].all()):
            raise RuntimeError(f"layer {layer}: {int((~qt['rows_done'][layer]).sum())} probability rows not computed")
        v_dev = pkv.layers[layer].values[0]  # [Hkv, N, D]
        v16 = v_dev.detach().to(dtype=torch.float16)  # the stored dtype, so the check covers the saved arrays
        prob_chk = qt["prob"][layer][check_idx].to(v_dev.device)
        recon = attn_output_from_probs(prob_chk, v16)  # [r, Hq, D]
        stored = qt["out"][layer][qt["pos"][check_idx]].to(v_dev.device).float()
        diff = (recon - stored)
        row_sums = qt["prob"][layer][check_idx].float().sum(-1)
        rel = float(diff.norm() / stored.norm().clamp_min(1e-12))
        checks[layer] = {
            "rows": [int(qt["pos"][i]) for i in check_idx],
            "max_abs_err": float(diff.abs().max()),
            "rel_l2_err": rel,
            "rel_tol": pv_rel_tol,
            "prob_row_sum_min": float(row_sums.min()),
            "prob_row_sum_max": float(row_sums.max()),
        }
        del prob_chk, recon, stored, diff
        finite = all(bool(torch.isfinite(t).all()) for t in (qt["out"][layer], v16)) and \
            bool(torch.isfinite(qt["prob"][layer][check_idx]).all())
        if not finite or not rel <= pv_rel_tol or abs(checks[layer]["prob_row_sum_min"] - 1) > 0.02 \
                or abs(checks[layer]["prob_row_sum_max"] - 1) > 0.02:
            raise RuntimeError(f"qtfig2 layer {layer}: P·V check failed (finite={finite}) {checks[layer]}; nothing saved "
                               "for this layer and no qtfig2_meta.json written")
        payload = {
            "v": v16.permute(1, 0, 2).to("cpu").contiguous(),
            "attn_out": qt["out"][layer],
            "prob": qt["prob"][layer],
            "query_pos": qt["pos"],
            "query_kind": sel["query_kind"],
            "query_frame": sel["query_frame"],
            "token_type": tokens["type"],
            "token_frame": tokens["frame"],
            "layer": torch.tensor(layer),
            "gqa_group": torch.tensor(n_q_heads // n_kv_heads),
        }
        path = os.path.join(out_dir, f"qtfig2_L{layer}.npz")
        files[f"qtfig2_L{layer}.npz"] = _save_npz_atomic(path, payload)
        print(f"qtfig2: wrote {path} ({files[f'qtfig2_L{layer}.npz']} bytes) check={checks[layer]}", flush=True)
        # free host memory before the next layer
        qt["out"][layer] = None
        qt["prob"][layer] = None
        del payload, v16
    save_s = time.time() - t2

    meta = {
        "kind": "qtfig2 (Quantizable Transformers Figure 2: attention probs / V / P·V)",
        "video": item.get("video"),
        "dataset": item.get("dataset"),
        "question_id": item.get("question_id"),
        "question": item.get("questions"),
        "formatted_question": formatted_question,
        "layers": qt["layers"],
        "frames_sampled": frames,
        "tokens_per_frame": tokens_per_frame,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "frame_centre_offset": (grid_rows // 2) * grid_cols + grid_cols // 2,
        "system_tokens": system_size,
        "vision_tokens": vis_tokens,
        "question_tokens": n_q,
        "cache_len": cache_len,
        "segment_bounds": segment_bounds(system_size, vis_tokens, n_q),
        "query_heads": n_q_heads,
        "kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "gqa": "query head h uses KV head h // (query_heads // kv_heads)",
        "extra_ranges_inclusive": extra_ranges,
        "n_rows": n_rows,
        "n_rows_by_kind": {name: int(((sel["query_kind"] & bit) > 0).sum()) for name, bit in
                           (("system", 1), ("frame_centre", 2), ("question", 4), ("extra", 8))},
        "prob_layout": "prob[r, h, k] = softmax over keys 0..query_pos[r] (fp16, zeros after query_pos[r])",
        "attn_out_layout": "attn_out[n, h, :] = sum_k P[n, h, k] V[k, h // gqa_group, :] (FlashAttention-2 output, bf16 -> fp16)",
        "pv_check": {str(k): v for k, v in checks.items()},
        "files_bytes": files,
        "timings_s": {"prefill": prefill_s, "question_forward": question_s, "save": save_s},
        "video_grid_thw": inputs["video_grid_thw"][0].tolist(),
        "repo": git_state(ROOT),
        "config": {"layers": qt["layers"], "extra_ranges_inclusive": [list(r) for r in extra_ranges]},
    }
    meta_tmp = os.path.join(out_dir, "qtfig2_meta.json.tmp")
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    os.replace(meta_tmp, os.path.join(out_dir, "qtfig2_meta.json"))
    hooks.qt = None
    hooks.collect_attn2d = restore_attn2d
    hooks.capture_pre_rope = restore_pre_rope
    del pkv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


QT_VDIM_META = "meta.json"
QT_VDIM_KIND = "qt_vdim (question-token attention probs / V of one KV head / per-head output, all layers)"


def qt_vdim_file_names(n_layers: int) -> list[str]:
    return [f"qt_prob_L{layer:02d}.npz" for layer in range(n_layers)] + ["qt_vdim.npz"]


def analyze_qt_vdim(
    ev,
    hooks: AttentionHooks,
    inputs,
    item: dict,
    out_dir: str,
    *,
    head: int,
    prob_heads: list[int] | None,
    row_chunk: int,
    k_tile: int,
    formatted_question: str,
    rel_tol: float = 0.05,
) -> dict:
    """Question-token attention dump on the Full-KV cache, every layer.

    Writes, for each layer l, qt_prob_L{l:02d}.npz with
      prob        [Q, Hp, N] fp16  causal softmax rows of the Q question tokens (Hp = prob_heads)
    and qt_vdim.npz with
      v           [L, N, D] fp16   cache V of KV head head // gqa_group (no RoPE on V)
      attn_out    [L, Q, D] fp16   attention output of query head `head` before o_proj (FA-2, bf16 -> fp16)
      attn_out_all_heads [L, Q, Hq, D] fp16  same for every query head
      query_pos [Q], prob_heads [Hp], token_type [N], token_frame [N]
    plus meta.json (question_start, token counts, head, shapes, dtypes, checks, commit).
    Before anything is saved, every layer is checked: attn_out == prob[:, head] @ v
    (relative L2 <= rel_tol, rows sum to 1); with all heads stored, every head is checked
    against the full cache V as well. A failed check raises and writes nothing.
    """
    model = ev.model
    input_ids = inputs["input_ids"]
    vid = model.config.video_token_id
    frames = int(inputs["video_grid_thw"][0, 0].item())
    merge = 2
    grid_rows = int(inputs["video_grid_thw"][0, 1].item() // merge)
    grid_cols = int(inputs["video_grid_thw"][0, 2].item() // merge)
    mask_idx = (input_ids[0] == vid).nonzero(as_tuple=True)[0]
    system_size = int(input_ids[0, :mask_idx[0] - 1].shape[-1] + 1)
    inst_size = int(input_ids[0, mask_idx[-1] + 2:].shape[-1] + 1)
    tokens_per_frame = int((input_ids == vid).sum() // frames)
    if tokens_per_frame != grid_rows * grid_cols:
        raise RuntimeError(f"tokens_per_frame {tokens_per_frame} != {grid_rows}*{grid_cols}")
    vis_tokens = frames * tokens_per_frame
    post = input_ids[:, mask_idx[-1] + 1:]
    n_q = int(post.shape[1])
    total_len = system_size + vis_tokens + n_q
    bounds = segment_bounds(system_size, vis_tokens, n_q)
    q_start = bounds["question_start"]

    cfg = getattr(model.config, "text_config", model.config)
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    n_layers = hooks.n_layers
    group = n_q_heads // n_kv_heads
    if not 0 <= head < n_q_heads:
        raise ValueError(f"head {head} outside 0..{n_q_heads - 1}")
    kv_head = head // group
    heads = list(range(n_q_heads)) if prob_heads is None else sorted({int(h) for h in prob_heads})
    if head not in heads:
        raise ValueError(f"prob_heads {heads} must include head {head} for the o = P·V check")
    head_idx = heads.index(head)
    query_pos = torch.arange(q_start, total_len, dtype=torch.int64)
    raw = qt_vdim_raw_bytes(n_layers, len(heads), n_q, total_len, head_dim, n_q_heads)
    print(f"qt_vdim: N={total_len} question_start={q_start} Q={n_q} layers={n_layers} head={head} kv_head={kv_head} "
          f"prob_heads={len(heads)} raw_bytes={raw}", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    restore_attn2d = hooks.collect_attn2d
    hooks.collect_attn2d = False
    hooks.total_len = total_len
    hooks.reset()
    restore_pre_rope = hooks.capture_pre_rope
    hooks.capture_pre_rope = False
    hooks.setup_qt_vdim(query_pos, total_len, n_q_heads, head_dim, heads, row_chunk=row_chunk, k_tile=k_tile)

    hooks.mode = "prefill"
    hooks.begin_forward()
    t0 = time.time()
    try:
        with torch.inference_mode():
            from transformers import DynamicCache
            pkv, pos_full = ev._block_wise_prefill(
                inputs, input_ids, DynamicCache(), system_size, inst_size,
                tokens_per_frame, input_ids.shape[1] - system_size - inst_size, frames,
            )
    finally:
        hooks.mode = None
    prefill_s = time.time() - t0
    cache_after_prefill = pkv.get_seq_length()
    if cache_after_prefill != q_start:
        raise RuntimeError(f"cache after prefill {cache_after_prefill} != question_start {q_start}: not a Full-KV cache")

    pos = torch.arange(n_q, device=post.device).expand(1, -1)
    pos = (pos + pos_full[0, 0, -1] + 1).unsqueeze(0).expand(3, -1, -1)
    hooks.mode = "text"
    hooks.begin_forward()
    t1 = time.time()
    try:
        with torch.inference_mode():
            _ = model(post, past_key_values=pkv, position_ids=pos)
    finally:
        hooks.mode = None
    question_s = time.time() - t1
    cache_len = pkv.get_seq_length()
    if cache_len != total_len:
        raise RuntimeError(f"cache_len {cache_len} != {total_len}")

    qv = hooks.qv
    # Check every layer before writing anything
    t2 = time.time()
    v_head = torch.empty(n_layers, total_len, head_dim, dtype=torch.float16)
    checks: dict[str, dict] = {}
    for layer in range(n_layers):
        if not bool(qv["rows_done"][layer].all()):
            raise RuntimeError(f"qt_vdim layer {layer}: {int((~qv['rows_done'][layer]).sum())} question rows missing")
        v_dev = pkv.layers[layer].values[0].detach().to(dtype=torch.float16)  # [Hkv, N, D], the stored dtype
        if tuple(v_dev.shape) != (n_kv_heads, total_len, head_dim):
            raise RuntimeError(f"qt_vdim layer {layer}: cache V shape {tuple(v_dev.shape)}")
        v_head[layer] = v_dev[kv_head].to("cpu")
        prob_h = qv["prob"][layer][:, head_idx].to(v_dev.device)
        chk = check_head_output(prob_h, v_dev[kv_head], qv["out"][layer][:, head].to(v_dev.device), rel_tol=rel_tol)
        entry = {"head": chk}
        if len(heads) == n_q_heads:
            prob_all = qv["prob"][layer].to(v_dev.device)
            recon = attn_output_from_probs(prob_all, v_dev)  # [Q, Hq, D]
            stored = qv["out"][layer].to(v_dev.device).float()
            rel_h = ((recon - stored).norm(dim=(0, 2)) / stored.norm(dim=(0, 2)).clamp_min(1e-12)).cpu()
            sums = prob_all.float().sum(-1)
            entry["all_heads"] = {"rel_l2_err_max": float(rel_h.max()), "worst_head": int(rel_h.argmax()),
                                  "prob_row_sum_min": float(sums.min()), "prob_row_sum_max": float(sums.max())}
            assert float(rel_h.max()) <= rel_tol and abs(float(sums.min()) - 1) <= 0.02 \
                and abs(float(sums.max()) - 1) <= 0.02, f"qt_vdim layer {layer}: all-head P·V check failed {entry}"
            del prob_all, recon, stored, sums
        checks[str(layer)] = entry
        del v_dev, prob_h
    check_s = time.time() - t2
    print(f"qt_vdim: all {n_layers} layers pass o == P·V (tol {rel_tol}); "
          f"worst head-{head} rel_l2={max(c['head']['rel_l2_err'] for c in checks.values()):.3e}", flush=True)

    tokens = token_metadata(input_ids, vid, system_size, grid_rows, grid_cols, None, cache_len)
    files: dict[str, int] = {}
    t3 = time.time()
    for layer in range(n_layers):
        name = f"qt_prob_L{layer:02d}.npz"
        files[name] = _save_npz_atomic(os.path.join(out_dir, name), {
            "prob": qv["prob"][layer],
            "query_pos": query_pos,
            "prob_heads": torch.tensor(heads),
            "layer": torch.tensor(layer),
        })
        qv["prob"][layer] = None  # free host memory as we go
        print(f"qt_vdim: wrote {name} ({files[name]} bytes)", flush=True)
    out_all = torch.stack(qv["out"])  # [L, Q, Hq, D]
    files["qt_vdim.npz"] = _save_npz_atomic(os.path.join(out_dir, "qt_vdim.npz"), {
        "v": v_head,
        "attn_out": out_all[:, :, head].contiguous(),
        "attn_out_all_heads": out_all,
        "query_pos": query_pos,
        "prob_heads": torch.tensor(heads),
        "token_type": tokens["type"],
        "token_frame": tokens["frame"],
        "head": torch.tensor(head),
        "kv_head": torch.tensor(kv_head),
    })
    save_s = time.time() - t3

    meta = {
        "kind": QT_VDIM_KIND,
        "video": item.get("video"),
        "dataset": item.get("dataset"),
        "question_id": item.get("question_id"),
        "question": item.get("questions"),
        "formatted_question": formatted_question,
        "frames_sampled": frames,
        "tokens_per_frame": tokens_per_frame,
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "system_tokens": system_size,
        "vision_tokens": vis_tokens,
        "question_tokens": n_q,
        "question_start": q_start,
        "question_end": total_len,
        "cache_len": cache_len,
        "segment_bounds": bounds,
        "layers": n_layers,
        "query_heads": n_q_heads,
        "kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "gqa_group": group,
        "head": head,
        "kv_head": kv_head,
        "gqa": "query head h uses KV head h // gqa_group",
        "prob_heads": heads,
        "prob_heads_all": len(heads) == n_q_heads,
        "arrays": {
            "qt_prob_LXX.npz:prob": {"shape": [n_q, len(heads), total_len], "dtype": "float16",
                                     "layout": "prob[i, j, k] = softmax_k(q_i k_k / sqrt(D)) of question token i "
                                               "(position question_start + i), head prob_heads[j]; causal, zeros "
                                               "after the query position; recomputed in fp32 from the hooked "
                                               "post-RoPE Q/K, stored fp16"},
            "qt_vdim.npz:v": {"shape": [n_layers, total_len, head_dim], "dtype": "float16",
                              "layout": f"v[l, k] = cache V of KV head {kv_head} (bf16 -> fp16, no RoPE)"},
            "qt_vdim.npz:attn_out": {"shape": [n_layers, n_q, head_dim], "dtype": "float16",
                                     "layout": f"o[l, i] = sum_k prob[i, head {head}, k] v[l, k], captured "
                                               "from the attention interface before o_proj (bf16 -> fp16)"},
            "qt_vdim.npz:attn_out_all_heads": {"shape": [n_layers, n_q, n_q_heads, head_dim], "dtype": "float16"},
            "qt_vdim.npz:query_pos": {"shape": [n_q], "dtype": "int64"},
            "qt_vdim.npz:token_type": {"shape": [total_len], "dtype": "int8", "values": "0 system, 1 vision, 2 text"},
            "qt_vdim.npz:token_frame": {"shape": [total_len], "dtype": "int32"},
        },
        "raw_bytes": raw,
        "pv_check": checks,
        "files_bytes": files,
        "timings_s": {"prefill": prefill_s, "question_forward": question_s, "check": check_s, "save": save_s},
        "video_grid_thw": inputs["video_grid_thw"][0].tolist(),
        "repo": git_state(ROOT),
        "config": {"head": head, "prob_heads": heads, "rel_tol": rel_tol},
    }
    meta_tmp = os.path.join(out_dir, QT_VDIM_META + ".tmp")
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    os.replace(meta_tmp, os.path.join(out_dir, QT_VDIM_META))
    hooks.qv = None
    hooks.collect_attn2d = restore_attn2d
    hooks.capture_pre_rope = restore_pre_rope
    del pkv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def block_downsample_keys(attn: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Mean-pool the key axis of [Hq, Q, L] into n_bins (last bin may be shorter)."""
    hq, n_q, length = attn.shape
    if length <= n_bins:
        pad = attn.new_zeros(hq, n_q, n_bins - length)
        return torch.cat([attn, pad], dim=-1)
    # unfold-style bins of equal width (last shorter)
    edges = torch.linspace(0, length, n_bins + 1, device=attn.device)
    starts = edges[:-1].floor().long()
    ends = edges[1:].ceil().long().clamp(max=length)
    ends = torch.maximum(ends, starts + 1)
    out = attn.new_empty(hq, n_q, n_bins)
    for i in range(n_bins):
        out[:, :, i] = attn[:, :, starts[i]:ends[i]].mean(dim=-1)
    return out


def apply_mode_settings(ev, mode: str, block_size: int, compress_frames: int, tar_ratio: float, query_ratio: float):
    if mode == "fullkv":
        ev.compression_method = "none"
        ev.block_size = block_size
        ev.compress_frame_num = 0
        ev.adaptive_pooling = False
        return
    if mode == "infinipot-v":
        ev.compression_method = "infinipot-v"
        ev.block_size = block_size
        ev.compress_frame_num = compress_frames
        ev.tar_ratio = tar_ratio
        ev.query_ratio = query_ratio
        ev.adaptive_pooling = False
        return
    raise ValueError(f"unknown mode {mode}")


def main():
    from vkv.qwen_inference_ovu import OfflineVideoEval

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", default=DEFAULT_OUT, help="Root output directory under /data/dlehddnjs245")
    ap.add_argument("--slot", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--modes", default="fullkv,infinipot-v", help="Comma-separated: fullkv and/or infinipot-v")
    ap.add_argument("--max_frames", type=int, default=DEFAULT_MAX_FRAMES)
    ap.add_argument("--video_total_pixels", type=int, default=DEFAULT_TOTAL_PIXELS)
    ap.add_argument("--video_max_pixels", type=int, default=0)
    ap.add_argument("--fullkv_block_size", type=int, default=32, help="Prefill chunk only; no eviction")
    ap.add_argument("--ipv_block_size", type=int, default=46, help="6K InfiniPot-V BLOCK")
    ap.add_argument("--ipv_compress_frames", type=int, default=34, help="6K InfiniPot-V COMPRESS")
    ap.add_argument("--tar_ratio", type=float, default=0.5)
    ap.add_argument("--query_ratio", type=float, default=0.125)
    ap.add_argument("--attn_bins", type=int, default=256)
    ap.add_argument("--q_chunk", type=int, default=64)
    ap.add_argument("--k_tile", type=int, default=4096)
    ap.add_argument("--kv_samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_attn2d", action="store_true", help="Skip the full-sequence 256x256 running map")
    ap.add_argument("--no_frames", action="store_true")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--qtfig2_layers", default="",
                    help="Comma-separated layers (e.g. 2,16,26). Runs only the Figure-2 style dump "
                         "(qtfig2_L<layer>.npz) on Full KV and skips the other outputs")
    ap.add_argument("--qtfig2_extra_ranges", default="",
                    help="Extra query positions, inclusive ranges (e.g. 5274-5860)")
    ap.add_argument("--qtfig2_row_chunk", type=int, default=16, help="Probability rows per GPU softmax tile")
    ap.add_argument("--qt_vdim", action="store_true",
                    help="Runs only the question-token dump on Full KV: probs of every question token on all "
                         "layers (qt_prob_LXX.npz), V of the --qt_vdim_head KV head and per-head outputs "
                         "(qt_vdim.npz), meta.json")
    ap.add_argument("--qt_vdim_head", type=int, default=14, help="Query head whose V / output are saved")
    ap.add_argument("--qt_vdim_prob_heads", default="all",
                    help="'all' or comma-separated query heads to keep in prob (must include --qt_vdim_head)")
    ap.add_argument("--qt_vdim_rel_tol", type=float, default=0.05, help="Relative L2 tolerance for o == P·V")
    args = ap.parse_args()
    if not os.path.realpath(args.out).startswith("/data/dlehddnjs245/"):
        ap.error("--out must resolve to a path under /data/dlehddnjs245/")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - {"fullkv", "infinipot-v"}
    if unknown:
        ap.error(f"unknown modes {sorted(unknown)}")

    qt_layers = [int(x) for x in args.qtfig2_layers.split(",") if x.strip()]
    qt_extra = parse_index_ranges(args.qtfig2_extra_ranges)
    if qt_extra and not qt_layers:
        ap.error("--qtfig2_extra_ranges needs --qtfig2_layers")
    if qt_layers and modes != ["fullkv"]:
        ap.error("--qtfig2_layers runs on Full KV only; pass --modes fullkv")
    if args.qtfig2_row_chunk < 1:
        ap.error("--qtfig2_row_chunk must be >= 1")
    qv_prob_heads = None
    if args.qt_vdim:
        if qt_layers:
            ap.error("--qt_vdim and --qtfig2_layers are separate dumps; pass one")
        if modes != ["fullkv"]:
            ap.error("--qt_vdim runs on Full KV only; pass --modes fullkv")
        if args.qt_vdim_prob_heads.strip().lower() != "all":
            qv_prob_heads = sorted({int(x) for x in args.qt_vdim_prob_heads.split(",") if x.strip()})
            if args.qt_vdim_head not in qv_prob_heads:
                ap.error("--qt_vdim_prob_heads must include --qt_vdim_head")
        if not 0 < args.qt_vdim_rel_tol < 1:
            ap.error("--qt_vdim_rel_tol must be in (0, 1)")

    manifest = load_manifest(args.manifest)
    if args.slot < 0 or args.slot >= len(manifest):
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
        tar_ratio=args.tar_ratio,
        query_ratio=args.query_ratio,
    )
    item = resolve_item(ev, entry)
    item["dataset"] = entry["dataset"]
    formatted = format_question(item, entry["dataset"])
    messages = build_messages(item["video"], formatted, args.max_frames, args.video_total_pixels, args.video_max_pixels)
    inputs = ev.prepare_video_input(item["video"], formatted, is_first_sample=True)

    hooks = AttentionHooks(ev.model, n_bins=args.attn_bins, collect_attn2d=not args.no_attn2d,
                           q_chunk=min(args.q_chunk, 32), k_tile=args.k_tile)
    hooks.install()
    try:
        slot_dir = os.path.join(args.out, f"slot{args.slot:02d}_{entry['dataset']}")
        os.makedirs(args.out, exist_ok=True)
        run_path = os.path.join(args.out, "run.json")
        run_meta = {
            "args": {k: (v if not isinstance(v, str) or k != "model_path" else os.path.basename(v.rstrip("/")))
                     for k, v in vars(args).items()},
            "repo": git_state(ROOT),
            "slot": args.slot,
            "manifest_entry": entry,
            "settings": {
                "max_frames": args.max_frames,
                "video_total_pixels": args.video_total_pixels,
                "video_max_pixels": args.video_max_pixels,
                "pooling": False,
                "low_mem_prefill": "on",
                "kv_bits": 16,
                "fullkv_block_size": args.fullkv_block_size,
                "infinipot_v": {"block_size": args.ipv_block_size, "compress_frames": args.ipv_compress_frames,
                                "tar_ratio": args.tar_ratio, "query_ratio": args.query_ratio, "pooling": False},
            },
        }
        # One run.json per root; array tasks append a slot file so they do not clobber each other
        with open(os.path.join(args.out, f"run_slot{args.slot:02d}.json"), "w") as f:
            json.dump(run_meta, f, indent=2)
        if not os.path.exists(run_path):
            with open(run_path, "w") as f:
                json.dump({"repo": run_meta["repo"], "settings": run_meta["settings"], "manifest": manifest}, f, indent=2)

        results = []
        for mode in modes:
            if mode == "fullkv":
                apply_mode_settings(ev, mode, args.fullkv_block_size, 0, args.tar_ratio, args.query_ratio)
                mode_dir = os.path.join(slot_dir, "fullkv")
            else:
                apply_mode_settings(ev, mode, args.ipv_block_size, args.ipv_compress_frames, args.tar_ratio, args.query_ratio)
                mode_dir = os.path.join(slot_dir, "infinipot_v")
            if args.qt_vdim:
                done_marker = os.path.join(mode_dir, QT_VDIM_META)
                want_files = qt_vdim_file_names(len(ev.model.model.language_model.layers))
                want_cfg = {"head": args.qt_vdim_head, "rel_tol": args.qt_vdim_rel_tol}
                if os.path.isfile(done_marker):
                    with open(done_marker) as f:
                        done = json.load(f)
                    cfg_done = done.get("config", {})
                    same = (done.get("kind") == QT_VDIM_KIND
                            and all(cfg_done.get(k) == v for k, v in want_cfg.items())
                            and (qv_prob_heads is None) == bool(done.get("prob_heads_all"))
                            and (qv_prob_heads is None or cfg_done.get("prob_heads") == qv_prob_heads)
                            and all(os.path.isfile(os.path.join(mode_dir, n)) for n in want_files))
                    if not same:
                        raise RuntimeError(f"{done_marker} exists with another config {cfg_done} or missing files; "
                                           "use a new --out instead of overwriting")
                    print(f"slot {args.slot} qt_vdim already saved at {mode_dir}", flush=True)
                    results.append({"mode": mode, "qt_vdim": True, "skipped": True, "dir": mode_dir})
                    continue
                stale = [n for n in want_files if os.path.exists(os.path.join(mode_dir, n))]
                if stale:
                    raise RuntimeError(f"partial qt_vdim files {stale[:3]}... in {mode_dir} without {QT_VDIM_META}; "
                                       "use a new --out instead of overwriting")
                print(f"slot {args.slot} starting qt_vdim head={args.qt_vdim_head} "
                      f"prob_heads={'all' if qv_prob_heads is None else qv_prob_heads} video={item.get('video')}",
                      flush=True)
                meta = analyze_qt_vdim(
                    ev, hooks, inputs, item, mode_dir, head=args.qt_vdim_head, prob_heads=qv_prob_heads,
                    row_chunk=args.qtfig2_row_chunk, k_tile=args.k_tile, formatted_question=formatted,
                    rel_tol=args.qt_vdim_rel_tol,
                )
                print(f"slot {args.slot} qt_vdim done files={sum(meta['files_bytes'].values())} bytes "
                      f"timings={meta['timings_s']}", flush=True)
                results.append({"mode": mode, "qt_vdim": True, "dir": mode_dir, "files_bytes": meta["files_bytes"],
                                "timings_s": meta["timings_s"]})
                continue
            if qt_layers:
                done_marker = os.path.join(mode_dir, "qtfig2_meta.json")
                want_files = [f"qtfig2_L{x}.npz" for x in sorted(set(qt_layers))]
                if os.path.isfile(done_marker):
                    with open(done_marker) as f:
                        cfg_done = json.load(f).get("config", {})
                    same = (cfg_done.get("layers") == sorted(set(qt_layers))
                            and cfg_done.get("extra_ranges_inclusive") == [list(r) for r in qt_extra]
                            and all(os.path.isfile(os.path.join(mode_dir, n)) for n in want_files))
                    if not same:
                        raise RuntimeError(f"{done_marker} exists with another config {cfg_done} or missing files; "
                                           "use a new --out instead of overwriting")
                    print(f"slot {args.slot} qtfig2 already saved at {mode_dir}", flush=True)
                    results.append({"mode": mode, "qtfig2": True, "skipped": True, "dir": mode_dir})
                    continue
                stale = [n for n in want_files if os.path.exists(os.path.join(mode_dir, n))]
                if stale:
                    raise RuntimeError(f"partial qtfig2 files {stale} in {mode_dir} without qtfig2_meta.json; "
                                       "use a new --out instead of overwriting")
                print(f"slot {args.slot} starting qtfig2 layers={qt_layers} video={item.get('video')}", flush=True)
                meta = analyze_qtfig2(
                    ev, hooks, inputs, item, mode_dir, layers=qt_layers, extra_ranges=qt_extra,
                    row_chunk=args.qtfig2_row_chunk, k_tile=args.k_tile, formatted_question=formatted,
                )
                print(f"slot {args.slot} qtfig2 done files={meta['files_bytes']} timings={meta['timings_s']} "
                      f"pv_check={meta['pv_check']}", flush=True)
                results.append({"mode": mode, "qtfig2": True, "dir": mode_dir, "files_bytes": meta["files_bytes"],
                                "timings_s": meta["timings_s"], "pv_check": meta["pv_check"]})
                continue
            done_marker = os.path.join(mode_dir, "summary.json")
            if os.path.isfile(done_marker):
                print(f"slot {args.slot} mode {mode} already saved at {mode_dir}", flush=True)
                results.append({"mode": mode, "skipped": True, "dir": mode_dir})
                continue
            print(f"slot {args.slot} starting mode {mode} video={item.get('video')}", flush=True)
            try:
                meta = analyze_one_mode(
                    ev, hooks, inputs, item, mode_dir,
                    mode_name=mode, q_chunk=args.q_chunk, k_tile=args.k_tile,
                    n_bins=args.attn_bins, n_samples=args.kv_samples, seed=args.seed,
                    save_frames=(mode == modes[0] and not args.no_frames),
                    jpeg_quality=args.jpeg_quality, messages=messages,
                    formatted_question=formatted,
                )
                # Frames live under the first mode dir; also link from the slot root for convenience
                if mode == modes[0] and not args.no_frames:
                    src_frames = os.path.join(mode_dir, "frames")
                    dst_frames = os.path.join(slot_dir, "frames")
                    if os.path.isdir(src_frames) and not os.path.exists(dst_frames):
                        os.symlink(os.path.relpath(src_frames, slot_dir), dst_frames, target_is_directory=True)
                    for name in ("question.txt", "subtitle.srt"):
                        src = os.path.join(mode_dir, name)
                        dst = os.path.join(slot_dir, name)
                        if os.path.isfile(src) and not os.path.exists(dst):
                            os.symlink(os.path.relpath(src, slot_dir), dst)
                print(
                    f"slot {args.slot} mode {mode} done cache_len={meta['cache_len']} "
                    f"frames={meta['frames_sampled']} bytes={meta['output_bytes']} "
                    f"timings={meta['timings_s']}",
                    flush=True,
                )
                results.append({"mode": mode, "dir": mode_dir, "cache_len": meta["cache_len"],
                                "output_bytes": meta["output_bytes"], "timings_s": meta["timings_s"]})
            except Exception:
                err_path = os.path.join(slot_dir, f"{mode}_error.txt")
                os.makedirs(slot_dir, exist_ok=True)
                with open(err_path, "w") as f:
                    traceback.print_exc(file=f)
                traceback.print_exc()
                results.append({"mode": mode, "error": err_path})
                if mode == "fullkv":
                    raise
        with open(os.path.join(slot_dir, "slot_summary.json"), "w") as f:
            json.dump({"slot": args.slot, "entry": entry, "item_video": item.get("video"),
                       "question": item.get("questions"), "results": results}, f, indent=2, ensure_ascii=False)
    finally:
        hooks.uninstall()


if __name__ == "__main__":
    main()
