"""
Fixed kept-token sets (--force_keep_indices_from): replay the per-step selection of an FP16 reference run

The reference run (kv_bits 16, --dump_retained_tokens --dump_keep_steps) saves, per question, in
retained_tokens/<question_id>.npz, for every compression step s of the block-wise prefill:

    step_frames_seen [S]        frames prefilled when the step ran (the end of the block it follows)
    step_keep_n [S]             vision tokens in the cache before the step (per head)
    S{s}_keep [L, H, ceil(n/8)] uint8, np.packbits(bitorder="little") of the keep mask [L, H, n] over the cache's
                                vision tokens before the step, in position order (tokens are never reordered)

plus every layer's final L{l}_H{h}_kv_idx (global positions of the kept vision tokens). The tokens before a step are
the ones the previous step kept followed by the new blocks' tokens, so the masks alone give the kept positions of
every step (ForceKeepReplay). A forced run (kv_bits 16, 4 or 2) runs the same blocks; at each step it checks that its
cache holds exactly the reference's tokens and keeps the reference's subset instead of scoring (TaR, VaN, adaptive
pooling). Any difference raises ForceKeepMismatch.

    python -m vkv.qwen_inference_ovu ... --kv_bits 16 --dump_retained_tokens --dump_keep_steps --exp_tag ref
    python -m vkv.qwen_inference_ovu ... --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 \
        --force_keep_indices_from <results>/<model>/ref --dump_retained_tokens --exp_tag int4_fixed
    python scripts/analysis/check_fixed_keep.py <results>/<model>/ref <results>/<model>/int4_fixed

Same block_size / compress_frame_num / frames as the reference. INT runs keep the last recent_fp16_frames frames
("kivi": at least ceil(kivi_residual / tokens per frame)) FP16 for every head, so the reference must keep all of them
(InfiniPot-V's TaR keeps its int(query_ratio * frames) query frames whole: the default recent_fp16_frames).
"""

import os

import numpy as np
import torch

from vkv.quant_kv import ForceKeepMismatch

__all__ = ["ForceKeepMismatch", "ForceKeepReplay", "apply_kept_indices", "compare_dumps", "kept_sets",
           "pack_keep_mask", "reference_dir", "unpack_keep_mask"]


def pack_keep_mask(mask: np.ndarray) -> np.ndarray:
    """bool [..., n] -> uint8 [..., ceil(n / 8)]"""
    return np.packbits(np.asarray(mask, dtype=bool), axis=-1, bitorder="little")


def unpack_keep_mask(packed: np.ndarray, n: int) -> np.ndarray:
    """Inverse of pack_keep_mask"""
    return np.unpackbits(packed, axis=-1, count=n, bitorder="little").astype(bool)


def reference_dir(path: str) -> str:
    """The directory of the npz dumps: `path` itself, or path/retained_tokens if that exists (a run directory)"""
    sub = os.path.join(path, "retained_tokens")
    return sub if os.path.isdir(sub) else path


def apply_kept_indices(past_key_values, system_size: int, kept_indices):
    """
    Keep, in every layer of a DynamicCache, the system tokens and the vision tokens at kept_indices[l] [H, k]
    (indices into the vision tokens, sorted), like kvcache_utils.process_kv_cache does with its selection
    """
    for layer, idx in zip(past_key_values.layers, kept_indices):
        for name in ("keys", "values"):
            states = getattr(layer, name)
            vis = states[:, :, system_size:]
            gather = idx.to(vis.device).view(1, idx.shape[0], -1, 1).expand(1, -1, -1, vis.shape[3])
            setattr(layer, name, torch.cat([states[:, :, :system_size], vis.gather(2, gather)], dim=2))
    return past_key_values


class ForceKeepReplay:
    """
    The reference's kept positions, step by step, for one question

    ref: the reference npz as a dict. step(frame_end, current) at the end of every non-final block: None if the
    reference did not compress there, else (keep positions [L, H, k], their indices into `current`) after checking
    that `current` [L, H, n] (global positions the run holds, sorted per head) equals the reference's cache before
    that step. finish(final) checks the final set and returns the per-question record.
    """

    def __init__(self, ref: dict, num_layers: int, num_kv_heads: int, system_size: int, token_per_frame: int,
                 total_frames: int, device=None, name: str = ""):
        self.name = name
        if not bool(ref.get("keep_steps", False)):
            raise ForceKeepMismatch(f"{name}: the reference dump has no per-step keep masks (run it with "
                                    f"--dump_retained_tokens --dump_keep_steps)")
        expected = {"layers": list(range(num_layers)), "num_kv_heads": num_kv_heads, "system_size": system_size,
                    "token_per_frame": token_per_frame, "total_frames": total_frames}
        for key, value in expected.items():
            got = np.asarray(ref.get(key)).tolist()
            if got != value:
                raise ForceKeepMismatch(f"{name}: reference {key} = {got}, this run has {value}")
        self.ref = ref
        self.L, self.H, self.sys = num_layers, num_kv_heads, system_size
        self.T, self.total = token_per_frame, total_frames
        self.device = device
        self.frames = [int(f) for f in np.asarray(ref["step_frames_seen"])]
        self.keep_n = [int(n) for n in np.asarray(ref["step_keep_n"])]
        if len(self.frames) != int(ref["num_steps"]) or len(self.keep_n) != len(self.frames):
            raise ForceKeepMismatch(f"{name}: inconsistent step arrays in the reference dump")
        self.next = 0
        self.frame = 0
        self.cur = torch.empty(self.L, self.H, 0, dtype=torch.long, device=device)

    def _advance(self, frame_end: int):
        """Append the tokens of frames [self.frame, frame_end) to every head"""
        new = torch.arange(self.sys + self.frame * self.T, self.sys + frame_end * self.T, device=self.device)
        self.cur = torch.cat([self.cur, new.view(1, 1, -1).expand(self.L, self.H, -1)], dim=2)
        self.frame = frame_end

    def _check(self, what: str, current: torch.Tensor):
        if tuple(current.shape) != tuple(self.cur.shape) or not torch.equal(current.to(self.cur.device).long(),
                                                                            self.cur):
            raise ForceKeepMismatch(f"{self.name}: {what}: the cache holds {tuple(current.shape)} vision tokens, "
                                    f"not the reference's {tuple(self.cur.shape)} (or other positions)")

    def step(self, frame_end: int, current: torch.Tensor):
        if self.next >= len(self.frames) or self.frames[self.next] != frame_end:
            return None
        s = self.next
        self._advance(frame_end)
        self._check(f"before step {s} (frame {frame_end})", current)
        n = self.cur.shape[2]
        if n != self.keep_n[s]:
            raise ForceKeepMismatch(f"{self.name}: step {s}: {n} vision tokens, the reference had {self.keep_n[s]}")
        mask = torch.from_numpy(unpack_keep_mask(np.asarray(self.ref[f"S{s}_keep"]), n)).to(self.cur.device)
        if tuple(mask.shape) != (self.L, self.H, n):
            raise ForceKeepMismatch(f"{self.name}: step {s}: keep mask {tuple(mask.shape)}, expected "
                                    f"{(self.L, self.H, n)}")
        counts = mask.sum(dim=2)
        if not bool((counts == counts.flatten()[0]).all()):
            raise ForceKeepMismatch(f"{self.name}: step {s}: the heads keep different numbers of tokens")
        k = int(counts.flatten()[0])
        idx = torch.arange(n, device=self.cur.device).expand(self.L, self.H, n)[mask].view(self.L, self.H, k)
        self.cur = self.cur.gather(2, idx)
        self.next += 1
        return self.cur, idx

    def finish(self, final: torch.Tensor) -> dict:
        if self.next != len(self.frames):
            raise ForceKeepMismatch(f"{self.name}: {self.next} of the reference's {len(self.frames)} compression "
                                    f"steps were replayed (different blocks?)")
        self._advance(self.total)
        self._check("after prefill", final)
        cur = self.cur.cpu().numpy()
        for l in range(self.L):
            for h in range(self.H):
                key = f"L{l}_H{h}_kv_idx"
                if key not in self.ref or not np.array_equal(np.asarray(self.ref[key]).astype(np.int64), cur[l, h]):
                    raise ForceKeepMismatch(f"{self.name}: the reference's {key} is not what its keep masks give")
        return {
            "force_keep_ok": True,
            "force_keep_steps": len(self.frames),
            "force_keep_layers": self.L,
            "force_keep_vision_tokens_per_head": int(cur.shape[2]),
            "force_keep_vision_tokens": int(cur.size),
        }


def kept_sets(d: dict):
    """
    {(layer, head): sorted int64 array} of the kept vision tokens of a dump: L{l}_H{h}_kv_idx if present, else the
    FP16 and quantized (frame, row, col) flattened to frame * grid_h * grid_w + row * grid_w + col
    """
    layers = [int(l) for l in np.asarray(d["layers"])]
    heads = int(d["num_kv_heads"])
    out = {}
    for l in layers:
        for h in range(heads):
            k = f"L{l}_H{h}"
            if f"{k}_kv_idx" in d:
                out[(l, h)] = np.sort(np.asarray(d[f"{k}_kv_idx"]).astype(np.int64))
                continue
            gh, gw = int(d["grid_h"]), int(d["grid_w"])
            parts = [np.asarray(d[f"{k}_{s}_frame"]).astype(np.int64) * gh * gw
                     + np.asarray(d[f"{k}_{s}_row"]).astype(np.int64) * gw + np.asarray(d[f"{k}_{s}_col"])
                     for s in ("fp", "quant")]
            out[(l, h)] = np.sort(np.concatenate(parts))
    return out


def _without_kv_idx(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.endswith("_kv_idx")}


def compare_dumps(ref: dict, run: dict) -> dict:
    """
    Index identity of two dumps of one question: every (layer, head) of the reference must be in the run with the
    same kept positions (kv_idx when both have it, else frame / row / col). Also compares (frame, row, col) whenever
    both have it. Returns {"pairs", "mismatched", "missing", "ref_tokens", "run_tokens", "ok"}.
    """
    both_idx = all(any(k.endswith("_kv_idx") for k in d) for d in (ref, run))
    grid_a, grid_b = kept_sets(_without_kv_idx(ref)), kept_sets(_without_kv_idx(run))
    a, b = (kept_sets(ref), kept_sets(run)) if both_idx else (grid_a, grid_b)
    missing = sorted(set(a) - set(b)) + sorted(set(b) - set(a))
    mismatched = [key for key in sorted(set(a) & set(b))
                  if not np.array_equal(a[key], b[key]) or not np.array_equal(grid_a.get(key), grid_b.get(key))]
    return {
        "pairs": len(set(a) & set(b)),
        "mismatched": mismatched,
        "missing": missing,
        "ref_tokens": int(sum(v.size for v in a.values())),
        "run_tokens": int(sum(v.size for v in b.values())),
        "ok": not mismatched and not missing and len(a) > 0,
    }
