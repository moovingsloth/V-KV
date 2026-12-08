"""
Tests for fixed kept-token sets (--dump_keep_steps, --force_keep_indices_from, force_keep.py,
QuantKVLayer.compress_forced, scripts/analysis/check_fixed_keep.py)

    python -m pytest tests/test_force_keep.py -v

- Replay logic without a model: keep masks pack / unpack; ForceKeepReplay gives each step's kept positions from
  the masks, checks the run's cache before every step and the final set, and raises on any difference (positions,
  blocks, metadata, steps not replayed, a dump whose kv_idx disagrees with its masks).
- compress_forced on a synthetic stream: keeps exactly the given positions (minmax, OSCAR, KIVI); KIVI codes and
  key group scale / zero equal those of KIVI on the full stream, also for key groups straddling the INT / FP16
  boundary; a recent FP16 token or a position not in the cache that must be kept raises.
- Tiny Qwen2.5-VL: an FP16 reference with --dump_keep_steps (adaptive pooling on) replayed in FP16 gives a
  bitwise identical cache; INT4 minmax / KIVI and INT2 OSCAR replays keep exactly the reference's tokens per layer
  and head at every step, report force_keep_ok and fewer kv_bytes; the dumps pass check_fixed_keep; a missing
  question, other blocks or a mismatching dump raise.
CPU only.
"""

import os
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_equal_bytes import random_rotations
from test_quant_kv import tiny_inputs, tiny_qwen25vl

from vkv.force_keep import (
    ForceKeepMismatch,
    ForceKeepReplay,
    compare_dumps,
    pack_keep_mask,
    reference_dir,
    unpack_keep_mask,
)
from vkv.quant_kv import (
    QuantizedKVCache,
    kivi_key_codes,
    kivi_quantize_keys,
    quantize_groups,
)

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CHECK_SCRIPT = os.path.join(REPO, "scripts", "analysis", "check_fixed_keep.py")


def synthetic_reference(L=2, H=3, sys_len=4, T=5, frames=(4, 7, 10), total=12, keep=3, seed=0):
    """A reference dict like a --dump_keep_steps dump: compressions after frames[s], each keeping `keep` frames'
    worth of tokens per head (random subsets that always contain the last frame). Returns (ref, kept per step)"""
    g = torch.Generator().manual_seed(seed)
    cur = torch.empty(L, H, 0, dtype=torch.long)
    prev = 0
    ref = {"keep_steps": True, "layers": np.arange(L), "num_kv_heads": H, "system_size": sys_len,
           "token_per_frame": T, "total_frames": total, "num_steps": len(frames),
           "step_frames_seen": np.array(frames), "step_keep_n": []}
    kept = []
    for s, f in enumerate(frames):
        new = torch.arange(sys_len + prev * T, sys_len + f * T)
        cur = torch.cat([cur, new.expand(L, H, -1)], dim=2)
        n = cur.shape[2]
        score = torch.rand(L, H, n, generator=g)
        score[..., -T:] = 2.0  # the last frame is always kept
        idx = score.topk(keep * T, dim=2).indices.sort(dim=2).values
        mask = torch.zeros(L, H, n, dtype=torch.bool).scatter_(2, idx, True)
        ref["step_keep_n"].append(n)
        ref[f"S{s}_keep"] = pack_keep_mask(mask.numpy())
        cur = cur.gather(2, idx)
        kept.append(cur)
        prev = f
    ref["step_keep_n"] = np.array(ref["step_keep_n"])
    final = torch.cat([cur, torch.arange(sys_len + prev * T, sys_len + total * T).expand(L, H, -1)], dim=2)
    for l in range(L):
        for h in range(H):
            ref[f"L{l}_H{h}_kv_idx"] = final[l, h].numpy().astype(np.int32)
    return ref, kept, final


class TestReplay(unittest.TestCase):
    def test_pack_roundtrip(self):
        m = np.random.default_rng(0).random((2, 3, 21)) < 0.5
        np.testing.assert_array_equal(unpack_keep_mask(pack_keep_mask(m), 21), m)

    def _replay(self, ref, **kw):
        args = {"num_layers": 2, "num_kv_heads": 3, "system_size": 4, "token_per_frame": 5, "total_frames": 12}
        args.update(kw)
        return ForceKeepReplay(ref, **args)

    def test_replay_steps(self):
        ref, kept, final = synthetic_reference()
        rep = self._replay(ref)
        cur = torch.empty(2, 3, 0, dtype=torch.long)
        prev = 0
        for f in range(1, 12):
            if f not in (4, 7, 10):
                self.assertIsNone(rep.step(f, cur))  # the reference did not compress here
                continue
            cur = torch.cat([cur, torch.arange(4 + prev * 5, 4 + f * 5).expand(2, 3, -1)], dim=2)
            keep, idx = rep.step(f, cur)
            s = (4, 7, 10).index(f)
            self.assertTrue(torch.equal(keep, kept[s]))
            self.assertTrue(torch.equal(cur.gather(2, idx), keep))
            cur, prev = keep, f
        stats = rep.finish(final)
        self.assertEqual(stats, {"force_keep_ok": True, "force_keep_steps": 3, "force_keep_layers": 2,
                                 "force_keep_vision_tokens_per_head": final.shape[2],
                                 "force_keep_vision_tokens": final.numel()})

    def _first_step_input(self):
        return torch.arange(4, 4 + 4 * 5).expand(2, 3, -1)

    def test_replay_mismatches(self):
        ref, _, final = synthetic_reference()
        # The cache before a step is not the reference's
        cur = self._first_step_input().clone()
        cur[1, 2, 3] += 100
        with self.assertRaises(ForceKeepMismatch):
            self._replay(ref).step(4, cur)
        with self.assertRaises(ForceKeepMismatch):
            self._replay(ref).step(4, self._first_step_input()[:, :, 1:])
        # Steps not replayed (other blocks), wrong final set
        rep = self._replay(ref)
        rep.step(4, self._first_step_input())
        with self.assertRaisesRegex(ForceKeepMismatch, "1 of the reference's 3"):
            rep.finish(final)
        rep = self._replay(ref)
        cur = self._first_step_input()
        prev = 4
        cur, _ = rep.step(4, cur)
        for f in (7, 10):
            cur = torch.cat([cur, torch.arange(4 + prev * 5, 4 + f * 5).expand(2, 3, -1)], dim=2)
            cur, _ = rep.step(f, cur)
            prev = f
        bad = final.clone()
        bad[0, 0, 0] = final[0, 0, 0] - 1 if final[0, 0, 0] > 4 else final[0, 0, 0] + 1
        with self.assertRaises(ForceKeepMismatch):
            rep.finish(bad)
        # Metadata, missing masks, a dump whose kv_idx disagrees with its masks
        for key, value in (("token_per_frame", 6), ("total_frames", 13), ("system_size", 5), ("num_kv_heads", 2),
                           ("layers", np.arange(1)), ("keep_steps", False)):
            with self.assertRaises(ForceKeepMismatch, msg=key):
                self._replay(dict(ref, **{key: value}))
        rep = self._replay(dict(ref, L1_H2_kv_idx=ref["L1_H2_kv_idx"][1:]))
        cur, prev = self._first_step_input(), 4
        cur, _ = rep.step(4, cur)
        for f in (7, 10):
            cur = torch.cat([cur, torch.arange(4 + prev * 5, 4 + f * 5).expand(2, 3, -1)], dim=2)
            cur, _ = rep.step(f, cur)
            prev = f
        with self.assertRaisesRegex(ForceKeepMismatch, "L1_H2_kv_idx"):
            rep.finish(final)

    def test_heads_must_keep_equal_counts(self):
        ref, _, _ = synthetic_reference()
        mask = unpack_keep_mask(ref["S0_keep"], 20)
        mask[0, 0, 0] = ~mask[0, 0, 0]
        with self.assertRaisesRegex(ForceKeepMismatch, "different numbers"):
            self._replay(dict(ref, S0_keep=pack_keep_mask(mask))).step(4, self._first_step_input())

    def test_compare_dumps(self):
        ref, _, _ = synthetic_reference()
        grid = {"grid_h": 1, "grid_w": 5}
        for l in range(2):
            for h in range(3):
                v = ref[f"L{l}_H{h}_kv_idx"].astype(np.int64) - 4
                for name, arr in (("frame", v // 5), ("row", v * 0), ("col", v % 5)):
                    grid[f"L{l}_H{h}_fp_{name}"] = arr[: len(v) // 2]
                    grid[f"L{l}_H{h}_quant_{name}"] = arr[len(v) // 2:]
        a = dict(ref, **grid)
        b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
        self.assertTrue(compare_dumps(a, b)["ok"])
        b["L1_H1_kv_idx"] = b["L1_H1_kv_idx"].copy()
        b["L1_H1_kv_idx"][0] += 1
        res = compare_dumps(a, b)
        self.assertFalse(res["ok"])
        self.assertEqual(res["mismatched"], [(1, 1)])
        # Without kv_idx on one side: frame / row / col only
        no_idx = {k: v for k, v in a.items() if not k.endswith("_kv_idx")}
        self.assertTrue(compare_dumps(a, no_idx)["ok"])
        res = compare_dumps(a, dict(no_idx, layers=np.arange(1)))
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["missing"]), 3)


H, D, SYS, T = 2, 64, 3, 6


def _cache(quantizer, bits=4, layers=1, **kw):
    if quantizer == "oscar":
        kw.update(oscar_rot_k=random_rotations(layers, D), oscar_rot_v=random_rotations(layers, D, 1))
    return QuantizedKVCache(layers, H, D, bits, SYS, quantizer=quantizer, use_flash=False, fp_elem_bytes=2, **kw)


class TestCompressForced(unittest.TestCase):
    """A synthetic stream: blocks of frames appended, a forced compression after each block"""

    def _run(self, quantizer, bits=4, recent=2, frames_per_block=(5, 3, 3, 3, 3), keep_frames=4, seed=0, **kw):
        g = torch.Generator().manual_seed(seed)
        cache = _cache(quantizer, bits, **kw)
        layer = cache.layers[0]
        n_total = SYS + sum(frames_per_block) * T
        K = torch.randn(1, H, n_total, D, generator=g) * 2 + 0.5
        V = torch.randn(1, H, n_total, D, generator=g)
        cache.update(K[:, :, :SYS], V[:, :, :SYS], 0)
        kept = torch.empty(H, 0, dtype=torch.long)
        seen = SYS
        for b, nf in enumerate(frames_per_block):
            cache.update(K[:, :, seen:seen + nf * T], V[:, :, seen:seen + nf * T], 0)
            kept = torch.cat([kept, torch.arange(seen, seen + nf * T).expand(H, -1)], dim=1)
            seen += nf * T
            if b == len(frames_per_block) - 1:
                break
            self.assertTrue(torch.equal(layer.kept_positions(), kept))
            R = cache.fp16_recent_frames(T, recent)
            n_keep = keep_frames * T
            score = torch.rand(H, kept.shape[1], generator=g)
            score[:, -R * T:] = 2.0
            idx = score.topk(n_keep, dim=1).indices.sort(dim=1).values
            kept = kept.gather(1, idx)
            self.assertTrue(cache.compress_forced([kept], T, recent))
            self.assertTrue(torch.equal(layer.kept_positions(), kept))
            self.assertEqual(layer.num_fp(), SYS + R * T)
            self.assertEqual(layer.num_quant(), n_keep - R * T)
            self.assertTrue(torch.equal(layer.fp_k[:, :, SYS:], K[:, :, seen - R * T:seen]))
        return cache, K, V, kept

    def test_minmax_oscar(self):
        for quantizer, bits in (("minmax", 4), ("minmax", 2), ("oscar", 2)):
            with self.subTest(quantizer=quantizer, bits=bits):
                cache, K, V, _ = self._run(quantizer, bits)
                layer = cache.layers[0]
                # Codes of the stored tokens are their own quantization (fixed key statistics)
                pos = layer.pos[0].long()
                k = K[0].gather(1, pos.unsqueeze(-1).expand(-1, -1, D)).unsqueeze(0)
                v = V[0].gather(1, pos.unsqueeze(-1).expand(-1, -1, D)).unsqueeze(0)
                expected = layer._quantize(k, v)
                for got, exp in zip((layer.k_codes, layer.k_scale, layer.k_zero, layer.v_codes, layer.v_scale,
                                     layer.v_zero), expected):
                    self.assertTrue(torch.equal(got, exp))
                self.assertEqual(layer.nbytes(), sum(t.numel() * t.element_size() for t in layer._tensors()
                                                     if t is not None))

    def test_kivi_full_stream_codes(self):
        # T = 6 and key groups of 8: groups straddle the INT / FP16 boundary at most compressions
        for gs, residual in ((8, 12), (4, 6)):
            with self.subTest(gs=gs):
                cache, K, V, _ = self._run("kivi", 4, kivi_group_size=gs, kivi_residual=residual)
                layer = cache.layers[0]
                self.assertEqual(layer.fp_carry, 0)
                n_vis = K.shape[2] - SYS
                full_codes, full_scale, full_zero = kivi_quantize_keys(K[:, :, SYS:SYS + n_vis // gs * gs], 4, gs)
                pos = layer.pos[0].long()
                rel = pos - SYS
                for h in range(H):
                    torch.testing.assert_close(layer.k_codes[0, h], full_codes[0, h, rel[h]], rtol=0, atol=0)
                    rows = torch.searchsorted(layer.k_groups.long(), rel[h] // gs)
                    self.assertTrue(torch.equal(layer.k_groups[rows].long(), rel[h] // gs))
                    self.assertTrue(torch.equal(layer.k_scale[0, h, rows], full_scale[0, h, rel[h] // gs]))
                    self.assertTrue(torch.equal(layer.k_zero[0, h, rows], full_zero[0, h, rel[h] // gs]))
                v_codes, v_scale, _ = quantize_groups(V[:, :, SYS:], 4, gs)
                for h in range(H):
                    self.assertTrue(torch.equal(layer.v_codes[0, h], v_codes[0, h, rel[h]]))
                    self.assertTrue(torch.equal(layer.v_scale[0, h], v_scale[0, h, rel[h]]))
                # Only live key groups are stored; the straddling group's statistics are counted
                live = torch.unique(rel // gs)
                self.assertTrue(torch.equal(layer.k_groups.long(), live))
                pend = layer.kivi_pending_scale
                self.assertEqual(layer.nbytes(), sum(t.numel() * t.element_size() for t in layer._tensors()
                                                     if t is not None))
                if pend is not None:
                    self.assertEqual(pend.shape, (1, H, 1, D))

    def test_kivi_key_codes(self):
        k = torch.randn(1, H, 16, D)
        codes, scale, zero = kivi_quantize_keys(k, 4, 8)
        rows = torch.arange(16) // 8
        got = kivi_key_codes(k, scale[:, :, rows], zero[:, :, rows], 4)
        self.assertTrue(torch.equal(got, codes))

    def test_errors(self):
        cache = _cache("minmax", 4)
        k = torch.randn(1, H, SYS + 5 * T, D)
        cache.update(k, k, 0)
        all_pos = torch.arange(SYS, SYS + 5 * T).expand(H, -1)
        # A recent FP16 token (last 2 frames) that a head evicts
        bad = torch.cat([all_pos[:, :2 * T], all_pos[:, -2 * T:]], dim=1).clone()
        bad[1, -1] = SYS + 2 * T
        bad = bad.sort(dim=1).values
        with self.assertRaisesRegex(ForceKeepMismatch, "last 2 frames"):
            cache.compress_forced([bad], T, 2)
        # A position the cache does not hold
        bad = torch.cat([all_pos[:, :2 * T] + 5 * T, all_pos[:, -2 * T:]], dim=1)
        with self.assertRaisesRegex(ForceKeepMismatch, "not in the cache"):
            cache.compress_forced([bad], T, 2)
        with self.assertRaises(ForceKeepMismatch):
            cache.compress_forced([all_pos, all_pos], T, 2)
        # KIVI: the recent frames must cover a key group
        cache = _cache("kivi", 4, kivi_group_size=16, kivi_residual=6)
        cache.update(k, k, 0)
        keep = torch.cat([all_pos[:, :T + 1], all_pos[:, -T:]], dim=1)
        with self.assertRaisesRegex(ForceKeepMismatch, "cover a key group"):
            cache.compress_forced([keep], T, 1)


def fake_processor():
    """Decodes to the generated ids, so responses compare the tokens; no EOS"""
    def decode(ids, **kw):
        return " ".join(map(str, ids.tolist()))
    return types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=-1, decode=decode))


class TestTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory()
        cls.rot_dir = os.path.join(cls.tmp.name, "oscar")
        os.makedirs(cls.rot_dir)
        from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION
        for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
            rot = random_rotations(2, 64, seed)
            torch.save({"layers": {i: {"rotation": rot[i]} for i in range(2)}}, os.path.join(cls.rot_dir, name))
        cls.inputs, cls.sys_len, cls.T, cls.frames = tiny_inputs(frames=40)
        cls.ref_dir = os.path.join(cls.tmp.name, "ref")
        cls.item = {"question_id": "001-1", "video_name": "vid", "questions": "q"}
        ev = cls._make(dump_retained_tokens=True, dump_keep_steps=True, adaptive_pooling=True)
        cls.ref_cache, cls.ref_response, cls.ref_stats = cls._run(ev, cls.ref_dir)
        with np.load(os.path.join(cls.ref_dir, "retained_tokens", "001-1.npz")) as f:
            cls.ref = dict(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def _make(cls, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        ev = cls.Eval("tiny/Qwen2.5-VL-tiny", model=cls.model, processor=fake_processor(), **kw)
        ev.MAX_GEN_TOKENS = 3
        return ev

    @classmethod
    def _run(cls, ev, out_dir=None, item=None):
        """block_process with the cache captured before decoding; dumps to out_dir like evaluate_dataset"""
        item = item or cls.item
        captured = {}
        original = ev._generation_stage

        def stage(inputs, past_key_values, position_ids_full):
            captured["cache"] = _snapshot(past_key_values)
            return original(inputs, past_key_values, position_ids_full)

        ev._generation_stage = stage
        ev.last_stats, ev.last_retained, ev.retained_pending = {}, None, None
        if ev.force_keep_dir is not None:
            ev._load_force_ref(item, True)
        response = ev.block_process(dict(cls.inputs))
        if ev.retained_pending is not None:
            ev.last_retained = ev._retained_tokens(*ev.retained_pending)
            ev.retained_pending = None
        if out_dir is not None:
            result = {"is_correct": True, "frame_count": cls.frames, "token_per_frame": cls.T,
                      "block_size": ev.block_size, "compress_frame_num": ev.compress_frame_num}
            ev._dump_retained(out_dir, item, result)
        return captured["cache"], response, dict(ev.last_stats)

    def test_reference_dump(self):
        ref = self.ref
        self.assertTrue(bool(ref["keep_steps"]))
        self.assertEqual(ref["layers"].tolist(), [0, 1])
        self.assertGreater(int(ref["num_steps"]), 3)
        self.assertEqual(len(ref["step_frames_seen"]), int(ref["num_steps"]))
        self.assertTrue((ref["step_kv_tokens_after"] < ref["step_kv_tokens_before"]).all())
        self.assertTrue((ref["step_kv_tokens_after"] == self.sys_len + 6 * self.T).all())
        np.testing.assert_array_equal(ref["step_keep_n"], ref["step_kv_tokens_before"] - self.sys_len)
        # Adaptive pooling metadata: pooled scores, tokens on the original grid
        self.assertTrue(bool(ref["adaptive_pooling"]))
        self.assertEqual(ref["pool_nd"].tolist(), [3, 2])  # layer_pooling of a 2-layer model
        self.assertEqual((int(ref["pooled_grid_h"]), int(ref["pooled_grid_w"])), (2, 3))
        self.assertTrue((ref["frame_pool_factor"] == 1).all() and not ref["frame_pooled"].any())
        self.assertEqual(len(ref["frame_pool_factor"]), self.frames)
        # kv_idx = the FP16 (frame, row, col) as global positions
        for l in range(2):
            for h in range(2):
                v = (ref[f"L{l}_H{h}_fp_frame"].astype(int) * self.T + ref[f"L{l}_H{h}_fp_row"] * 3
                     + ref[f"L{l}_H{h}_fp_col"])
                np.testing.assert_array_equal(ref[f"L{l}_H{h}_kv_idx"], np.sort(v) + self.sys_len)
        self.assertEqual(int(ref["system_size"]), self.sys_len)
        self.assertEqual(int(ref["block_size"]), 8)

    def test_fp16_replay_identical(self):
        with tempfile.TemporaryDirectory() as run_dir:
            ev = self._make(force_keep_indices_from=self.ref_dir, dump_retained_tokens=True)
            cache, response, stats = self._run(ev, run_dir)
            self.assertEqual(response, self.ref_response)
            for name, t in self.ref_cache.items():
                self.assertTrue(torch.equal(cache[name], t), name)
            self.assertTrue(stats["force_keep_ok"])
            self.assertEqual(stats["force_keep_steps"], int(self.ref["num_steps"]))
            self.assertEqual(stats["kv_bytes"], self.ref_stats["kv_bytes"])
            self._check_script(run_dir, 0)
            config = ev.experiment_config("videomme")
            self.assertEqual(config["force_keep_indices_from"],
                             os.path.abspath(os.path.join(self.ref_dir, "retained_tokens")))

    def test_int_replay(self):
        cases = (
            ("int4_minmax", {"kv_bits": 4}),
            ("int4_kivi_g8", {"kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 8, "kivi_residual": 12}),
            ("int4_kivi_g4", {"kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 4, "kivi_residual": 6}),
            ("int2_oscar", {"kv_bits": 2, "kv_quantizer": "oscar", "oscar_rotation_dir": self.rot_dir}),
        )
        for name, kw in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as run_dir:
                ev = self._make(force_keep_indices_from=self.ref_dir, dump_retained_tokens=True,
                                adaptive_pooling=True, **kw)
                _, _, stats = self._run(ev, run_dir)
                self.assertTrue(stats["force_keep_ok"])
                self.assertEqual(stats["force_keep_vision_tokens_per_head"], len(self.ref["L0_H0_kv_idx"]))
                self.assertLess(stats["kv_bytes"], self.ref_stats["kv_bytes"])
                self.assertGreater(stats["quant_tokens_per_head"], 0)
                self.assertNotIn("kv_budget_ok", stats)
                self._check_script(run_dir, 0)
                with np.load(os.path.join(run_dir, "retained_tokens", "001-1.npz")) as f:
                    run = dict(f)
                self.assertTrue(compare_dumps(self.ref, run)["ok"])
                self.assertGreater(sum(len(run[f"L{l}_H{h}_quant_frame"]) for l in range(2) for h in range(2)), 0)
                np.testing.assert_array_equal(run["step_kv_tokens_after"], self.ref["step_kv_tokens_after"])

    def test_mismatches(self):
        # Missing question
        ev = self._make(force_keep_indices_from=self.ref_dir, kv_bits=4)
        with self.assertRaises(FileNotFoundError):
            ev._load_force_ref(dict(self.item, question_id="999-9"), True)
        with self.assertRaises(RuntimeError):
            ev._load_force_ref(self.item, False)
        # Other blocks than the reference
        for kw in ({"compress_frame_num": 5}, {"block_size": 9}):
            ev = self._make(force_keep_indices_from=self.ref_dir, kv_bits=4, **kw)
            with self.assertRaises(ForceKeepMismatch):
                self._run(ev)
        # Recent FP16 frames that the reference evicts: recent_fp16_frames beyond the TaR query frames
        ev = self._make(force_keep_indices_from=self.ref_dir, kv_bits=4, recent_fp16_frames=4)
        with self.assertRaisesRegex(ForceKeepMismatch, "last 4 frames"):
            self._run(ev)
        # A reference without keep steps
        with tempfile.TemporaryDirectory() as plain:
            self._run(self._make(dump_retained_tokens=True), plain)
            ev = self._make(force_keep_indices_from=plain, kv_bits=4)
            with self.assertRaisesRegex(ForceKeepMismatch, "dump_keep_steps"):
                self._run(ev)

    def test_options(self):
        with self.assertRaises(ValueError):
            self._make(dump_keep_steps=True)
        with self.assertRaises(ValueError):
            self._make(dump_retained_tokens=True, dump_keep_steps=True, kv_bits=4)
        with self.assertRaises(ValueError):
            self._make(force_keep_indices_from=self.ref_dir, kv_bits=4, equal_bytes=True)
        with self.assertRaises(NotImplementedError):
            self._make(force_keep_indices_from=self.ref_dir, kept_kv_bits=4)
        with self.assertRaises(FileNotFoundError):
            self._make(force_keep_indices_from=os.path.join(self.ref_dir, "nope"))
        from vkv.qwen_inference_ovu import build_parser
        args = build_parser().parse_args(["--dataset", "videomme", "--force_keep_indices_from", "x",
                                          "--dump_keep_steps"])
        self.assertEqual((args.force_keep_indices_from, args.dump_keep_steps), ("x", True))
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertEqual((args.force_keep_indices_from, args.dump_keep_steps), (None, False))
        self.assertNotIn("force_keep_indices_from", self._make().experiment_config("videomme"))
        self.assertEqual(reference_dir(self.ref_dir), os.path.join(self.ref_dir, "retained_tokens"))

    def test_int_dump_without_force(self):
        # The INT path's dump also has kv_idx and the KV tokens per compression
        with tempfile.TemporaryDirectory() as run_dir:
            ev = self._make(kv_bits=4, kv_quantizer="kivi", kivi_group_size=8, kivi_residual=12,
                            dump_retained_tokens=True, adaptive_pooling=True)
            _, _, stats = self._run(ev, run_dir)
            with np.load(os.path.join(run_dir, "retained_tokens", "001-1.npz")) as f:
                run = dict(f)
            self.assertFalse(bool(run["keep_steps"]))
            self.assertEqual(len(run["step_frames_seen"]), stats["num_compressions"])
            for l in range(2):
                for h in range(2):
                    self.assertEqual(len(run[f"L{l}_H{h}_kv_idx"]), stats["retained_vision_tokens_per_head"])
            # Not identical to the FP16 reference: the script says so
            self._check_script(run_dir, 1)

    def _check_script(self, run_dir, code):
        out = subprocess.run([sys.executable, CHECK_SCRIPT, self.ref_dir, run_dir], capture_output=True, text=True,
                             check=False)
        self.assertEqual(out.returncode, code, out.stdout + out.stderr)


BASELINE = "0923788"  # dev/equal-bytes, the base of feat/fixed-keep
BASELINE_FILES = ("qwen_inference_ovu.py", "kvcache_utils.py", "quant_kv.py", "dataset_utils.py")


class TestBaselineIdentical(unittest.TestCase):
    """
    With the new options off, the block path gives exactly what BASELINE gives: response, stats, experiment config,
    block log and every cache tensor before decoding (tests/reference/baseline_probe.py on both trees, in subprocesses).
    """

    def test_identical(self):
        probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference", "baseline_probe.py")
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "base")
            os.makedirs(base)
            for name in BASELINE_FILES:
                show = subprocess.run(["git", "-C", REPO, "show", f"{BASELINE}:{name}"], capture_output=True,
                                      check=False)
                if show.returncode != 0:
                    self.skipTest(f"git show {BASELINE}:{name} failed: {show.stderr.decode()[:200]}")
                with open(os.path.join(base, name), "wb") as f:
                    f.write(show.stdout)
            rot_dir = os.path.join(tmp, "oscar")
            os.makedirs(rot_dir)
            from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION
            for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
                rot = random_rotations(2, 64, seed)
                torch.save({"layers": {i: {"rotation": rot[i]} for i in range(2)}}, os.path.join(rot_dir, name))
            outs = {}
            for tag, code_dir in (("base", base), ("head", os.path.abspath(REPO))):
                outs[tag] = os.path.join(tmp, f"{tag}.pt")
                run = subprocess.run([sys.executable, probe, code_dir, outs[tag], rot_dir], capture_output=True,
                                     text=True, cwd=tmp, check=False)
                self.assertEqual(run.returncode, 0, run.stderr[-3000:])
            base_out = torch.load(outs["base"], weights_only=False)
            head_out = torch.load(outs["head"], weights_only=False)
        self.assertEqual(sorted(base_out), sorted(head_out))
        for name in base_out:
            a, b = base_out[name], head_out[name]
            with self.subTest(name):
                self.assertEqual(a["response"], b["response"])
                self.assertEqual(a["stats"], b["stats"])
                self.assertEqual(a["config"], b["config"])
                self.assertEqual(a["block_log"], b["block_log"])
                self.assertEqual(sorted(a["cache"]), sorted(b["cache"]))
                for key, t in a["cache"].items():
                    if torch.is_tensor(t):
                        self.assertTrue(torch.equal(t, b["cache"][key]), key)
                    else:
                        self.assertEqual(t, b["cache"][key], key)


def _snapshot(cache):
    """Clones of every tensor of a DynamicCache / QuantizedKVCache"""
    out = {}
    if isinstance(cache, QuantizedKVCache):
        names = ("fp_k", "fp_v", "k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos", "k_mean",
                 "k_std", "k_groups")
        for l, layer in enumerate(cache.layers):
            for n in names:
                t = getattr(layer, n)
                if t is not None:
                    out[f"{l}.{n}"] = t.clone()
    else:
        for l, layer in enumerate(cache.layers):
            out[f"{l}.keys"], out[f"{l}.values"] = layer.keys.clone(), layer.values.clone()
    return out


if __name__ == "__main__":
    unittest.main()
