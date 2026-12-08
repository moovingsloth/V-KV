"""
--force_keep_indices_from with --kv_bits mixed (HeadMixKVCache.compress_forced, MixedKVLayer.compress_forced,
docs/quantonly.md) and the FP16 question / answer KV of the forced INT paths

    python -m pytest tests/test_force_keep_mixed.py -v

- Cache level, synthetic stream: a mixed cache whose heads are all 4-bit (all 2-bit) replays exactly like the
  uniform KIVI (OSCAR) cache, tensor for tensor and in attention; the real configs/layermix/red4_blue2.json mapping
  (28 layers) keeps the reference's tokens in every layer / head, each layer in its own format with that format's
  recent FP16 frames; head-mixed layers too; every mismatch raises ForceKeepMismatch.
- Tiny Qwen2.5-VL (2 layers, 2 KV heads): an FP16 reference with --dump_keep_steps replayed with kv_bits mixed
  (all-4 == uniform KIVI g8 replay, all-2 == uniform OSCAR replay: same cache tensors and answer; layer-wise [4, 2]
  and head-wise [[4, 2], [2, 4]]: force_keep_ok and the reference's counts per layer / head); other blocks raise.
- Question KV stays FP16: in the forced INT / mixed paths, _generation_stage appends the question and generated
  tokens to the FP16 part only and never quantizes (no INT tensor changes, nothing is quantized).
CPU only.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_force_keep as tfk  # noqa: E402  (module import: unittest must not collect its tests twice)
from test_equal_bytes import random_rotations  # noqa: E402
from test_headmix import _assert_same_layer  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

from vkv.force_keep import ForceKeepMismatch, ForceKeepReplay  # noqa: E402
from vkv.quant_kv import (  # noqa: E402
    HeadMixKVCache, MixedKVLayer, QuantizedKVCache, QuantKVLayer, layer_bits_to_head_bits, load_layer_bits,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RED4_BLUE2 = os.path.join(ROOT, "configs", "layermix", "red4_blue2.json")
H, D, SYS, T = 2, 64, 3, 6
KIVI = {"kivi_group_size": 8, "kivi_residual": 12}


def _rot(layers):
    return {"oscar_rot_k": random_rotations(layers, D), "oscar_rot_v": random_rotations(layers, D, 1)}


def _uniform(quantizer, bits, layers):
    kw = dict(KIVI) if quantizer == "kivi" else _rot(layers)
    return QuantizedKVCache(layers, H, D, bits, SYS, quantizer=quantizer, use_flash=False, fp_elem_bytes=2, **kw)


def _mixed(head_bits, layers, **kw):
    kw = {**KIVI, **kw}
    return HeadMixKVCache(layers, H, D, head_bits, SYS, use_flash=False, fp_elem_bytes=2, **kw, **_rot(layers))


def _drive(cache, layers, frames=(5, 8, 11), total=13, keep=4, recent=2, seed=0, ref_recent=None):
    """
    Feed a synthetic stream (system tokens, then frames) to every layer and replay a synthetic reference's keep
    steps with ForceKeepReplay + compress_forced(recent_frames=recent), as _block_wise_prefill does. The reference
    keeps the last ref_recent (default recent) frames whole at every step
    Returns (reference, final kept positions [L, H, n], K, V, [(frame, kept positions [L, H, k] or None)])
    """
    ref, final = _reference(layers, frames, total, keep, ref_recent or recent, seed)
    g = torch.Generator().manual_seed(seed + 1)
    n = SYS + total * T
    K = torch.randn(layers, 1, H, n, D, generator=g) * 2 + 0.5
    V = torch.randn(layers, 1, H, n, D, generator=g)
    for li in range(layers):
        cache.update(K[li][:, :, :SYS], V[li][:, :, :SYS], li)
    replay = ForceKeepReplay(ref, layers, H, SYS, T, total, name="synthetic")
    prev = 0
    steps = []
    for f in sorted(set(frames) | {total}):
        for li in range(layers):
            cache.update(K[li][:, :, SYS + prev * T:SYS + f * T], V[li][:, :, SYS + prev * T:SYS + f * T], li)
        prev = f
        if f == total:
            steps.append((f, None))
            break
        current = torch.stack([layer.kept_positions() for layer in cache.layers])
        out = replay.step(f, current)
        if out is not None:
            cache.compress_forced(list(out[0]), T, recent)
        steps.append((f, None if out is None else out[0]))
    stats = replay.finish(torch.stack([layer.kept_positions() for layer in cache.layers]))
    assert stats["force_keep_ok"]
    return ref, final, K, V, steps


def _reference(layers, frames, total, keep, recent, seed):
    """A --dump_keep_steps dump (as a dict) whose step s, after frames[s], keeps `keep` frames' worth of tokens per
    head at random, always the last `recent` frames whole (the recent FP16 frames). Returns (ref, final [L, H, n])"""
    g = torch.Generator().manual_seed(seed)
    cur = torch.empty(layers, H, 0, dtype=torch.long)
    prev = 0
    masks, keep_n = [], []
    for f in frames:
        cur = torch.cat([cur, torch.arange(SYS + prev * T, SYS + f * T).expand(layers, H, -1)], dim=2)
        n = cur.shape[2]
        score = torch.rand(layers, H, n, generator=g)
        score[..., -recent * T:] = 2.0
        idx = score.topk(keep * T, dim=2).indices.sort(dim=2).values
        masks.append(torch.zeros(layers, H, n, dtype=torch.bool).scatter_(2, idx, True))
        keep_n.append(n)
        cur = cur.gather(2, idx)
        prev = f
    ref = {"keep_steps": True, "layers": np.arange(layers), "num_kv_heads": H, "system_size": SYS,
           "token_per_frame": T, "total_frames": total, "num_steps": len(frames),
           "step_frames_seen": np.array(frames), "step_keep_n": np.array(keep_n)}
    for s, m in enumerate(masks):
        ref[f"S{s}_keep"] = tfk.pack_keep_mask(m.numpy())
    final = torch.cat([cur, torch.arange(SYS + prev * T, SYS + total * T).expand(layers, H, -1)], dim=2)
    for li in range(layers):
        for h in range(H):
            ref[f"L{li}_H{h}_kv_idx"] = final[li, h].numpy().astype(np.int32)
    return ref, final


class TestMixedCompressForced(unittest.TestCase):
    def test_uniform_bits_equal_uniform_replay(self):
        """All-4 mixed == uniform KIVI replay, all-2 mixed == uniform OSCAR replay: every tensor and attention"""
        for bits, quantizer in ((4, "kivi"), (2, "oscar")):
            with self.subTest(bits=bits):
                uni, mix = _uniform(quantizer, bits, 2), _mixed(torch.full((2, H), bits), 2)
                _drive(uni, 2)
                _drive(mix, 2)
                q = torch.randn(1, 2 * H, 3, D, generator=torch.Generator().manual_seed(3))
                for li in range(2):
                    self.assertIsInstance(mix.layers[li], QuantKVLayer)
                    self.assertEqual(mix.layers[li].cache.quantizer, quantizer)
                    _assert_same_layer(self, uni.layers[li], mix.layers[li])
                    self.assertGreater(mix.layers[li].num_quant(), 0)
                    self.assertTrue(torch.equal(uni.layers[li].attend(q, 0.125), mix.layers[li].attend(q, 0.125)))
                self.assertEqual(uni.nbytes(), mix.nbytes())

    def test_red4_blue2_keeps_reference_tokens(self):
        """configs/layermix/red4_blue2.json: every layer / head keeps exactly the reference's tokens, 4-bit layers
        in KIVI with KIVI's recent FP16 frames (kivi_residual 18 = 3 frames), 2-bit layers in OSCAR with
        recent_fp16_frames (2), as the uniform replays of those formats"""
        layer_bits = load_layer_bits(RED4_BLUE2, 28)
        red = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 22, 24]
        self.assertEqual([li for li in range(28) if layer_bits[li] == 4], red)
        cache = _mixed(layer_bits_to_head_bits(layer_bits, H), 28, kivi_residual=18)
        ref, final, _, _, _ = _drive(cache, 28, ref_recent=3)
        stats = cache.stats()
        n_ref = [[len(ref[f"L{li}_H{h}_kv_idx"]) for h in range(H)] for li in range(28)]
        self.assertEqual(stats["retained_vision_tokens_per_kv_head"], n_ref)
        for li in range(28):
            layer = cache.layers[li]
            self.assertTrue(torch.equal(layer.kept_positions(), final[li]))
            self.assertEqual(layer.cache.quantizer, "kivi" if int(layer_bits[li]) == 4 else "oscar")
            # Recent FP16 frames of the last compression + the 2 frames after it
            self.assertEqual(layer.num_fp(), SYS + ((3 if int(layer_bits[li]) == 4 else 2) + 2) * T)
            self.assertEqual(layer.num_fp() + layer.num_quant(), SYS + final.shape[2])
        self.assertEqual(stats["n_heads_4bit"], 14 * H)

    def test_head_mixed_layers(self):
        """Layers with both widths (MixedKVLayer): each head group replays exactly like a uniform cache of its
        format holding only those heads"""
        head_bits = torch.tensor([[4, 2], [2, 4]])
        mix = _mixed(head_bits, 2)
        _, final, K, V, steps = _drive(mix, 2)
        rot = _rot(2)
        for li in range(2):
            layer = mix.layers[li]
            self.assertIsInstance(layer, MixedKVLayer)
            self.assertTrue(torch.equal(layer.kept_positions(), final[li]))
            for b, heads, group in layer.groups:
                with self.subTest(layer=li, bits=b):
                    self.assertEqual(heads.tolist(), (head_bits[li] == b).nonzero().flatten().tolist())
                    quantizer = "kivi" if b == 4 else "oscar"
                    kw = dict(KIVI) if b == 4 else {k: v[li:li + 1] for k, v in rot.items()}
                    uni = QuantizedKVCache(1, len(heads), D, b, SYS, quantizer=quantizer, use_flash=False,
                                           fp_elem_bytes=2, **kw)
                    prev = 0
                    uni.update(K[li][:, heads, :SYS], V[li][:, heads, :SYS], 0)
                    for f, keep in steps:
                        new = slice(SYS + prev * T, SYS + f * T)
                        uni.update(K[li][:, heads, new], V[li][:, heads, new], 0)
                        prev = f
                        if keep is not None:
                            uni.compress_forced([keep[li][heads]], T, 2)
                    _assert_same_layer(self, uni.layers[0], group)
                    self.assertGreater(group.num_quant(), 0)

    def test_mismatches(self):
        mix = _mixed(torch.tensor([[4, 2], [2, 4]]), 2)
        k = torch.randn(1, H, SYS + 5 * T, D)
        for li in range(2):
            mix.update(k, k, li)
        all_pos = torch.arange(SYS, SYS + 5 * T).expand(H, -1)
        good = torch.cat([all_pos[:, :2 * T], all_pos[:, -2 * T:]], dim=1)
        # A recent FP16 token that one head (the OSCAR head of layer 1) evicts
        bad = good.clone()
        bad[0, -1] = SYS + 2 * T
        bad = bad.sort(dim=1).values
        with self.assertRaisesRegex(ForceKeepMismatch, "last 2 frames"):
            mix.compress_forced([good, bad], T, 2)
        # A position not in the cache, wrong head count, wrong layer count
        missing = good.clone()
        missing[:, 0] = 0  # a system token, never a kept vision token
        with self.assertRaisesRegex(ForceKeepMismatch, "not in the cache"):
            mix.compress_forced([missing, good], T, 2)
        with self.assertRaises(ForceKeepMismatch):
            mix.compress_forced([good[:1], good], T, 2)
        with self.assertRaises(ForceKeepMismatch):
            mix.compress_forced([good], T, 2)
        # Head groups that keep different numbers of tokens
        mix = _mixed(torch.tensor([[4, 2], [2, 4]]), 2)
        for li in range(2):
            mix.update(k, k, li)
        group = mix.layers[0].groups[1][2]
        group.compress_forced(good[1:], T, 2)
        with self.assertRaisesRegex(ForceKeepMismatch, "head groups keep"):
            mix.layers[0].kept_positions()


def _mixed_snapshot(cache):
    """Clones of every stored tensor per (layer, KV head group) of a QuantizedKVCache / HeadMixKVCache"""
    out = {}
    for li in range(len(cache.layers)):
        groups = cache.head_groups(li) if isinstance(cache, HeadMixKVCache) else [(cache.bits, None, cache.layers[li])]
        for b, _, layer in groups:
            for name in ("fp_k", "fp_v", "k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos",
                         "k_mean", "k_std", "k_groups", "kivi_pending_scale", "kivi_pending_zero"):
                t = getattr(layer, name)
                if t is not None:
                    out[f"{li}.{b}.{name}"] = t.clone()
    return out


class TestTinyModelMixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory()
        from test_headmix import write_rotation_dir
        cls.rot_dir = write_rotation_dir(os.path.join(cls.tmp.name, "oscar"), 2, 64)
        cls.inputs, cls.sys_len, cls.T, cls.frames = tiny_inputs(frames=40)
        cls.ref_dir = os.path.join(cls.tmp.name, "ref")
        cls.item = {"question_id": "001-1", "video_name": "vid", "questions": "q"}
        ev = cls._make(dump_retained_tokens=True, dump_keep_steps=True, adaptive_pooling=True)
        cls._run(ev, cls.ref_dir)
        with np.load(os.path.join(cls.ref_dir, "retained_tokens", "001-1.npz")) as f:
            cls.ref = dict(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def _make(cls, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        if kw.get("kv_bits") in (2, "mixed"):
            kw.setdefault("oscar_rotation_dir", cls.rot_dir)
        if kw.get("kv_bits") == "mixed" or kw.get("kv_quantizer") == "kivi":
            kw.update(kivi_group_size=8, kivi_residual=12)
        ev = cls.Eval("tiny/Qwen2.5-VL-tiny", model=cls.model, processor=tfk.fake_processor(), **kw)
        ev.MAX_GEN_TOKENS = 3
        return ev

    @classmethod
    def _run(cls, ev, out_dir=None, generation_hook=None):
        """block_process; returns (cache snapshot before decoding, response, stats). generation_hook(cache, run)
        wraps the original _generation_stage call"""
        captured = {}
        original = ev._generation_stage

        def stage(inputs, past_key_values, position_ids_full):
            captured["cache"] = (_mixed_snapshot(past_key_values)
                                 if isinstance(past_key_values, (QuantizedKVCache, HeadMixKVCache))
                                 else tfk._snapshot(past_key_values))
            run = lambda: original(inputs, past_key_values, position_ids_full)  # noqa: E731
            return generation_hook(past_key_values, run) if generation_hook else run()

        ev._generation_stage = stage
        ev.last_stats, ev.last_retained, ev.retained_pending = {}, None, None
        if ev.force_keep_dir is not None:
            ev._load_force_ref(cls.item, True)
        response = ev.block_process(dict(cls.inputs))
        if ev.retained_pending is not None:
            ev.last_retained = ev._retained_tokens(*ev.retained_pending)
            ev.retained_pending = None
        if out_dir is not None:
            result = {"is_correct": True, "frame_count": cls.frames, "token_per_frame": cls.T,
                      "block_size": ev.block_size, "compress_frame_num": ev.compress_frame_num}
            ev._dump_retained(out_dir, cls.item, result)
        return captured["cache"], response, dict(ev.last_stats)

    def _n_ref(self):
        return [[len(self.ref[f"L{li}_H{h}_kv_idx"]) for h in range(2)] for li in range(2)]

    def test_uniform_bits_equal_uniform_replay(self):
        cases = ((4, {"kv_bits": 4, "kv_quantizer": "kivi"}), (2, {"kv_bits": 2, "kv_quantizer": "oscar"}))
        for bits, uniform in cases:
            with self.subTest(bits=bits):
                u_cache, u_resp, u_stats = self._run(self._make(force_keep_indices_from=self.ref_dir, **uniform))
                m_cache, m_resp, m_stats = self._run(self._make(force_keep_indices_from=self.ref_dir,
                                                                kv_bits="mixed", layer_bits=[bits, bits]))
                self.assertEqual(sorted(u_cache), sorted(m_cache))
                for name, t in u_cache.items():
                    self.assertTrue(torch.equal(m_cache[name], t), name)
                self.assertEqual(m_resp, u_resp)
                for key in ("force_keep_ok", "force_keep_steps", "force_keep_vision_tokens_per_head",
                            "force_keep_vision_tokens", "kv_bytes", "retained_vision_tokens_per_head",
                            "quant_tokens_per_head", "fp16_tokens", "gen_tokens"):
                    self.assertEqual(m_stats[key], u_stats[key], key)
                self.assertTrue(m_stats["force_keep_ok"])
                self.assertGreater(m_stats["quant_tokens_per_head"], 0)

    def test_layer_and_head_mixed_replay(self):
        for name, kw in (("layer [4, 2]", {"layer_bits": [4, 2]}), ("head [[4, 2], [2, 4]]",
                                                                    {"head_bits": [[4, 2], [2, 4]]})):
            with self.subTest(name):
                ev = self._make(force_keep_indices_from=self.ref_dir, kv_bits="mixed", **kw)
                _, _, stats = self._run(ev)
                self.assertTrue(stats["force_keep_ok"])
                self.assertEqual(stats["force_keep_steps"], int(self.ref["num_steps"]))
                self.assertEqual(stats["retained_vision_tokens_per_kv_head"], self._n_ref())
                self.assertEqual(stats["force_keep_vision_tokens_per_head"], len(self.ref["L0_H0_kv_idx"]))
                self.assertGreater(stats["quant_tokens_per_head_4bit"], 0)
                self.assertGreater(stats["quant_tokens_per_head_2bit"], 0)
                self.assertNotIn("kv_budget_ok", stats)
                config = ev.experiment_config("videomme")
                self.assertEqual(config["force_keep_indices_from"],
                                 os.path.abspath(os.path.join(self.ref_dir, "retained_tokens")))
                self.assertEqual(config["kv_bits"], "mixed")

    def test_layer_mixed_first_layer_equals_uniform_kivi(self):
        """Layer 0 is KIVI in both runs and sees the same inputs: its storage is the uniform replay's"""
        u_cache, _, _ = self._run(self._make(force_keep_indices_from=self.ref_dir, kv_bits=4, kv_quantizer="kivi"))
        m_cache, _, _ = self._run(self._make(force_keep_indices_from=self.ref_dir, kv_bits="mixed",
                                             layer_bits=[4, 2]))
        layer0 = [k for k in u_cache if k.startswith("0.")]
        self.assertTrue(layer0)
        for key in layer0:
            self.assertTrue(torch.equal(m_cache[key], u_cache[key]), key)
        self.assertIn("1.2.k_codes", m_cache)

    def test_mismatches(self):
        for kw in ({"compress_frame_num": 5}, {"block_size": 9}, {"recent_fp16_frames": 4}):
            with self.subTest(**kw):
                ev = self._make(force_keep_indices_from=self.ref_dir, kv_bits="mixed", layer_bits=[4, 2], **kw)
                with self.assertRaises(ForceKeepMismatch):
                    self._run(ev)
        with self.assertRaises(NotImplementedError):
            self._make(force_keep_indices_from=self.ref_dir, kv_bits="mixed", layer_bits=[4, 2],
                       dump_retained_tokens=True)

    def test_question_kv_stays_fp16(self):
        """Forced INT / mixed: _generation_stage appends the question and the generated tokens to the FP16 part
        only; no stored INT tensor changes and nothing is quantized during decoding"""
        n_inst = self.inputs["input_ids"].shape[1] - int(
            (self.inputs["input_ids"][0] == self.model.config.video_token_id).nonzero().max()) - 1
        for name, kw in (("int4 kivi", {"kv_bits": 4, "kv_quantizer": "kivi"}),
                         ("int2 oscar", {"kv_bits": 2, "kv_quantizer": "oscar"}),
                         ("mixed layer", {"kv_bits": "mixed", "layer_bits": [4, 2]}),
                         ("mixed head", {"kv_bits": "mixed", "head_bits": [[4, 2], [2, 4]]})):
            with self.subTest(name):
                seen = {}

                def hook(cache, run):
                    groups = [g for li in range(len(cache.layers)) for g in (
                        cache.head_groups(li) if isinstance(cache, HeadMixKVCache) else [(0, None, cache.layers[li])])]
                    seen["fp_before"] = [g[2].num_fp() for g in groups]
                    seen["quant_before"] = [g[2].num_quant() for g in groups]
                    before = _mixed_snapshot(cache)
                    forbidden = mock.patch.multiple(QuantKVLayer, _quantize=_fail, _forced_kivi_quantize=_fail,
                                                    compress=_fail, compress_forced=_fail)
                    with forbidden:
                        out = run()
                    after = _mixed_snapshot(cache)
                    for key, t in before.items():
                        if key.endswith(("fp_k", "fp_v")):
                            # The FP16 part only grows: its old rows are untouched
                            self.assertTrue(torch.equal(after[key][:, :, :t.shape[2]], t), key)
                        else:
                            self.assertTrue(torch.equal(after[key], t), key)
                    seen["fp_after"] = [g[2].num_fp() for g in groups]
                    seen["quant_after"] = [g[2].num_quant() for g in groups]
                    seen["dtype"] = {g[2].fp_k.dtype for g in groups}
                    return out

                ev = self._make(force_keep_indices_from=self.ref_dir, **kw)
                _, _, stats = self._run(ev, generation_hook=hook)
                self.assertGreater(min(seen["quant_before"]), 0)
                self.assertEqual(seen["quant_after"], seen["quant_before"])
                # Fed tokens: vision_end + question tokens (one forward), then every generated token but the last
                fed = n_inst + stats["gen_tokens"] - 1
                self.assertEqual([a - b for a, b in zip(seen["fp_after"], seen["fp_before"])],
                                 [fed] * len(seen["fp_before"]))
                self.assertEqual(seen["dtype"], {self.model.dtype})


def _fail(*args, **kwargs):
    raise AssertionError("quantization during decoding")


if __name__ == "__main__":
    unittest.main()
