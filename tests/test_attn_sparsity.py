"""
Per-decode-step attention sparsity (--attn_sparsity_dir, attn_sparsity.py, docs/quantonly.md)

    python -m pytest tests/test_attn_sparsity.py -v

- mass_count / sparsity_of on hand-made distributions (one-hot, uniform, skewed, permuted, batched, mass 1).
- The quantized path's side computation (QuantKVLayer / MixedKVLayer.last_query_logits, tiled) gives the same logits
  as the dense (FP16 DynamicCache) computation over the same keys with the INT part dequantized, and its softmax
  times the values is attend()'s output: the probabilities the model uses.
- The attention wrapper reports dense and quantized layers to the recorder only while it is installed; the FP16 and
  INT paths give the same sparsity on the same (dequantized) keys; a layer that is never observed raises.
- Tiny Qwen2.5-VL: FP16 and forced INT4 runs with attn_sparsity_dir write <question_id>.npz with [steps, layers,
  heads] arrays, the right key counts per step, attn_sparsity_time_s; the answers do not change.
CPU only.
"""

import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vkv.quant_kv as quant_kv  # noqa: E402
import test_force_keep as tfk  # noqa: E402  (module import: unittest must not collect its tests twice)
from vkv.attn_sparsity import AttnSparsityRecorder, mass_count, sparsity_of  # noqa: E402
from vkv.quant_kv import HeadMixKVCache, QuantizedKVCache, dense_last_query_logits  # noqa: E402
from test_equal_bytes import random_rotations  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

H, HQ, D, SYS, T = 2, 4, 64, 3, 6


class TestMassCount(unittest.TestCase):
    def test_hand_made(self):
        one_hot = torch.zeros(50)
        one_hot[17] = 1.0
        s, k, n = sparsity_of(one_hot, 0.95)
        self.assertEqual((int(k), n), (1, 50))
        self.assertAlmostEqual(float(s), 1 - 1 / 50)
        # Uniform over 30: 28.5 keys' worth of mass -> 29 keys
        s, k, _ = sparsity_of(torch.full((30,), 1 / 30), 0.95)
        self.assertEqual(int(k), 29)
        self.assertAlmostEqual(float(s), 1 / 30)
        # Uniform over 10: 9.5 keys -> all 10, sparsity 0
        self.assertEqual(int(mass_count(torch.full((10,), 0.1), 0.95)), 10)
        skew = torch.tensor([0.04, 0.5, 0.16, 0.3])
        self.assertEqual(int(mass_count(skew, 0.95)), 3)  # 0.5 + 0.3 + 0.16 = 0.96
        self.assertEqual(int(mass_count(skew, 0.8)), 2)  # 0.5 + 0.3 >= 0.8
        self.assertEqual(int(mass_count(skew, 0.5)), 1)
        self.assertEqual(int(mass_count(skew, 0.97)), 4)
        self.assertEqual(int(mass_count(skew[torch.tensor([3, 1, 0, 2])], 0.95)), 3)  # order does not matter

    def test_batched_and_edges(self):
        g = torch.Generator().manual_seed(0)
        probs = torch.softmax(torch.randn(2, 3, 40, generator=g) * 3, dim=-1)
        k = mass_count(probs, 0.95)
        self.assertEqual(k.shape, (2, 3))
        for i in range(2):
            for j in range(3):
                p = sorted(probs[i, j].tolist(), reverse=True)
                expect = next(m for m in range(1, 41) if sum(p[:m]) >= 0.95)
                self.assertEqual(int(k[i, j]), expect)
        # mass 1: at most N even if the float sum stays just below 1
        self.assertLessEqual(int(mass_count(torch.full((7,), 1 / 7), 1.0)), 7)
        for bad in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                mass_count(probs, bad)


def _quant_cache(quantizer, bits, k_tile=7):
    kw = {"kivi_group_size": 8, "kivi_residual": 12} if quantizer == "kivi" else {}
    if quantizer == "oscar":
        kw.update(oscar_rot_k=random_rotations(1, D), oscar_rot_v=random_rotations(1, D, 1))
    return QuantizedKVCache(1, H, D, bits, SYS, quantizer=quantizer, use_flash=False, fp_elem_bytes=4,
                            k_tile=k_tile, **kw)


def _fill(cache, frames=8, keep_frames=5, recent=2, n_question=4, seed=0, layer=0):
    """System tokens + frames, one forced compression keeping keep_frames frames per head (always the recent
    ones), then n_question question tokens appended to the FP16 part. Returns (K, V) of everything appended"""
    g = torch.Generator().manual_seed(seed)
    n = SYS + frames * T
    K = torch.randn(1, H, n + n_question, D, generator=g) * 2 + 0.5
    V = torch.randn(1, H, n + n_question, D, generator=g)
    cache.update(K[:, :, :n], V[:, :, :n], layer)
    score = torch.rand(H, frames * T, generator=g)
    score[:, -recent * T:] = 2.0
    keep = score.topk(keep_frames * T, dim=1).indices.sort(dim=1).values + SYS
    cache.compress_forced([keep] if len(cache.layers) == 1 else [keep] * len(cache.layers), T, recent)
    cache.update(K[:, :, n:], V[:, :, n:], layer)
    return K, V


def _dense_keys(layer, dtype=torch.float32):
    """Keys / values [1, H, N, D] of a QuantKVLayer in last_query_logits' order: FP16 part, then the INT part"""
    if layer.num_quant() == 0:
        return layer.fp_k, layer.fp_v
    k_q, v_q = layer.dequant_range(0, layer.num_quant(), dtype)
    return torch.cat([layer.fp_k, k_q], dim=2), torch.cat([layer.fp_v, v_q], dim=2)


class TestQuantizedSideComputation(unittest.TestCase):
    def test_logits_and_probabilities(self):
        g = torch.Generator().manual_seed(1)
        query = torch.randn(1, HQ, 3, D, generator=g)
        scale = D ** -0.5
        for quantizer, bits in (("minmax", 4), ("kivi", 4), ("kivi", 2), ("oscar", 2)):
            with self.subTest(quantizer=quantizer, bits=bits):
                cache = _quant_cache(quantizer, bits)
                _fill(cache)
                layer = cache.layers[0]
                self.assertGreater(layer.num_quant(), cache.k_tile)  # several tiles
                logits = layer.last_query_logits(query, scale)
                k, v = _dense_keys(layer)
                self.assertEqual(tuple(logits.shape), (HQ, k.shape[2]))
                torch.testing.assert_close(logits, dense_last_query_logits(query, k, scale), rtol=1e-6, atol=1e-5)
                # softmax(logits) @ V is the model's attention output at the last query position
                probs = torch.softmax(logits, dim=-1)
                v_rep = v[0].repeat_interleave(HQ // H, dim=0)  # [HQ, N, D]
                expected = torch.einsum("hn,hnd->hd", probs, v_rep)
                torch.testing.assert_close(layer.attend(query, scale)[0, -1], expected, rtol=1e-4, atol=1e-5)

    def test_mixed_layer_groups(self):
        rot = {"oscar_rot_k": random_rotations(1, D), "oscar_rot_v": random_rotations(1, D, 1)}
        cache = HeadMixKVCache(1, H, D, torch.tensor([[4, 2]]), SYS, use_flash=False, fp_elem_bytes=4, k_tile=5,
                               kivi_group_size=8, kivi_residual=12, **rot)
        _fill(cache)
        layer = cache.layers[0]
        query = torch.randn(1, HQ, 2, D, generator=torch.Generator().manual_seed(2))
        parts = layer.last_query_logits(query, 0.125)
        self.assertEqual([q.tolist() for q, _ in parts], [[0, 1], [2, 3]])  # KV head 0 (4-bit), head 1 (2-bit)
        out = layer.attend(query, 0.125)[0, -1]
        for (bits, heads, group), (q_idx, logits) in zip(layer.groups, parts):
            k, v = _dense_keys(group)
            torch.testing.assert_close(logits, dense_last_query_logits(query[:, q_idx], k, 0.125),
                                       rtol=1e-6, atol=1e-5)
            expected = torch.einsum("hn,hnd->hd", torch.softmax(logits, -1), v[0].repeat_interleave(2, dim=0))
            torch.testing.assert_close(out[q_idx], expected, rtol=1e-4, atol=1e-5)


class TestRecorderAndWrapper(unittest.TestCase):
    def setUp(self):
        quant_kv.set_attn_observer(None)

    def tearDown(self):
        quant_kv.set_attn_observer(None)

    def test_fp16_and_quantized_paths_agree(self):
        """The same keys through the dense (DynamicCache) call and the quantized layer give the same sparsity"""
        calls = []

        def original(module, query, key, value, attention_mask, scaling=None, **kwargs):
            calls.append(module.layer_idx)
            return torch.zeros(1), None

        wrapped = quant_kv._wrap(original)
        cache = _quant_cache("kivi", 2)
        _fill(cache)
        layer = cache.layers[0]
        k, v = _dense_keys(layer)
        query = torch.randn(1, HQ, 4, D, generator=torch.Generator().manual_seed(3))
        module = types.SimpleNamespace(layer_idx=0, scaling=D ** -0.5)
        # Not recording: the observer is not called
        wrapped(module, query, k, v, None)
        rec = AttnSparsityRecorder(2, HQ, 0.9)
        rec.start()
        with self.assertRaises(RuntimeError):
            AttnSparsityRecorder(2, HQ).start()  # one observer at a time
        rec.begin_step()
        wrapped(module, query, k, v, None)  # layer 0: dense keys
        wrapped(types.SimpleNamespace(layer_idx=1, scaling=D ** -0.5), query, layer, layer, None)  # layer 1: INT
        rec.stop()
        self.assertIsNone(quant_kv.ATTN_OBSERVER)
        self.assertEqual(calls, [0, 0])  # the dense call still runs the original attention
        out = rec.arrays()
        self.assertEqual(out["sparsity"].shape, (1, 2, HQ))
        np.testing.assert_array_equal(out["k_mass"][0, 0], out["k_mass"][0, 1])
        np.testing.assert_array_equal(out["n_keys_head"][0], np.full((2, HQ), k.shape[2]))
        self.assertEqual(out["n_keys"].tolist(), [k.shape[2]])
        probs = torch.softmax(dense_last_query_logits(query, k, D ** -0.5), dim=-1)
        expect = 1 - mass_count(probs, 0.9).double() / k.shape[2]
        np.testing.assert_allclose(out["sparsity"][0, 0], expect.numpy().astype(np.float16))
        np.testing.assert_allclose(out["sparsity_head_mean"][0], out["sparsity"][0].astype(np.float32).mean(1),
                                   rtol=1e-3)
        self.assertGreater(rec.time_s, 0)
        # Without the observer, a sliding window is no concern
        wrapped(module, query, k, v, None, sliding_window=4)
        rec.start()
        rec.begin_step()
        with self.assertRaises(NotImplementedError):
            wrapped(module, query, k, v, None, sliding_window=4)
        rec.stop()

    def test_unobserved_layer_raises(self):
        rec = AttnSparsityRecorder(2, HQ)
        with self.assertRaises(RuntimeError):
            rec.arrays()  # no step
        rec.begin_step()
        rec.observe(0, lambda: torch.zeros(HQ, 5))
        with self.assertRaisesRegex(RuntimeError, r"layers \[1\]"):
            rec.arrays()
        with self.assertRaises(ValueError):
            AttnSparsityRecorder(2, HQ, mass=0)


class TestTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory()
        cls.inputs, cls.sys_len, cls.T, cls.frames = tiny_inputs(frames=40)
        cls.item = {"question_id": "001-1", "video_name": "vid", "questions": "q"}
        cls.ref_dir = os.path.join(cls.tmp.name, "ref")
        ev = cls._make(dump_retained_tokens=True, dump_keep_steps=True)
        cls.ref_response, cls.ref_stats = cls._run(ev)
        result = {"is_correct": True, "frame_count": cls.frames, "token_per_frame": cls.T, "block_size": 8,
                  "compress_frame_num": 6}
        ev._dump_retained(cls.ref_dir, cls.item, result)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        quant_kv.set_attn_observer(None)

    @classmethod
    def _make(cls, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        ev = cls.Eval("tiny/Qwen2.5-VL-tiny", model=cls.model, processor=tfk.fake_processor(), **kw)
        ev.MAX_GEN_TOKENS = 3
        return ev

    @classmethod
    def _run(cls, ev):
        ev.last_stats, ev.last_retained, ev.retained_pending = {}, None, None
        if ev.force_keep_dir is not None:
            ev._load_force_ref(cls.item, True)
        response = ev.block_process(dict(cls.inputs))
        if ev.retained_pending is not None:
            ev.last_retained = ev._retained_tokens(*ev.retained_pending)
            ev.retained_pending = None
        return response, dict(ev.last_stats)

    def test_runs_write_sparsity(self):
        n_inst = 1 + 4  # vision_end + tiny_inputs' 4 question tokens
        for name, kw in (("fp16", {}), ("int4 kivi forced", {"kv_bits": 4, "kv_quantizer": "kivi",
                                                             "kivi_group_size": 8, "kivi_residual": 12,
                                                             "force_keep_indices_from": self.ref_dir})):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                plain_response, plain_stats = self._run(self._make(**kw))
                self.assertNotIn("attn_sparsity_time_s", plain_stats)
                ev = self._make(attn_sparsity_dir=os.path.join(d, "sp"), attn_sparsity_mass=0.9, **kw)
                response, stats = self._run(ev)
                self.assertIsNone(quant_kv.ATTN_OBSERVER)
                self.assertEqual(response, plain_response)  # recording does not change the model's outputs
                ev._dump_sparsity(self.item, "cond-x")
                with np.load(os.path.join(d, "sp", "001-1.npz")) as f:
                    out = dict(f)
                S = stats["gen_tokens"]
                self.assertEqual((S, stats["attn_sparsity_steps"]), (3, 3))
                self.assertGreater(stats["attn_sparsity_time_s"], 0)
                self.assertEqual(out["sparsity"].shape, (S, 2, 4))
                self.assertEqual(out["sparsity"].dtype, np.float16)
                self.assertEqual(out["sparsity_head_mean"].shape, (S, 2))
                self.assertEqual(out["sparsity_head_mean"].dtype, np.float32)
                self.assertEqual(out["n_keys"].dtype, np.int32)
                self.assertTrue(((out["sparsity"] >= 0) & (out["sparsity"] < 1)).all())
                # Keys: the cache after prefill (system + kept vision tokens) + question tokens, then one per step
                n0 = stats["retained_tokens_per_head"] + n_inst
                self.assertEqual(out["n_keys"].tolist(), [n0, n0 + 1, n0 + 2])
                self.assertTrue((out["n_keys_head"] == out["n_keys"][:, None, None]).all())
                self.assertEqual(out["gen_token_ids"].tolist(), ev.last_generated_ids.tolist())
                self.assertEqual((str(out["video_name"]), str(out["question_id"]), str(out["condition"])),
                                 ("vid", "001-1", "cond-x"))
                self.assertAlmostEqual(float(out["mass"]), 0.9, places=6)
                config = ev.experiment_config("videomme")
                self.assertEqual(config["attn_sparsity_mass"], 0.9)
                self.assertNotIn("attn_sparsity_dir", self._make(**kw).experiment_config("videomme"))

    def test_options(self):
        with self.assertRaises(ValueError):
            self._make(attn_sparsity_dir="x", attn_sparsity_mass=1.5)
        from vkv.qwen_inference_ovu import build_parser
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertEqual((args.attn_sparsity_dir, args.attn_sparsity_mass), (None, 0.95))
        self.assertIsNone(self._make().sparsity)


if __name__ == "__main__":
    unittest.main()
