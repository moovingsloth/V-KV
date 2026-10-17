"""
Tests for --kept_kv_bits: InfiniPot-V's FP16 eviction keeps the same tokens, stored in INT4 / INT2
(quant_kv.KeptKVQuantizer, kvcache_utils.process_kv_cache(quantizer=...))

    python -m unittest discover -s tests -v
"""

import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kvcache_utils import process_kv_cache  # noqa: E402
from quant_kv import KeptKVQuantizer, QuantizedKVCache, key_channel_stats, quant_token_bytes  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402


def _past(keys, values):
    layer = types.SimpleNamespace(keys=keys.clone(), values=values.clone())
    past = types.SimpleNamespace(layers=[layer], get_seq_length=lambda: layer.keys.shape[2])
    model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[0])),
                                  config=types.SimpleNamespace())
    return past, model


def _random_kv(H, n, D, seed):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn(1, H, n, D, generator=g) * 2 + 0.5
    values = torch.randn(1, H, n, D, generator=g) * torch.rand(1, H, n, 1, generator=g)
    return keys, values


class TestKeptKVQuantizer(unittest.TestCase):
    T, sys_len, H, D, C = 6, 3, 2, 128, 6

    def _compress(self, past, model, quantizer):
        return process_kv_cache(past, model, self.sys_len, 0, self.T, self.C, method="infinipot-v",
                                tar_ratio=0.5, query_ratio=0.25, quantizer=quantizer)

    def test_roundtrip_matches_int_cache(self):
        """The simulated values are exactly what QuantizedKVCache stores and dequantizes for attention"""
        k, v = _random_kv(self.H, 40, self.D, 1)
        for bits in (4, 2):
            q = KeptKVQuantizer(1, bits)
            q.k_mean[0], q.k_std[0] = key_channel_stats(k)
            k_hat, v_hat = q._roundtrip(0, k, v)

            cache = QuantizedKVCache(1, self.H, self.D, bits, sys_len=0, use_flash=False)
            layer = cache.layers[0]
            layer.k_mean, layer.k_std = q.k_mean[0], q.k_std[0]
            (layer.k_codes, layer.k_scale, layer.k_zero,
             layer.v_codes, layer.v_scale, layer.v_zero) = layer._quantize(k, v)
            k_ref, v_ref = layer.dequant_range(0, 40, k.dtype)
            self.assertTrue(torch.equal(k_hat, k_ref))
            self.assertTrue(torch.equal(v_hat, v_ref))
            self.assertGreater((k_hat - k).abs().max().item(), 0)

    def test_same_selection_as_fp16(self):
        """The first compression keeps the same tokens as FP16 eviction, each replaced by its INT round trip"""
        keys, values = _random_kv(self.H, self.sys_len + 8 * self.T, self.D, 2)
        past16, model = _past(keys, values)
        self._compress(past16, model, None)
        pastq, _ = _past(keys, values)
        q = KeptKVQuantizer(1, 4)
        self._compress(pastq, model, q)

        s = self.sys_len
        self.assertEqual(pastq.layers[0].keys.shape, past16.layers[0].keys.shape)
        self.assertEqual(q.n_quant[0], self.C * self.T)
        # System tokens untouched
        self.assertTrue(torch.equal(pastq.layers[0].keys[:, :, :s], keys[:, :, :s]))
        k_hat, v_hat = q._roundtrip(0, past16.layers[0].keys[:, :, s:], past16.layers[0].values[:, :, s:])
        self.assertTrue(torch.equal(pastq.layers[0].keys[:, :, s:], k_hat))
        self.assertTrue(torch.equal(pastq.layers[0].values[:, :, s:], v_hat))

    def test_no_requantization(self):
        """Tokens kept again by a later compression are not quantized a second time"""
        s, T, C = self.sys_len, self.T, self.C
        keys, values = _random_kv(self.H, s + 8 * T, self.D, 3)
        past, model = _past(keys, values)
        q = KeptKVQuantizer(1, 4)
        self._compress(past, model, q)
        stored_k = past.layers[0].keys[:, :, s:].clone()
        stored_v = past.layers[0].values[:, :, s:].clone()
        mean = q.k_mean[0].clone()

        new_k, new_v = _random_kv(self.H, 2 * T, self.D, 4)
        layer = past.layers[0]
        layer.keys = torch.cat([layer.keys, new_k], dim=2)
        layer.values = torch.cat([layer.values, new_v], dim=2)
        cand_k = layer.keys[:, :, s:].clone()
        self._compress(past, model, q)
        self.assertTrue(torch.equal(q.k_mean[0], mean))  # statistics fixed at the first quantization

        kept_k, kept_v = past.layers[0].keys[0, :, s:], past.layers[0].values[0, :, s:]
        n_old = stored_k.shape[2]
        for h in range(self.H):
            idx = (kept_k[h].unsqueeze(1) == cand_k[0, h].unsqueeze(0)).all(-1)
            old = idx[:, :n_old].any(-1)
            # Old tokens survive bit for bit; new ones were quantized (no exact match among candidates)
            self.assertGreater(int(old.sum()), 0)
            for i in old.nonzero().flatten().tolist():
                j = int(idx[i, :n_old].float().argmax())
                self.assertTrue(torch.equal(kept_k[h, i], stored_k[0, h, j]))
                self.assertTrue(torch.equal(kept_v[h, i], stored_v[0, h, j]))
            self.assertFalse(bool(idx[~old].any()))
        self.assertEqual(q.n_quant[0], C * T)

    def test_finalize_and_bytes(self):
        s, T = self.sys_len, self.T
        keys, values = _random_kv(self.H, s + 8 * T, self.D, 5)
        past, model = _past(keys, values)
        q = KeptKVQuantizer(1, 4)
        self._compress(past, model, q)
        new_k, new_v = _random_kv(self.H, 2 * T, self.D, 6)
        layer = past.layers[0]
        layer.keys = torch.cat([layer.keys, new_k], dim=2)
        layer.values = torch.cat([layer.values, new_v], dim=2)
        before = layer.keys.clone()
        q.finalize(past, s)
        n_vis = (self.C + 2) * T
        self.assertEqual(q.n_quant[0], n_vis)
        self.assertTrue(torch.equal(layer.keys[:, :, :s + self.C * T], before[:, :, :s + self.C * T]))
        k_hat, _ = q._roundtrip(0, new_k, new_v)
        self.assertTrue(torch.equal(layer.keys[:, :, s + self.C * T:], k_hat))

        past.layers[0].keys = past.layers[0].keys.contiguous()
        stats = q.stats(past, s)
        tok = quant_token_bytes(self.D, 4, with_position=False)
        self.assertEqual(tok, 144)
        expected = 2 * self.H * s * self.D * 4 + self.H * n_vis * tok + 2 * self.H * self.D * 2
        self.assertEqual(stats["kv_bytes"], expected)
        self.assertEqual(stats["quant_tokens_per_head"], n_vis)
        self.assertEqual(stats["retained_vision_tokens_per_head"], n_vis)
        self.assertEqual(stats["kv_bytes_if_fp16"], 2 * self.H * (s + n_vis) * self.D * 4)


class TestKeptKVEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    def test_prefill_keeps_fp16_token_count(self):
        from transformers import DynamicCache
        inputs, sys_len, T, frames = tiny_inputs(frames=30)
        args = (inputs, inputs["input_ids"])
        ev16 = self._evaluator()
        past16, _ = ev16._block_wise_prefill(*args, DynamicCache(), sys_len, 5, T, frames * T, frames)
        ev4 = self._evaluator(kept_kv_bits=4)
        q = KeptKVQuantizer(len(past16.layers), 4)
        past4, _ = ev4._block_wise_prefill(*args, DynamicCache(), sys_len, 5, T, frames * T, frames, quantizer=q)
        n_cached = past16.layers[0].keys.shape[2]
        self.assertEqual(past4.layers[0].keys.shape[2], n_cached)
        # Compressed tokens are INT, the last block is not yet
        self.assertEqual(q.n_quant, [6 * T] * len(past4.layers))
        q.finalize(past4, sys_len)
        self.assertEqual(q.n_quant, [n_cached - sys_len] * len(past4.layers))
        for l4, l16 in zip(past4.layers, past16.layers):
            self.assertTrue(torch.equal(l4.keys[:, :, :sys_len], l16.keys[:, :, :sys_len]))
        stats = q.stats(past4, sys_len)
        self.assertLess(stats["kv_bytes"], 0.5 * stats["kv_bytes_if_fp16"])

    def test_invalid_combinations(self):
        with self.assertRaises(ValueError):
            self._evaluator(kept_kv_bits=3)
        with self.assertRaises(ValueError):
            self._evaluator(kept_kv_bits=4, kv_bits=4)
        with self.assertRaises(ValueError):  # both quantize the FP16 eviction path
            self._evaluator(kept_kv_bits=4, fake_quant_bits=2)
        with self.assertRaises(NotImplementedError):  # KeptKVQuantizer is minmax only (oscar: real storage)
            self._evaluator(kept_kv_bits=4, kv_quantizer="oscar", oscar_rotation_dir="unused",
                            kept_kv_storage="simulated")
        self.assertEqual(self._evaluator(kept_kv_bits=4).experiment_config("videomme")["kv_quantizer"], "minmax")
        self._evaluator(kept_kv_bits=4, adaptive_pooling=True)  # pooling works: the FP16 selection is unchanged


if __name__ == "__main__":
    unittest.main()
