"""
Tests for equal bytes (--equal_bytes, QuantKVLayer.kept_all_bytes, QuantizedKVCache.fill_recent_frames)

    python -m pytest tests/test_equal_bytes.py -v

- kept_all_bytes is the exact nbytes() of a compression that keeps every candidate (minmax with key statistics,
  OSCAR, KIVI g32 / g64) and exceeds the target exactly when compress() evicts.
- fill_recent_frames: unchanged when the compression evicts; otherwise extra FP16 frames up to the fill bytes, no
  token evicted.
- Prefill: equal_bytes keeps the same tokens as without it, ends closer to budget_pre (within one frame of it) where
  the last compression kept everything, fills only right before the final block, keeps the budgets; config / CLI.
CPU only.
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import QuantizedKVCache  # noqa: E402
from test_kivi import _stream  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

H, D, SYS, T = 2, 64, 3, 8


def random_rotations(num_layers, head_dim, seed=0):
    """As in test_oscar (which needs the third_party/OSCAR submodule)"""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


def _cache(quantizer, layers=2, bits=4, **kw):
    if quantizer == "oscar":
        kw.update(oscar_rot_k=random_rotations(layers, D), oscar_rot_v=random_rotations(layers, D, 1))
    if quantizer == "kivi":
        kw.setdefault("kivi_residual", T)
    return QuantizedKVCache(layers, H, D, bits, SYS, quantizer=quantizer, use_flash=False, fp_elem_bytes=2, **kw)


def _feed(cache, k, v):
    for l in range(len(cache.layers)):
        cache.update(k, v, l)


def _kept_positions(cache):
    """Sorted global positions every head keeps (stored and FP16), per layer"""
    out = []
    for layer in cache.layers:
        fp = layer.fp_positions().view(1, 1, -1).expand(1, H, -1)
        pos = fp if layer.pos is None else torch.cat([layer.pos.long(), fp.long()], dim=2)
        out.append(pos.sort(dim=2).values)
    return out


CASES = [("minmax", {}), ("oscar", {}), ("kivi", {}), ("kivi", {"kivi_group_size": 64})]


class TestKeptAllBytes(unittest.TestCase):
    def test_exact_and_eviction_threshold(self):
        k, v = _stream(H, SYS + 40 * T, D, 1)
        for quantizer, kw in CASES:
            for bits in (4, 2):
                for stored in (False, True):  # first compression (fixes key statistics) / with stored tokens
                    def make():
                        cache = _cache(quantizer, bits=bits, **kw)
                        _feed(cache, k[:, :, :SYS + 24 * T], v[:, :, :SYS + 24 * T])
                        if stored:
                            cache.compress(cache.nbytes() // 2, T, 2, "infinipot-v", 0.25)
                            _feed(cache, k[:, :, SYS + 24 * T:], v[:, :, SYS + 24 * T:])
                        return cache
                    for recent in (2, 5):
                        with self.subTest(quantizer=quantizer, bits=bits, stored=stored, recent=recent, **kw):
                            cache = make()
                            predicted = [l.kept_all_bytes(T, recent) for l in cache.layers]
                            n_all = cache.layers[0].num_quant() + cache.layers[0].num_fp()
                            self.assertEqual(len(set(predicted)), 1)
                            per_layer = predicted[0]
                            # The exact target keeps every token at those bytes; one byte less evicts
                            self.assertTrue(cache.compress(per_layer * len(cache.layers), T, recent, "infinipot-v",
                                                           0.25))
                            for l in cache.layers:
                                self.assertEqual(l.nbytes(), per_layer)
                                self.assertEqual(l.num_quant() + l.num_fp(), n_all)
                            short = make()
                            short.compress((per_layer - 1) * len(short.layers), T, recent, "infinipot-v", 0.25)
                            self.assertLess(short.layers[0].num_quant() + short.layers[0].num_fp(), n_all)

    def test_nothing_to_compress(self):
        cache = _cache("minmax")
        _feed(cache, *_stream(H, SYS + 3 * T, D, 2))
        self.assertEqual(cache.layers[0].kept_all_bytes(T, 3), cache.layers[0].nbytes())


class TestFillRecentFrames(unittest.TestCase):
    def test_unchanged_when_evicting(self):
        for quantizer, kw in CASES:
            cache = _cache(quantizer, **kw)
            _feed(cache, *_stream(H, SYS + 30 * T, D, 3))
            short = cache.layers[0].kept_all_bytes(T, 2) * len(cache.layers) - 1
            self.assertEqual(cache.fill_recent_frames(short, T, 2), 2)

    def test_fills_without_evicting(self):
        for quantizer, kw in CASES:
            with self.subTest(quantizer=quantizer, **kw):
                cache = _cache(quantizer, **kw)
                _feed(cache, *_stream(H, SYS + 30 * T, D, 4))
                layers = len(cache.layers)
                base = cache.layers[0].kept_all_bytes(T, 2)
                fill = (base + (cache.layers[0].nbytes() - base) // 2) * layers
                recent = cache.fill_recent_frames(fill, T, 2)
                self.assertGreater(recent, 2)
                self.assertLessEqual(cache.layers[0].kept_all_bytes(T, recent), fill // layers)
                self.assertGreater(cache.layers[0].kept_all_bytes(T, recent + 1), fill // layers)
                n_all = cache.layers[0].num_fp() + cache.layers[0].num_quant()
                self.assertTrue(cache.compress(fill, T, recent, "infinipot-v", 0.25))
                self.assertLessEqual(cache.nbytes(), fill)
                self.assertGreater(cache.nbytes(), base * layers)
                for l in cache.layers:
                    self.assertEqual(l.num_fp() + l.num_quant(), n_all)
                    self.assertGreaterEqual(l.num_fp() - SYS - l.fp_carry, recent * T)


class TestEqualBytesPrefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "kv_bits": 4, **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    def _run(self, frames, **kw):
        inputs, sys_len, T_, n = tiny_inputs(frames=frames, grid_h=8, grid_w=12)  # 24 tokens per frame
        ev = self._evaluator(**kw)
        cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T_, n)
        return ev, cache, T_

    def test_same_tokens_more_bytes(self):
        quant = [{}, {"kv_quantizer": "kivi", "kivi_residual": 24}, {"kv_quantizer": "kivi", "kivi_residual": 24,
                                                                     "kivi_group_size": 64}]
        for frames in (10, 13, 40):  # all kept at the last compression (10, 13) / evicting before it (40)
            for kw in quant:
                with self.subTest(frames=frames, **kw):
                    ev0, base, T_ = self._run(frames, **kw)
                    ev1, filled, _ = self._run(frames, equal_bytes=True, **kw)
                    for a, b in zip(_kept_positions(base), _kept_positions(filled)):
                        self.assertTrue(torch.equal(a, b))
                    log = ev1.last_block_log
                    pre = log[0]["budget_pre"]
                    for e in log:
                        self.assertLessEqual(e["bytes_after_insert"], pre)
                        if e["compressed"]:
                            self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
                    fills = [i for i, e in enumerate(log) if e.get("fp16_fill_frames", 0) > 0]
                    self.assertGreaterEqual(filled.nbytes(), base.nbytes())
                    # FP16 grows by whole frames, KIVI's quantized part by whole key groups
                    step = max(T_, filled.group_size if filled.quantizer == "kivi" else 0)
                    if base.nbytes() < pre - step * filled.fp16_token_bytes:
                        self.assertEqual(fills, [len(log) - 1])  # only right before the final block
                        self.assertGreater(filled.nbytes(), pre - step * filled.fp16_token_bytes)
                    # Selections of the evicting compressions are unchanged: identical logs up to the fill
                    for e0, e1 in zip(ev0.last_block_log, log):
                        if e1.get("fp16_fill_frames", 0):
                            break
                        self.assertEqual(e0.get("bytes_after_compress"), e1.get("bytes_after_compress"))

    def test_fill_happens(self):
        ev, cache, T_ = self._run(10, equal_bytes=True)
        self.assertGreater(ev.last_block_log[-1]["fp16_fill_frames"], 0)

    def test_config_and_validation(self):
        self.assertTrue(self._evaluator(equal_bytes=True).experiment_config("videomme")["equal_bytes"])
        self.assertNotIn("equal_bytes", self._evaluator().experiment_config("videomme"))
        with self.assertRaises(ValueError):
            self._evaluator(kv_bits=16, equal_bytes=True)

    def test_cli(self):
        from vkv.qwen_inference_ovu import build_parser
        base = ["--dataset", "videomme", "--model_path", "m"]
        self.assertFalse(build_parser().parse_args(base).equal_bytes)
        self.assertTrue(build_parser().parse_args(base + ["--equal_bytes"]).equal_bytes)
        # argparse: the last of a repeated option wins (submit_dev_queue.sh EXTRA_ARGS after PAPER's --tar_ratio)
        args = build_parser().parse_args(base + ["--tar_ratio", "0.5", "--tar_ratio", "0.25"])
        self.assertEqual(args.tar_ratio, 0.25)


if __name__ == "__main__":
    unittest.main()
