"""INT8 KIVI (2026-12-01 table row): --kv_bits 8 accepted, 8-bit codes round-trip, byte accounting, stats fields"""
import unittest

import torch

from quant_kv import QuantizedKVCache, kivi_token_bytes, pack_codes, unpack_codes, quantize_groups, dequantize_groups
from qwen_inference_ovu import build_parser


class TestKivi8(unittest.TestCase):
    def test_parser_accepts_8(self):
        args = build_parser().parse_args(["--dataset", "videomme", "--kv_bits", "8", "--kv_quantizer", "kivi", "--kivi_group_size", "64"])
        self.assertEqual(args.kv_bits, 8)
        self.assertEqual(args.kivi_group_size, 64)

    def test_pack_roundtrip_8bit(self):
        codes = torch.randint(0, 256, (3, 5, 128), dtype=torch.uint8)
        packed = pack_codes(codes, 8)
        self.assertEqual(packed.shape[-1], 128)  # one code per byte
        self.assertTrue(torch.equal(unpack_codes(packed, 8), codes))

    def test_quantize_error_smaller_than_4bit(self):
        torch.manual_seed(0)
        x = torch.randn(4, 256)
        err = {}
        for b in (4, 8):
            packed, scale, zero = quantize_groups(x, b, 64)
            y = dequantize_groups(packed, scale, zero, b, torch.float32, 64)
            err[b] = (y - x).abs().max().item()
        self.assertLess(err[8], err[4] / 8)

    def test_token_bytes_codes_double(self):
        b4, b8 = kivi_token_bytes(128, 4, 64), kivi_token_bytes(128, 8, 64)
        self.assertEqual(b8 - b4, 2 * 128 * 4 // 8)  # K and V codes: 64 more bytes each

    def test_cache_accepts_8_and_stats_fields(self):
        cache = QuantizedKVCache(28, 4, 128, 8, sys_len=0, quantizer="kivi", kivi_group_size=64)
        self.assertEqual(cache.bits, 8)
        self.assertEqual(cache.fp16_token_bytes, 57344)
        # stats(): per-layer FP16 bytes of the retained tokens, unequal counts per layer
        counts = [(10, 100), (10, 50)] + [(10, 0)] * 26
        for layer, (n_fp, n_q) in zip(cache.layers, counts):
            layer.num_fp = (lambda v: lambda: v)(n_fp)
            layer.num_quant = (lambda v: lambda: v)(n_q)
        cache.nbytes = lambda: 1_000_000
        st = cache.stats()
        expect = sum(a + b for a, b in counts) * 57344 // 28
        self.assertEqual(st["kv_bytes_if_fp16"], expect)
        self.assertAlmostEqual(st["compression_ratio"], expect / 1_000_000)
        self.assertEqual(st["retained_tokens_per_head"], 110)  # layer 0, as before
        with self.assertRaises(AssertionError):
            QuantizedKVCache(28, 4, 128, 3, sys_len=0, quantizer="kivi", kivi_group_size=64)


if __name__ == "__main__":
    unittest.main()
