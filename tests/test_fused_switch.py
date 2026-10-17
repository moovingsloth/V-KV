"""
Tests for the --fused switch (alias of --fused_kv_attn) of qwen_inference_ovu.py with the flag off

    python -m unittest tests.test_fused_switch -v

- CLI: --fused and --fused_kv_attn set the same option, off by default.
- Flag off: the experiment config and the cache statistics have no fused keys (same keys as before the merge), and
  the fused module is never imported; fused_kv_attn needs the INT KV path.
CPU only (the fused path itself: tests/test_fused_kernel.py on a GPU, scripts/fused_smoke.sbatch).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

FUSED_CONFIG_KEYS = {"fused_kv_attn", "fused_max_q", "fused_startup_s"}


class TestFusedSwitch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "kv_bits": 4, **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    def test_cli(self):
        from qwen_inference_ovu import build_parser
        base = ["--dataset", "videomme", "--model_path", "m"]
        self.assertFalse(build_parser().parse_args(base).fused_kv_attn)
        self.assertTrue(build_parser().parse_args(base + ["--fused"]).fused_kv_attn)
        self.assertTrue(build_parser().parse_args(base + ["--fused_kv_attn"]).fused_kv_attn)
        self.assertEqual(build_parser().parse_args(base).fused_max_q, 512)

    def test_flag_off_adds_nothing(self):
        for kw in ({}, {"kv_quantizer": "kivi", "kivi_residual": 24, "kivi_group_size": 64},
                   {"kv_quantizer": "kivi", "kivi_residual": 24, "kivi_group_size": 64, "equal_bytes": True}):
            with self.subTest(**kw):
                ev = self._evaluator(**kw)
                off = self._evaluator(fused_kv_attn=False, **kw)
                self.assertEqual(set(ev.experiment_config("videomme")), set(off.experiment_config("videomme")))
                self.assertFalse(FUSED_CONFIG_KEYS & set(off.experiment_config("videomme")))
                inputs, sys_len, T, n = tiny_inputs(frames=13, grid_h=8, grid_w=12)
                cache, _ = off._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, n)
                self.assertFalse(cache.fused_attn)
                self.assertNotIn("fused_aux_bytes", cache.stats())
        self.assertNotIn("fused_kv", sys.modules)

    def test_needs_int_kv(self):
        with self.assertRaises(ValueError):
            self._evaluator(kv_bits=16, fused_kv_attn=True)

    def test_needs_block_path(self):
        for kw in ({"block_size": -1}, {"compress_frame_num": 0}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                self._evaluator(fused_kv_attn=True, **kw)


if __name__ == "__main__":
    unittest.main()
