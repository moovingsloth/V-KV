"""Numerical checks for the standalone token-position analysis, without loading a checkpoint."""

import importlib.util
from pathlib import Path
import unittest

import torch


spec = importlib.util.spec_from_file_location(
    "tokpos_aux", Path(__file__).resolve().parents[1] / "scripts/analysis/tokpos_aux.py")
aux = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aux)


class TestTokenPositionMath(unittest.TestCase):
    def test_adjacent_cosine(self):
        x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, -3.0]]])
        actual = aux.adj_cos(x, 2, 2)
        torch.testing.assert_close(actual, torch.tensor([[1.0, -1.0]]))

    def test_quantization_error_and_partial_key_group(self):
        torch.manual_seed(2)
        x = torch.randn(2, 13, 8)
        for bits in (2, 4, 8):
            keys = aux.fq_keys(x, bits, 4)
            values = aux.fq_values(x, bits, 4)
            self.assertEqual(keys.shape, x.shape)
            self.assertEqual(values.shape, x.shape)
            for start in range(0, x.shape[1], 4):
                block = x[:, start:start + 4]
                bound = (block.amax(1) - block.amin(1)) / (2 * ((1 << bits) - 1))
                self.assertTrue(bool(((keys[:, start:start + 4] - block).abs() <= bound[:, None] + 1e-6).all()))
            groups = x.reshape(2, 13, 2, 4)
            bound = (groups.amax(-1) - groups.amin(-1)) / (2 * ((1 << bits) - 1))
            self.assertTrue(bool(((values - x).abs().reshape_as(groups) <= bound[..., None] + 1e-6).all()))

    def test_invalid_quantization_settings(self):
        x = torch.zeros(1, 3, 8)
        for bits, group in ((0, 4), (3, 4), (4, 0)):
            for quantize in (aux.fq_keys, aux.fq_values):
                with self.assertRaises(ValueError):
                    quantize(x, bits, group)
        with self.assertRaises(ValueError):
            aux.fq_values(x, 4, 3)


if __name__ == "__main__":
    unittest.main()
