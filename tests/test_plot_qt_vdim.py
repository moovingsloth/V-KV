"""Validate measured-data plotting inputs and aggregation; no plotting backend or checkpoint needed."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location(
    "plot_qt_vdim", Path(__file__).resolve().parents[1] / "scripts/plotting/plot_qt_vdim.py")
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


class TestPlotMath(unittest.TestCase):
    def test_attention_mass_is_preserved(self):
        values = np.arange(26, dtype=np.float32).reshape(2, 13)
        actual = plot.bin_keys(values, 5, 1)
        np.testing.assert_allclose(actual.sum(1), values.sum(1))
        self.assertEqual(actual.shape, (2, 5))

    def test_key_means_and_small_arrays(self):
        values = np.ones((13, 8), dtype=np.float32) * 3
        np.testing.assert_allclose(plot.bin_keys(values, 5, 0, mean=True), 3)
        np.testing.assert_array_equal(plot.bin_keys(values, 20, 0), values)
        with self.assertRaises(ValueError):
            plot.bin_keys(values, 0, 0)

    def test_pv_reconstruction_rejects_wrong_output(self):
        prob = np.array([[0.2, 0.3, 0.5]], dtype=np.float32)
        values = np.arange(12, dtype=np.float32).reshape(3, 4)
        check = plot.reconstruction_check(prob, values, prob @ values)
        self.assertEqual(check["relative_l2_error"], 0.0)
        with self.assertRaisesRegex(ValueError, "P @ V relative error"):
            plot.reconstruction_check(prob, values, np.zeros((1, 4)))

    def test_subset_provenance_and_probabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(gqa_group=2, kv_head=0, selection=dict(layer=2, head=1))
            (root / "meta.json").write_text(json.dumps(meta))
            prob = np.ones((3, 10), dtype=np.float16) / 10
            values = np.zeros((10, 4), dtype=np.float16)
            output = np.zeros((3, 4), dtype=np.float16)
            np.savez(root / "selected_qt_vdim.npz", prob=prob, v=values, attn_out=output)
            _, got, _, _ = plot.load_dump(root, 2, 1)
            np.testing.assert_array_equal(got, prob.astype(np.float32))
            with self.assertRaisesRegex(ValueError, "different layer or head"):
                plot.load_dump(root, 3, 1)
            with self.assertRaisesRegex(ValueError, "cached V head"):
                plot.load_dump(root, 2, 2)
            np.savez(root / "selected_qt_vdim.npz", prob=prob * 2, v=values, attn_out=output)
            with self.assertRaisesRegex(ValueError, "summing to one"):
                plot.load_dump(root, 2, 1)


if __name__ == "__main__":
    unittest.main()
