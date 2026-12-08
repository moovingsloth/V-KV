"""
configs/headmix_matched (scripts/calibration/headmix_matched_assign.py): head counts, mean bits, no overlap between the long and
short selections, nesting of the ranking, loadable by quant_kv.load_head_bits, reproducible from the committed table,
and consistency of the ranking source with the layermix long4 / short4 / red4_blue2 layers. CPU only.

    python -m pytest tests/test_headmix_matched.py -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "calibration"))

from vkv.quant_kv import load_head_bits  # noqa: E402
import headmix_matched_assign as hma  # noqa: E402

CFG = os.path.join(ROOT, "configs", "headmix_matched")
TABLE = os.path.join(ROOT, "data", "headmix", "avg_attn_dist_qheads_20261117.csv")
CONDS = {"long16": 16, "short16": 16, "rand16_seed0": 16, "long56": 56, "short56": 56, "rand56_seed0": 56}


def heads(cond):
    with open(os.path.join(CFG, f"{cond}.json")) as f:
        return {tuple(h) for h in json.load(f)["high_bit_heads"]}


class TestHeadmixMatched(unittest.TestCase):
    def test_counts_and_mean_bits(self):
        for cond, n in CONDS.items():
            bits = load_head_bits(os.path.join(CFG, f"{cond}.json"), 28, 4)
            self.assertEqual(int((bits == 4).sum()), n, cond)
            self.assertEqual(int((bits == 2).sum()), 112 - n, cond)
            self.assertAlmostEqual(float(bits.float().mean()), (4 * n + 2 * (112 - n)) / 112, places=6)
            self.assertEqual(len(heads(cond)), n)
            self.assertEqual({(int(l), int(k)) for l, k in (bits == 4).nonzero().tolist()}, heads(cond))
        self.assertAlmostEqual((4 * 16 + 2 * 96) / 112, 2.2857, places=4)  # = 4 of 28 layers at 4 bits

    def test_long_short_disjoint_and_nested(self):
        for n in (16, 56):
            self.assertFalse(heads(f"long{n}") & heads(f"short{n}"))
        self.assertTrue(heads("long16") <= heads("long56"))
        self.assertTrue(heads("short16") <= heads("short56"))

    def test_rank_order(self):
        scores = hma.kv_head_scores(TABLE, "dist_slot01_mlvu")
        rank = hma.ranking(scores)
        lo = min(scores[h] for h in heads("long16"))
        self.assertTrue(all(scores[h] <= lo for h in set(scores) - heads("long16")))
        hi = max(scores[h] for h in heads("short16"))
        self.assertTrue(all(scores[h] >= hi for h in set(scores) - heads("short16")))
        self.assertEqual(len(rank), 112)

    def test_same_source_as_layer_conditions(self):
        """per-layer mean of the column ranks layers like configs/layermix long4 / short4 / red4_blue2"""
        scores = hma.kv_head_scores(TABLE, "dist_slot01_mlvu")
        layer = {l: sum(scores[(l, k)] for k in range(4)) / 4 for l in range(28)}
        order = sorted(layer, key=lambda l: -layer[l])
        with open(os.path.join(ROOT, "configs", "layermix", "long4.json")) as f:
            self.assertEqual(sorted(order[:4]), json.load(f)["high_bit_layers"])
        with open(os.path.join(ROOT, "configs", "layermix", "short4.json")) as f:
            self.assertEqual(sorted(order[-4:]), json.load(f)["high_bit_layers"])
        self.assertEqual(sorted(order[:14]), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 22, 24])

    def test_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "calibration", "headmix_matched_assign.py"),
                            "--dist_table", TABLE, "--out_dir", d], check=True, capture_output=True)
            for cond in CONDS:
                with open(os.path.join(d, f"{cond}.json")) as a, open(os.path.join(CFG, f"{cond}.json")) as b:
                    self.assertEqual(json.load(a)["head_bits"], json.load(b)["head_bits"], cond)


if __name__ == "__main__":
    unittest.main()
