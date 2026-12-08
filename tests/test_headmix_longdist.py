"""
Tests for the "longdist" head-wise mixed-precision rule: scripts/calibration/headmix_dist_table.py, scripts/calibration/headmix_assign.py
--rule longdist and WAVE=longdist of scripts/eval/submit_headmix_eval.sh (DRY_RUN)

    python -m pytest tests/test_headmix_longdist.py -v
"""

import csv
import json
import os
import re
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts", "calibration")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import headmix_assign  # noqa: E402
import headmix_dist_table  # noqa: E402
from test_headmix import TEST_TMP  # noqa: E402
from test_headmix_submit import TestSubmitScripts  # noqa: E402

TABLE = os.path.join(ROOT, "data", "headmix", "avg_attn_dist_qheads_20261117.csv")


def _write_npy(d, label, arr):
    path = os.path.join(d, f"avg_attn_dist_heads_{label}.npy")
    np.save(path, arr.astype(np.float32))
    return path


class TestDistTable(unittest.TestCase):
    def test_grouping_and_means(self):
        # 2 layers x 6 query heads x 3 bins, 2 KV heads (3 query heads each)
        a = np.arange(36, dtype=np.float64).reshape(2, 6, 3)
        b = 2 * a
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            files = [_write_npy(d, "v1", a), _write_npy(d, "v2", b)]
            out = os.path.join(d, "t.csv")
            headmix_dist_table.main(["--npy", *files, "--out", out, "--num_kv_heads", "2"])
            rows = list(csv.DictReader(open(out)))
            self.assertEqual(len(rows), 12)
            r = rows[7]  # layer 1, q_head 1
            self.assertEqual((int(r["layer"]), int(r["q_head"]), int(r["kv_head"])), (1, 1, 0))
            self.assertAlmostEqual(float(r["dist_v1"]), a[1, 1].mean(), places=3)
            self.assertAlmostEqual(float(r["dist_mean"]), 1.5 * a[1, 1].mean(), places=3)
            self.assertEqual(int(rows[3]["kv_head"]), 1)
            meta = json.load(open(out + ".meta.json"))
            self.assertEqual(meta["axes"], ["layer", "query_head", "position_bin"])

    def test_refuses_mismatched_shapes(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            files = [_write_npy(d, "v1", np.ones((2, 6, 3))), _write_npy(d, "v2", np.ones((2, 4, 3)))]
            with self.assertRaises(SystemExit):
                headmix_dist_table.main(["--npy", *files, "--out", os.path.join(d, "t.csv"), "--num_kv_heads", "2"])


class TestLongdistAssign(unittest.TestCase):
    def _run(self, out_dir, table=TABLE):
        return headmix_assign.main(["--rule", "longdist", "--dist_table", table, "--out_dir", out_dir])

    def test_synthetic_rank(self):
        # 28 layers x 28 query heads; distance = flat KV head index -> rank = flat heads descending
        rng = np.random.default_rng(1)
        arr = np.zeros((28, 28, 4))
        for layer in range(28):
            for q in range(28):
                arr[layer, q] = layer * 4 + q // 7 + rng.uniform(-0.1, 0.1)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            table = os.path.join(d, "t.csv")
            headmix_dist_table.main(["--npy", _write_npy(d, "v", arr), "--out", table])
            self._run(os.path.join(d, "a"), table)
            for pct, k in ((25, 28), (50, 56), (75, 84)):
                a = json.load(open(os.path.join(d, "a", f"headmix_longdist{pct}.json")))
                self.assertEqual(a["heads_4bit"], list(range(112 - k, 112)))
                self.assertEqual(a["n_heads_4bit"], k)
                self.assertEqual(sum(row.count(4) for row in a["head_bits"]), k)
                self.assertEqual(a["rule"], "longdist")
            ranks = list(csv.DictReader(open(os.path.join(d, "a", "longdist_rank.csv"))))
            self.assertEqual([int(r["flat_head"]) for r in ranks], list(range(111, -1, -1)))

    def test_real_table(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            self.assertEqual(self._run(d), 0)
            prev = set()
            for pct, k, bits in ((25, 28, 2.5), (50, 56, 3.0), (75, 84, 3.5)):
                a = json.load(open(os.path.join(d, f"headmix_longdist{pct}.json")))
                self.assertEqual(len(a["heads_4bit"]), k)
                self.assertEqual(round(112 * a["ratio"]), k)
                self.assertAlmostEqual(a["avg_kv_bits"], bits)
                self.assertTrue(prev <= set(a["heads_4bit"]))  # nested: one ranking, three cut points
                prev = set(a["heads_4bit"])
                self.assertEqual(a["q_heads_per_kv_head"], 7)
            ranks = list(csv.DictReader(open(os.path.join(d, "longdist_rank.csv"))))
            self.assertEqual(len(ranks), 112)
            vals = [float(r["kv_dist_mean"]) for r in ranks]
            self.assertEqual(vals, sorted(vals, reverse=True))
            # KV-head value = mean of its 7 query heads' dist_mean
            rows = list(csv.DictReader(open(TABLE)))
            top = ranks[0]
            qs = [float(r["dist_mean"]) for r in rows
                  if r["layer"] == top["layer"] and r["kv_head"] == top["kv_head"]]
            self.assertEqual(len(qs), 7)
            self.assertAlmostEqual(np.mean(qs), float(top["kv_dist_mean"]), places=2)

    def test_existing_files(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            self._run(d)
            path = os.path.join(d, "headmix_longdist50.json")
            before = open(path).read()
            self.assertEqual(self._run(d), 0)  # same heads: kept
            self.assertEqual(open(path).read(), before)
            a = json.loads(before)
            a["heads_4bit"] = a["heads_4bit"][1:]
            open(path, "w").write(json.dumps(a))
            os.remove(os.path.join(d, "headmix_longdist25.json"))
            with self.assertRaises(SystemExit):
                self._run(d)
            self.assertFalse(os.path.exists(os.path.join(d, "headmix_longdist25.json")))  # nothing written


class TestLongdistSubmit(unittest.TestCase):
    # the scratch-repo helpers of test_headmix_submit (not subclassed: its tests would run twice)
    _repo = TestSubmitScripts._repo
    _submit = TestSubmitScripts._submit
    _cmds = TestSubmitScripts._cmds

    def test_longdist_wave(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               WAVE="longdist", DIST_TABLE=TABLE, ASSIGN_JOB="4242")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("(longdist) ", res.stdout)
            self.assertIn("--rule longdist --dist_table " + TABLE, res.stdout)
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 6)
            order = [(re.search(r"headmix_(\w+)\.json", c).group(1), re.search(r"DATASET=(\S+)", c).group(1))
                     for c in cmds]
            self.assertEqual(order, [(f"longdist{p}", b) for p in (50, 25, 75) for b in ("videomme", "mlvu")])
            for c in cmds:
                self.assertNotIn("--dependency", c)  # no wait on the assign job
                self.assertIn("--array=0-3 --ntasks=1 --gpus-per-task=1", c)
                self.assertIn("--nice=4000", c)
                self.assertIn("--kv_bits mixed --head_bits", c)
            self.assertIn(f"EXP_TAG=headmix_longdist50_videomme_6k_pool_{sha}", cmds[0])
            self.assertIn(f"EXP_TAG=headmix_longdist50_mlvu2156_6k_pool_{sha}", cmds[1])
            # WAVE=all is unchanged: no longdist run
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               DIST_TABLE=TABLE)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("headmix_longdist", res.stdout)
            self.assertEqual(len(self._cmds(res.stdout)), 12)
            # Missing table
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               WAVE="longdist", DIST_TABLE=os.path.join(d, "none.csv"))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no distance table", res.stderr)


if __name__ == "__main__":
    unittest.main()
