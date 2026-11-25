"""
KVTuner reproduction (PLAN.md, scripts/kvtuner_search.py): 1-D DBSCAN, the cluster-respecting selection, the search
on a synthetic table and on the real headmix sensitivity table (deterministic, equal to the committed
configs/kvtuner/kvtuner_3p71.json), and scripts/submit_layermix_eval.sh DRY_RUN with BUDGET / EXCLUDE / WORKERS.

    TMPDIR=/data/dlehddnjs245/tmp/pytmp python -m unittest tests.test_kvtuner -v

CPU only; the real-table tests skip when the csv is absent, the submitter tests when tracked files are modified.
"""

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from kvtuner_search import dbscan_1d, main, search, select_low_layers  # noqa: E402

TEST_TMP = os.environ.get("TMPDIR") or os.path.join(ROOT, ".tmp")
os.makedirs(TEST_TMP, exist_ok=True)
REAL_CSV = ("/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity/"
            "sensitivity_table.csv")
CONFIG = os.path.join(ROOT, "configs", "kvtuner", "kvtuner_3p71.json")


def write_table(path, per_layer, drop=None, nan_at=None):
    """28 x 4 rows; each KV head gets per_layer[ly] / 4 so that s_l = per_layer[ly]"""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "kv_head", "attn_out_rel_mean"])
        for ly, s in enumerate(per_layer):
            for h in range(4):
                if (ly, h) == drop:
                    continue
                w.writerow([ly, h, "nan" if (ly, h) == nan_at else repr(s / 4)])


class TestDBSCAN(unittest.TestCase):
    def test_chain_is_one_cluster(self):
        self.assertEqual(dbscan_1d([0.0, 0.04, 0.08, 0.12, 1.0], 0.05, 2), [0, 0, 0, 0, -1])

    def test_two_clusters_and_noise(self):
        self.assertEqual(dbscan_1d([0.9, 0.0, 0.5, 0.03, 0.52], 0.05, 2), [-1, 0, 1, 0, 1])

    def test_border_points_join_without_expanding(self):
        # min_samples 4: 0.065 is a border point of the cluster (3 neighbors), so 0.11 (reachable only through it)
        # stays noise
        self.assertEqual(dbscan_1d([0.0, 0.005, 0.01, 0.02, 0.065, 0.11], 0.05, 4), [0, 0, 0, 0, 0, -1])


class TestSelection(unittest.TestCase):
    def test_whole_clusters(self):
        sens = [0.1, 0.1, 0.11, 0.11, 0.5]
        self.assertEqual(select_low_layers(sens, [0, 0, 1, 1, -1], 4), ([0, 1, 2, 3], None))

    def test_split_cluster_least_sensitive_members(self):
        # cluster 0 = {0, 1, 2} cannot fit whole into 2 slots: noise layer 3 + the least sensitive of cluster 0
        sens = [0.2, 0.1, 0.3, 0.05, 0.9]
        self.assertEqual(select_low_layers(sens, [0, 0, 0, -1, -1], 2), ([1, 3], 0))

    def test_cluster_not_split_when_noise_is_cheaper(self):
        sens = [0.2, 0.25, 0.3, 0.01, 0.02]
        self.assertEqual(select_low_layers(sens, [0, 0, 0, -1, -1], 2), ([3, 4], None))

    def test_tie_breaks_to_smallest_layers(self):
        self.assertEqual(select_low_layers([0.1] * 6, [-1] * 6, 2), ([0, 1], None))


class TestSearchSynthetic(unittest.TestCase):
    def test_search_and_failures(self):
        per_layer = [0.5 + 0.02 * ly for ly in range(28)]
        per_layer[5], per_layer[9], per_layer[20], per_layer[27] = 0.01, 0.02, 0.03, 0.015
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "t.csv")
            write_table(path, per_layer)
            cfg = search(path)
            self.assertEqual(cfg["low_bit_layers"], [5, 9, 20, 27])
            self.assertEqual(cfg["layer_bits"].count(2), 4)
            self.assertEqual(cfg["avg_bits"], 3.7143)
            for ly in range(28):
                self.assertTrue(math.isclose(cfg["sensitivity"][ly], per_layer[ly], rel_tol=1e-12))
            write_table(path, per_layer, drop=(3, 1))
            with self.assertRaisesRegex(ValueError, "28 x 4"):
                search(path)
            write_table(path, per_layer, nan_at=(3, 1))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                search(path)


@unittest.skipUnless(os.path.exists(REAL_CSV), "real sensitivity table not present")
class TestSearchReal(unittest.TestCase):
    def test_real_table_deterministic_and_committed(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            outs = [os.path.join(d, f"run{i}.json") for i in range(2)]
            for out in outs:
                with open(os.devnull, "w") as null:
                    stdout, sys.stdout = sys.stdout, null
                    try:
                        main(["--csv", REAL_CSV, "--out", out])
                    finally:
                        sys.stdout = stdout
            blobs = [open(p, "rb").read() for p in outs]
        self.assertEqual(blobs[0], blobs[1])
        with open(CONFIG, "rb") as f:
            self.assertEqual(f.read(), blobs[0])
        cfg = json.loads(blobs[0])
        self.assertEqual(len(cfg["low_bit_layers"]), 4)
        self.assertEqual(cfg["layer_bits"].count(2), 4)
        self.assertEqual(round(sum(cfg["layer_bits"]) / 28, 4), 3.7143)
        self.assertEqual(cfg["avg_bits"], 3.7143)
        self.assertEqual(cfg["source"], "kvtuner")
        with open(REAL_CSV, "rb") as f:
            self.assertEqual(cfg["input_csv_sha256"], hashlib.sha256(f.read()).hexdigest())

    def test_committed_config_loads(self):
        sys.path.insert(0, ROOT)
        from quant_kv import load_layer_bits
        bits = load_layer_bits(CONFIG, 28)
        self.assertEqual(int((bits == 2).sum()), 4)


class TestSubmitter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip():
            raise unittest.SkipTest("modified tracked files")
        cls.sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                 text=True).stdout.strip()

    def run_submit(self, out, **extra):
        env = dict(os.environ, WT=ROOT, EXPECTED_SHA=self.sha, DRY_RUN="1", OUTPUT_DIR=out, SPLITS="long")
        for k in ("BUDGET", "EXCLUDE", "WORKERS", "CONDS", "LONG_SHARDS", "SMOKE", "SHARDS_SUBSET"):
            env.pop(k, None)
        env.update(extra)
        r = subprocess.run(["bash", "scripts/submit_layermix_eval.sh"], cwd=ROOT, env=env, capture_output=True,
                           text=True)
        return r, [line for line in r.stdout.splitlines() if line.startswith("(lmix-")]

    def test_budgets(self):
        sha = self.sha
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            for budget, block, comp, name_part in (("3k", 23, 17, "-3k"), ("6k", 46, 34, ""), ("12k", 92, 68, "-12k")):
                r, cmds = self.run_submit(out, BUDGET=budget, CONDS="kvtuner_3p71", LONG_SHARDS="2")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(len(cmds), 2)
                for c in cmds:
                    self.assertIn(f"BLOCK_SIZE={block} COMPRESS_FRAMES={comp} ", c)
                    self.assertIn(f"EXP_TAG=kvtuner_kvtuner_3p71_vmmelong_{budget}_pool_{sha} ", c)
                    self.assertIn(f"--layer_bits {ROOT}/configs/kvtuner/kvtuner_3p71.json", c)
                    self.assertIn("--ntasks=1 ", c)
                    self.assertNotIn("--exclude", c)
                self.assertTrue(cmds[1].startswith(f"(lmix-{sha}-kvtuner_3p71-long{name_part}-1of2) "))

    def test_default_unchanged(self):
        sha = self.sha
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            r, cmds = self.run_submit(out, CONDS="first4lo")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(cmds), 4)
        self.assertTrue(cmds[0].startswith(f"(lmix-{sha}-first4lo-long-0of4) "))
        self.assertIn(f"EXP_TAG=layermix_first4lo_vmmelong_6k_pool_{sha} ", cmds[0])
        self.assertIn("BLOCK_SIZE=46 COMPRESS_FRAMES=34 ", cmds[0])
        self.assertIn("--array=0 --ntasks=1 --gpus-per-task=1 ", cmds[0])

    def test_exclude_and_refusals(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            r, cmds = self.run_submit(out, CONDS="kvtuner_3p71", EXCLUDE="aurora-g6")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(cmds and all(" --exclude=aurora-g6 " in c for c in cmds))
            for bad in ({"BUDGET": "4k"}, {"EXCLUDE": "a;b"}, {"EXCLUDE": "a b"}, {"WORKERS": "0"},
                        {"WORKERS": "5", "SMOKE": "1"}, {"WORKERS": "5", "SHARDS_SUBSET": "0"}):
                r, cmds = self.run_submit(out, CONDS="kvtuner_3p71", **bad)
                self.assertNotEqual(r.returncode, 0, bad)
                self.assertEqual(cmds, [], bad)

    def test_workers_one_job_per_run(self):
        sha = self.sha
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            for budget in ("3k", "6k", "12k"):
                r, cmds = self.run_submit(out, BUDGET=budget, CONDS="kvtuner_3p71", WORKERS="5", LONG_SHARDS="4")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(len(cmds), 1)
                (c,) = cmds
                self.assertTrue(c.startswith(f"(lmix-{sha}-kvtuner_3p71-long-{budget}-w5) "), c)
                self.assertIn("TOTAL_SHARDS=5 ", c)
                self.assertIn("--array=0 --ntasks=5 --gpus-per-task=1 ", c)
                self.assertIn(f"EXP_TAG=kvtuner_kvtuner_3p71_vmmelong_{budget}_pool_{sha} ", c)
            # skip-if-done: 4 of 5 shards done -> still submitted (the sbatch skips done shards); 5 of 5 -> done
            run_dir = os.path.join(out, "Qwen2-VL-7B-Instruct", f"kvtuner_kvtuner_3p71_vmmelong_12k_pool_{sha}")
            for i in range(5):
                r, cmds = self.run_submit(out, BUDGET="12k", CONDS="kvtuner_3p71", WORKERS="5")
                self.assertEqual(len(cmds), 1)
                shard = os.path.join(run_dir, "shards", f"shard_{i:02d}_of_05")
                os.makedirs(shard)
                open(os.path.join(shard, "results.json"), "w").close()
            r, cmds = self.run_submit(out, BUDGET="12k", CONDS="kvtuner_3p71", WORKERS="5")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(cmds, [])
            self.assertIn(f"lmix-{sha}-kvtuner_3p71-long-12k-w5 done", " ".join(r.stdout.split()))


class TestSummary(unittest.TestCase):
    def test_kv_mib_and_kvtuner_runs(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from layermix_summary import rows_of
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "results.json")
            rs = [{"duration": "long", "is_correct": True, "inference_time": 1.0, "kv_bytes": 2**20 * (i + 1)}
                  for i in range(2)]
            with open(path, "w") as f:
                json.dump({"results": rs}, f)
            (row,) = rows_of(path, "c", ["long"])
            self.assertEqual(row["kv_mib"], 1.5)
            run = os.path.join(d, "out", "Qwen2-VL-7B-Instruct", "kvtuner_kvtuner_3p71_vmmelong_12k_pool_abc1234")
            os.makedirs(run)
            with open(os.path.join(run, "results.json"), "w") as f:
                json.dump({"results": rs}, f)
            r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "layermix_summary.py"),
                                os.path.join(d, "out"), "--no_merge", "--splits", "long"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(os.path.join(d, "out", "summary.csv")) as f:
                (row,) = list(csv.DictReader(f))
        self.assertEqual((row["condition"], row["kv_mib"]), ("kvtuner_3p71_12k", "1.5000"))


if __name__ == "__main__":
    unittest.main()
