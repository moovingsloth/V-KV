"""
Tests for scripts/headmix_aggregate.py and scripts/headmix_assign.py (docs/headmix.md)

    python -m pytest tests/test_headmix_assign.py -v

Merging synthetic stage-1 shards (all pairs, missing pairs, vis_share join) and the top / random bit assignments
(counts, ranking and tie-breaks, reproducible random draw, files loadable as --head_bits). CPU only.
"""

import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import headmix_aggregate  # noqa: E402
import headmix_assign  # noqa: E402
import headmix_sensitivity as sens  # noqa: E402
from quant_kv import load_head_bits  # noqa: E402
from test_headmix import TEST_TMP  # noqa: E402


def _fake_shards(sens_dir, videos, num_layers=28, num_kv_heads=4, num_shards=16, skip=()):
    """Stage-1 shard outputs with synthetic metrics: kl_full = flat / 100 + video index / 1000"""
    n = num_layers * num_kv_heads
    shards = os.path.join(sens_dir, "shards")
    os.makedirs(shards, exist_ok=True)
    for s in range(num_shards):
        heads = sens.head_range(n, shard_index=s, num_shards=num_shards)
        tag = f"shard_{s:02d}_of_{num_shards:02d}"
        with open(os.path.join(shards, tag + ".jsonl"), "w") as f:
            for vi, v in enumerate(videos):
                f.write(json.dumps({"kind": "baseline", "video": v, "answer": "A", "ground_truth": "A"}) + "\n")
                for h in heads:
                    if (v, h) in skip:
                        continue
                    layer, kv = divmod(h, num_kv_heads)
                    f.write(json.dumps({
                        "kind": "variant", "video": v, "task_type": "t", "question_id": vi, "flat_head": h,
                        "layer": layer, "kv_head": kv, "kl_full": h / 100 + vi / 1000, "kl_options": 0.0,
                        "attn_out_mse": float(h % 3), "attn_out_rel": 0.1, "attn_head_mse": 0.2,
                        "last_hidden_mse": 0.3, "argmax_changed": vi == 0, "answer_changed": False,
                        "kept_tokens_head": 200, "kept_tokens_base": 100, "kv_bytes": 10, "kv_bytes_base": 10,
                        "answer_base": "A", "answer_var": "A"}) + "\n")
        with open(os.path.join(shards, tag + ".json"), "w") as f:
            json.dump({"videos": videos, "num_layers": num_layers, "num_kv_heads": num_kv_heads,
                       "video_source": "test", "git": {"commit": "abc"}}, f)


class TestAggregateAndAssign(unittest.TestCase):
    def test_aggregate(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 112)
            r = rows[4 * 13 + 2]
            self.assertEqual((r["layer"], r["kv_head"], r["flat_head"], r["n_videos"]), ("13", "2", "54", "2"))
            self.assertAlmostEqual(float(r["kl_full_mean"]), 0.54 + 0.0005)
            self.assertAlmostEqual(float(r["argmax_changed_mean"]), 0.5)
            with open(headmix_aggregate.DEFAULT_VIS_SHARE) as f:
                vis = next(x for x in csv.DictReader(f) if (x["layer"], x["kv_head"]) == ("13", "2"))
            for col in ("vis_share_mean", "vis_share_slot00_mlvu", "vis_share_slot03_videomme"):
                self.assertAlmostEqual(float(r[col]), float(vis[col]))
            with open(os.path.join(d, "sensitivity_long.csv")) as f:
                self.assertEqual(len(list(csv.DictReader(f))), 224)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]
            self.assertEqual((meta["expected_pairs"], meta["found_pairs"], meta["missing_pairs"]), (224, 224, []))
            self.assertEqual(meta["vis_share_path"], os.path.abspath(headmix_aggregate.DEFAULT_VIS_SHARE))
            self.assertEqual(len(meta["vis_share_sha256"]), 64)
            self.assertTrue(meta["baseline_consistent"])

    def test_missing_pairs(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"], skip={("v1", 7), ("v0", 111)})
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 1)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]
            self.assertEqual(meta["missing_pairs"], [{"video": "v0", "flat_head": 111}, {"video": "v1", "flat_head": 7}])
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d, "--allow_missing"]), 0)

    def test_assign(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            headmix_aggregate.main(["--sens_dir", d])
            table = os.path.join(d, "sensitivity_table.csv")
            out = os.path.join(d, "assign")
            self.assertEqual(headmix_assign.main(["--table", table, "--out_dir", out]), 0)
            files = sorted(os.listdir(out))
            self.assertEqual(files, ["assign_summary.csv"] + [f"headmix_{r}{p}.json" for r in ("rand", "top")
                                                              for p in (25, 50, 75)])
            for name, k in (("25", 28), ("50", 56), ("75", 84)):
                with open(os.path.join(out, f"headmix_top{name}.json")) as f:
                    top = json.load(f)
                # kl_full_mean grows with the flat index: the last k heads are the most sensitive
                self.assertEqual(top["heads_4bit"], list(range(112 - k, 112)))
                self.assertEqual((top["n_heads_4bit"], top["n_heads_2bit"]), (k, 112 - k))
                self.assertAlmostEqual(top["avg_kv_bits"], 2 + 2 * k / 112)
                self.assertEqual(top["ratio"], k / 112)
                bits = load_head_bits(os.path.join(out, f"headmix_top{name}.json"), 28, 4)
                self.assertEqual(int((bits == 4).sum()), k)
                self.assertEqual(top["source_table_sha256"], headmix_assign.sha256(table))
            rng = np.random.default_rng(0)
            rand = {}
            for name, k in (("25", 28), ("50", 56), ("75", 84)):
                with open(os.path.join(out, f"headmix_rand{name}.json")) as f:
                    rand[name] = json.load(f)
                self.assertEqual(rand[name]["heads_4bit"], sorted(int(h) for h in rng.choice(112, k, replace=False)))
                self.assertEqual(rand[name]["seed"], 0)
            self.assertFalse(set(rand["25"]["heads_4bit"]) <= set(rand["50"]["heads_4bit"]))  # independent draws
            with open(os.path.join(out, "assign_summary.csv")) as f:
                summary = list(csv.DictReader(f))
            self.assertEqual([s["name"] for s in summary], ["top25", "top50", "top75", "rand25", "rand50", "rand75"])
            # Same inputs, same files
            out2 = os.path.join(d, "assign2")
            headmix_assign.main(["--table", table, "--out_dir", out2])
            for name in files:
                if name.endswith(".json"):
                    with open(os.path.join(out, name)) as a, open(os.path.join(out2, name)) as b:
                        self.assertEqual(json.load(a)["head_bits"], json.load(b)["head_bits"])

    def test_rank_ties(self):
        rows = [{"flat_head": i, "m": "1.0", "t": str(t)} for i, t in enumerate([0.5, 0.9, 0.5, 0.1])]
        rows.append({"flat_head": 4, "m": "2.0", "t": "0.0"})
        self.assertEqual(headmix_assign.rank_heads(rows, "m", "t"), [4, 1, 0, 2, 3])


if __name__ == "__main__":
    unittest.main()
