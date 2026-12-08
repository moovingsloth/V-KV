"""
Tests for scripts/calibration/headmix_aggregate.py and scripts/calibration/headmix_assign.py (docs/headmix.md)

    python -m pytest tests/test_headmix_assign.py -v

Merging synthetic stage-1 shards (all pairs, missing pairs, vis_share join) and the top / random bit assignments
(counts, ranking and tie-breaks, reproducible random draw, files loadable as --head_bits). CPU only.
"""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts", "calibration")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import headmix_aggregate  # noqa: E402
import headmix_assign  # noqa: E402
import headmix_sensitivity as sens  # noqa: E402
from vkv.quant_kv import load_head_bits  # noqa: E402
from test_headmix import TEST_TMP  # noqa: E402


def _fake_attention(vi, num_layers=28, num_kv_heads=4, undefined_all=()):
    """
    Synthetic baseline video_attention of video vi: heads 0..29 share 0.30 on every video except head 29 (0.19 on
    video 1); heads 30..59 share 0.25 on video 0 only (mean >= 0.20 with two videos at 0.15); the rest 0.05.
    Entropy = 0.5 + flat / 1000; undefined for head 3 on video 1 and for the heads undefined_all on every video
    """
    share, ent = [], []
    for l in range(num_layers):
        share.append([]), ent.append([])
        for h in range(num_kv_heads):
            flat = l * num_kv_heads + h
            if flat < 30:
                sv = 0.19 if (flat == 29 and vi == 1) else 0.30
            elif flat < 60:
                sv = 0.25 if vi == 0 else 0.15
            else:
                sv = 0.05
            share[-1].append(sv)
            ent[-1].append(None if (flat == 3 and vi == 1) or flat in undefined_all else 0.5 + flat / 1000)
    return {"frames": 96, "question_tokens": 40, "vis_share_kv": share, "entropy_kv": ent,
            "n_undefined_kv": sum(e is None for row in ent for e in row)}


def _fake_shards(sens_dir, videos, num_layers=28, num_kv_heads=4, num_shards=16, skip=(), attention=True,
                 experiment=None, baseline=None, undefined_all=(), cost=None):
    """
    Stage-1 shard outputs with synthetic metrics: kl_full = flat / 100 + video index / 1000. experiment(s) -> the
    experiment fingerprint of shard s (default: the same for all); baseline(s, vi) -> fields replacing those of the
    baseline row of shard s, video vi (default: the same distribution everywhere); cost(kind, vi, h) -> measured
    cost fields of a row (default: none, as rows of older code)
    """
    n = num_layers * num_kv_heads
    shards = os.path.join(sens_dir, "shards")
    os.makedirs(shards, exist_ok=True)
    for s in range(num_shards):
        heads = sens.head_range(n, shard_index=s, num_shards=num_shards)
        tag = f"shard_{s:02d}_of_{num_shards:02d}"
        exp = experiment(s) if experiment else {"settings": {"block_size": 46}, "videos": videos}
        fingerprint = {"experiment": exp, "heads": heads}
        fp = headmix_aggregate.canonical_sha256(fingerprint)
        with open(os.path.join(shards, tag + ".jsonl"), "w") as f:
            for vi, v in enumerate(videos):
                base = {"kind": "baseline", "video": v, "answer": "A", "ground_truth": "A",
                        "option_probs": [0.7, 0.2, 0.1], "topk_ids": [5, 9, 2], "topk_probs": [0.5, 0.2, 0.1]}
                if baseline:
                    base.update(baseline(s, vi))
                if attention:
                    base["video_attention"] = _fake_attention(vi, num_layers, num_kv_heads, undefined_all)
                if cost:
                    base.update(cost("baseline", vi, None))
                f.write(json.dumps({**base, "fingerprint": fp}) + "\n")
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
                        "answer_base": "A", "answer_var": "A", "fingerprint": fp,
                        **(cost("variant", vi, h) if cost else {})}) + "\n")
        with open(os.path.join(shards, tag + ".json"), "w") as f:
            json.dump({"videos": videos, "num_layers": num_layers, "num_kv_heads": num_kv_heads,
                       "video_source": "test", "git": {"commit": "abc"}, "fingerprint": fingerprint,
                       "fingerprint_sha256": fp, "experiment_sha256": headmix_aggregate.canonical_sha256(exp)}, f)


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

    def test_aggregate_calibration_attention(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1", "v2"])
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.csv")) as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            # Next to the 11/16 columns
            i = fields.index("vis_share_slot03_videomme")
            self.assertEqual(fields[i + 1:i + 6], ["cal_vis_share_mean", "cal_vis_share_min", "cal_entropy_mean",
                                                   "cal_entropy_n_defined", "cal_n_videos"])
            for v in ("v0", "v1", "v2"):
                self.assertIn(f"cal_vis_share_{v}", fields)
                self.assertIn(f"cal_entropy_{v}", fields)
            r29, r3, r40 = rows[29], rows[3], rows[40]
            self.assertAlmostEqual(float(r29["cal_vis_share_min"]), 0.19)
            self.assertAlmostEqual(float(r29["cal_vis_share_mean"]), (0.30 + 0.19 + 0.30) / 3)
            self.assertAlmostEqual(float(r40["cal_vis_share_mean"]), (0.25 + 0.15 + 0.15) / 3)
            self.assertEqual((r3["cal_entropy_n_defined"], r3["cal_n_videos"], r3["cal_entropy_v1"]), ("2", "3", ""))
            self.assertAlmostEqual(float(r3["cal_entropy_mean"]), 0.503)  # over the videos where it is defined
            with open(os.path.join(d, "sensitivity_long.csv")) as f:
                long_rows = list(csv.DictReader(f))
            row = next(x for x in long_rows if (x["video"], x["flat_head"]) == ("v1", "29"))
            self.assertAlmostEqual(float(row["cal_vis_share"]), 0.19)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]["calibration_video_attention"]
            self.assertEqual((meta["videos_with"], meta["videos_missing"], meta["max_shard_difference"]),
                             (["v0", "v1", "v2"], [], 0.0))
            self.assertIn("non-causal", meta["definition"])
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0"], attention=False)
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]["calibration_video_attention"]
            self.assertEqual(meta["videos_missing"], ["v0"])

    def test_aggregate_cost(self):
        """Measured latency / peak memory: per-head means of the variant runs, baseline means in the meta; rows of
        older code without the fields still aggregate (empty columns)"""
        def cost(kind, vi, h):
            if kind == "baseline":
                return {"prefill_s": 10.0 + vi, "total_s": 12.0 + vi, "peak_mem_alloc_bytes": 1000 + vi,
                        "peak_mem_reserved_bytes": None}
            return {"prefill_s": 1.0, "total_s": h + vi, "peak_mem_alloc_bytes": 100 * (vi + 1),
                    "peak_mem_reserved_bytes": None}
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"], cost=cost)
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0])[-4:], ["variant_prefill_s_mean", "variant_total_s_mean",
                                                  "variant_peak_mem_alloc_mean", "variant_peak_mem_reserved_mean"])
            self.assertAlmostEqual(float(rows[5]["variant_total_s_mean"]), 5.5)
            self.assertAlmostEqual(float(rows[5]["variant_peak_mem_alloc_mean"]), 150.0)
            self.assertEqual(rows[5]["variant_peak_mem_reserved_mean"], "")
            with open(os.path.join(d, "sensitivity_long.csv")) as f:
                long_row = next(csv.DictReader(f))
            self.assertEqual((float(long_row["total_s"]), long_row["peak_mem_alloc_bytes"]), (0.0, "100"))
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                bc = json.load(f)["meta"]["baseline_cost"]
            self.assertEqual(bc["n_runs"], 32)  # 16 shards x 2 videos
            self.assertEqual(bc["per_video"]["v1"], {"prefill_s": 11.0, "total_s": 13.0, "peak_mem_alloc_bytes": 1001.0,
                                                     "peak_mem_reserved_bytes": None})
            self.assertAlmostEqual(bc["mean"]["total_s"], 12.5)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0"])  # no cost fields (older code)
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.csv")) as f:
                row = next(csv.DictReader(f))
            self.assertEqual((row["variant_total_s_mean"], row["variant_peak_mem_alloc_mean"]), ("", ""))
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                self.assertIsNone(json.load(f)["meta"]["baseline_cost"]["mean"]["total_s"])

    def test_entropy_rule(self):
        """No video share filter: all 112 heads ranked by cal_entropy_mean, top 28 4-bit; heads with no entropy last"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1", "v2"], undefined_all={111})
            headmix_aggregate.main(["--sens_dir", d])
            table = os.path.join(d, "sensitivity_table.csv")
            out = os.path.join(d, "assign")
            common = ["--table", table, "--out_dir", out, "--rule", "entropy", "--num_videos", "3"]
            self.assertEqual(headmix_assign.main(common + ["--ratio", "0.25"]), 0)
            path = os.path.join(out, "headmix_entropy25.json")
            with open(path) as f:
                a = json.load(f)
            # entropy 0.5 + flat / 1000 descending; head 111 has none on any video -> heads 83..110, low-share
            # heads included (no filter)
            expected = list(range(83, 111))
            self.assertEqual(a["heads_4bit"], expected)
            self.assertEqual((a["rule"], a["n_heads_4bit"], a["n_heads_2bit"], a["avg_kv_bits"], a["random_control"]),
                             ("entropy_nofilter", 28, 84, 2.5, "headmix_rand25.json"))
            self.assertNotIn("vis_share_min", a)
            bits = load_head_bits(path, 28, 4)
            self.assertEqual(int((bits == 4).sum()), 28)
            self.assertEqual(int(bits[27, 3]), 2)  # head 111
            with open(os.path.join(out, "entropy25_report.json")) as f:
                rep = json.load(f)
            self.assertEqual((rep["status"], rep["rule"], rep["ratio"], rep["selected_bits"]),
                             ("ok", "entropy_nofilter", 0.25, 4))
            self.assertEqual((rep["source_table_sha256"], rep["assignment_sha256"]),
                             (headmix_assign.sha256(table), headmix_assign.sha256(path)))
            self.assertEqual(rep["counts"], {"num_heads": 112, "selected": 28, "entropy_defined": 111,
                                             "entropy_undefined": 1, "entropy_defined_on_all_videos": 110,
                                             "selected_without_entropy": 0})
            self.assertEqual([h["flat_head"] for h in rep["selected"]], list(range(110, 82, -1)))
            self.assertEqual(rep["selected"][0], {"rank": 1, "layer": 27, "kv_head": 2, "flat_head": 110,
                                                  "cal_entropy_mean": rep["selected"][0]["cal_entropy_mean"],
                                                  "n_defined": 3})
            self.assertAlmostEqual(rep["selected"][0]["cal_entropy_mean"], 0.61)
            with open(os.path.join(out, "entropy25_heads.csv")) as f:
                heads = list(csv.DictReader(f))
            self.assertEqual(list(heads[0]), list(headmix_assign.HEADS_CSV_FIELDS))
            self.assertEqual([int(h["flat_head"]) for h in heads], list(range(110, 82, -1)))
            self.assertEqual((heads[0]["rank"], heads[0]["layer"], heads[0]["kv_head"],
                              heads[0]["cal_entropy_n_defined"]), ("1", "27", "2", "3"))
            self.assertAlmostEqual(float(heads[0]["cal_vis_share_mean"]), 0.05)
            self.assertEqual(headmix_assign.check_report(os.path.join(out, "entropy25_report.json"), path), "")
            # Head 3 (entropy on 2 of 3 videos) ranks by its mean over those, like any other head
            ranked = headmix_assign.entropy_ranking(headmix_assign.read_table(table)[0], 3)
            self.assertEqual([c["flat_head"] for c in ranked][-5:], [3, 2, 1, 0, 111])
            self.assertEqual(ranked[-5]["cal_entropy_n_defined"], 2)
            # selected heads 2-bit instead
            self.assertEqual(headmix_assign.main(common + ["--ratio", "0.25", "--selected_bits", "2"]), 0)
            with open(os.path.join(out, "headmix_entropy25_sel2bit.json")) as f:
                a = json.load(f)
            self.assertEqual((a["n_heads_2bit"], a["heads_selected"]), (28, expected))
            self.assertTrue(os.path.exists(os.path.join(out, "entropy25_sel2bit_heads.csv")))
            # Removed options are rejected, not silently ignored
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                headmix_assign.main(common + ["--vis_share_min", "0.2"])
            # Calibration attention for fewer videos than required: an error
            with self.assertRaises(SystemExit) as cm:
                headmix_assign.main(["--table", table, "--out_dir", out, "--rule", "entropy"])
            self.assertIn("3 of 8 videos", str(cm.exception.code))
            # Default rule unchanged: the six files
            out2 = os.path.join(d, "assign2")
            self.assertEqual(headmix_assign.main(["--table", table, "--out_dir", out2]), 0)
            self.assertEqual(len([f for f in os.listdir(out2) if f.startswith("headmix_")]), 6)

    def test_entropy_rule_few_defined(self):
        """Fewer heads with an entropy than needed: no shortfall exit, the undefined heads fill up by flat index"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1", "v2"], undefined_all=set(range(100)))
            headmix_aggregate.main(["--sens_dir", d])
            out = os.path.join(d, "assign")
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                self.assertEqual(headmix_assign.main(["--table", os.path.join(d, "sensitivity_table.csv"), "--out_dir",
                                                      out, "--rule", "entropy", "--num_videos", "3"]), 0)
            self.assertIn("WARNING only 12 heads have a defined entropy", out_buf.getvalue())
            with open(os.path.join(out, "entropy25_report.json")) as f:
                rep = json.load(f)
            self.assertEqual((rep["counts"]["entropy_defined"], rep["counts"]["selected_without_entropy"]), (12, 16))
            self.assertEqual(rep["heads_selected"], list(range(16)) + list(range(100, 112)))
            self.assertEqual([h["flat_head"] for h in rep["selected"]][11:14], [100, 0, 1])
            self.assertIsNone(rep["selected"][12]["cal_entropy_mean"])
            with open(os.path.join(out, "entropy25_heads.csv")) as f:
                heads = list(csv.DictReader(f))
            self.assertEqual((heads[12]["cal_entropy_mean"], heads[12]["cal_entropy_n_defined"]), ("", "0"))

    def _assert_rejected(self, d, argv, *messages):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(headmix_aggregate.main(argv), headmix_aggregate.EXIT_REJECTED)
        for m in messages:
            self.assertIn(m, err.getvalue())
        for name in headmix_aggregate.OUTPUTS:
            self.assertFalse(os.path.exists(os.path.join(d, name)), name)
        return err.getvalue()

    def test_provenance(self):
        """Shards of different experiments, foreign rows, missing or old metas: no table (earlier ones removed)"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            self.assertTrue(os.path.exists(os.path.join(d, "sensitivity_table.csv")))
            # Shard 5 resumed with block 99 into the same directory
            _fake_shards(d, ["v0", "v1"], experiment=lambda s: {"settings": {"block_size": 99 if s == 5 else 46},
                                                                 "videos": ["v0", "v1"]})
            self._assert_rejected(d, ["--sens_dir", d], "different experiments", "shard_05_of_16.jsonl")
            _fake_shards(d, ["v0", "v1"])
            path = os.path.join(d, "shards", "shard_02_of_16.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            rows[3]["fingerprint"] = "f" * 64
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            self._assert_rejected(d, ["--sens_dir", d], "shard_02_of_16.jsonl: 1 rows with another fingerprint")
            _fake_shards(d, ["v0", "v1"])
            meta = os.path.join(d, "shards", "shard_07_of_16.json")
            with open(meta) as f:
                m = json.load(f)
            m["fingerprint"]["experiment"]["settings"]["block_size"] = 99  # edited by hand: hash no longer matches
            with open(meta, "w") as f:
                json.dump(m, f)
            self._assert_rejected(d, ["--sens_dir", d], "shard_07_of_16.jsonl: meta without an intact")
            os.remove(meta)
            self._assert_rejected(d, ["--sens_dir", d], "shard_07_of_16.jsonl: no shard_07_of_16.json")

    def test_baseline_consistency(self):
        """Every shard recomputes each video's baseline: answers and distributions must agree within the
        tolerance (max abs probability difference, 1e-3), otherwise no table"""
        def shard9(fields):
            return lambda s, vi: fields if (s, vi) == (9, 1) else {}
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            # The reviewer's case: same answer, option probabilities (0.9, 0.1) vs (0.6, 0.4)
            _fake_shards(d, ["v0", "v1"], baseline=lambda s, vi: {"option_probs": [0.9, 0.1] if s < 8 else [0.6, 0.4]})
            err = self._assert_rejected(d, ["--sens_dir", d], "v0: shard_08_of_16.jsonl option probabilities differ")
            self.assertIn("0.3", err)
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d, "--baseline_tol", "0.5"]), 0)  # the knob
            for fields, message in (({"answer": "B"}, "answer B != A"),
                                    ({"option_probs": [0.7, 0.2, 0.1 + 2e-3]}, "option probabilities differ"),
                                    ({"option_probs": [0.7, 0.3]}, "option probabilities differ"),
                                    ({"topk_probs": [0.497, 0.2, 0.1]}, "top-3 probabilities differ"),
                                    # 9 (0.2) out of the top-k, 7 in at 0.2: both differ by >= 0.2 - 0.1
                                    ({"topk_ids": [5, 7, 2]},
                                     "top-3 probabilities differ from shard_00_of_16.jsonl by 0.1 "),
                                    ({"option_probs": None}, "no baseline distribution")):
                with self.subTest(message):
                    _fake_shards(d, ["v0", "v1"], baseline=shard9(fields))
                    self._assert_rejected(d, ["--sens_dir", d], f"v1: shard_09_of_16.jsonl {message}")
            # Numerical noise within the tolerance, and a near-tie swapping in the top-k: accepted
            _fake_shards(d, ["v0", "v1"], baseline=shard9({"option_probs": [0.7005, 0.1995, 0.1],
                                                           "topk_ids": [5, 9, 7], "topk_probs": [0.5, 0.2, 0.1005]}))
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 0)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]
            self.assertTrue(meta["baseline_consistent"])
            self.assertEqual(meta["baseline_tolerance"], 1e-3)
            self.assertAlmostEqual(meta["baseline"]["v1"]["max_option_prob_diff"], 5e-4)
            self.assertAlmostEqual(meta["baseline"]["v1"]["max_topk_prob_diff"], 5e-4)
            self.assertEqual((meta["baseline"]["v0"]["max_option_prob_diff"], meta["baseline"]["v0"]["shards"]),
                             (0.0, 16))

    def test_truncated_shard(self):
        """An incomplete last record is dropped with a warning (that pair counts as missing); a corrupt record
        elsewhere is an error"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            path = os.path.join(d, "shards", "shard_03_of_16.jsonl")
            with open(path) as f:
                lines = f.readlines()
            with open(path, "w") as f:
                f.writelines(lines[:-1])
                f.write(lines[-1][:30])
            self.assertEqual(headmix_aggregate.main(["--sens_dir", d]), 1)
            with open(os.path.join(d, "sensitivity_table.json")) as f:
                meta = json.load(f)["meta"]
            self.assertEqual(meta["missing_pairs"], [{"video": "v1", "flat_head": 27}])
            with open(path, "w") as f:
                f.write(lines[1][:30] + "\n")
                f.writelines(lines[2:])
            with self.assertRaisesRegex(ValueError, "line 1"):
                headmix_aggregate.main(["--sens_dir", d])

    def test_entropy_invalidates_stale_assignment(self):
        """A failure leaves no earlier headmix_entropy25.json / entropy25_heads.csv behind; a successful run's report
        binds the assignment (status ok, rule, settings, source table and assignment sha256)"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1", "v2"])
            headmix_aggregate.main(["--sens_dir", d])
            table = os.path.join(d, "sensitivity_table.csv")
            out = os.path.join(d, "assign")
            path, report = os.path.join(out, "headmix_entropy25.json"), os.path.join(out, "entropy25_report.json")
            heads = os.path.join(out, "entropy25_heads.csv")
            common = ["--table", table, "--out_dir", out, "--rule", "entropy", "--num_videos", "3"]
            self.assertEqual(headmix_assign.main(common), 0)
            self.assertEqual(headmix_assign.check_report(report, path), "")
            with open(path) as f:
                first = json.loads(f.read())
            # Any failure invalidates, with an error report
            with self.assertRaises(SystemExit):
                headmix_assign.main(["--table", table, "--out_dir", out, "--rule", "entropy"])  # 3 of 8 videos
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(heads))
            self.assertTrue(os.path.exists(path + ".stale"))
            self.assertTrue(os.path.exists(heads + ".stale"))
            with open(report) as f:
                rep = json.load(f)
            self.assertEqual((rep["status"], rep["invalidated"]), ("error", [path + ".stale", heads + ".stale"]))
            self.assertIn("3 of 8 videos", rep["message"])
            # The stale file put back next to the error report: not accepted
            os.replace(path + ".stale", path)
            self.assertIn("status error", headmix_assign.check_report(report, path))
            os.remove(path)
            self.assertEqual(headmix_assign.main(common), 0)
            with self.assertRaises(FileNotFoundError):
                headmix_assign.main(common[:1] + [os.path.join(d, "nope.csv")] + common[2:])
            self.assertFalse(os.path.exists(path))
            with open(report) as f:
                self.assertIn("FileNotFoundError", json.load(f)["message"])
            # A successful report does not accept an edited or differently-ruled file
            self.assertEqual(headmix_assign.main(common), 0)
            with open(path, "w") as f:
                json.dump({**first, "rule": "entropy", "heads_4bit": first["heads_4bit"][::-1]}, f)
            reason = headmix_assign.check_report(report, path)
            self.assertIn("assignment_sha256", reason)
            self.assertIn("rule: 'entropy' in the assignment, 'entropy_nofilter' in the report", reason)
            # An old-format (filtered rule) report is not accepted for a new assignment either
            self.assertEqual(headmix_assign.main(common), 0)
            with open(report) as f:
                rep = json.load(f)
            with open(report, "w") as f:
                json.dump({**rep, "rule": "entropy"}, f)
            self.assertIn("rule:", headmix_assign.check_report(report, path))
            # --selected_bits 2 has its own file and report
            self.assertEqual(headmix_assign.main(common + ["--selected_bits", "2"]), 0)
            self.assertEqual(headmix_assign.check_report(os.path.join(out, "entropy25_sel2bit_report.json"),
                                                         os.path.join(out, "headmix_entropy25_sel2bit.json")), "")
            # Command-line form used by scripts/eval/submit_headmix_eval.sh
            res = subprocess.run([sys.executable, os.path.join(SCRIPTS, "headmix_assign.py"), "--check_report",
                                  report, "--assignment", path], capture_output=True, text=True)
            self.assertEqual(res.returncode, 1)
            self.assertIn("rule:", res.stdout)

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

    def test_random_rule(self):
        """--rule random writes only the rand files, byte-identical to the sensitivity rule's (no table field)"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            headmix_aggregate.main(["--sens_dir", d])
            table = os.path.join(d, "sensitivity_table.csv")
            full, rand_only = os.path.join(d, "full"), os.path.join(d, "rand")
            self.assertEqual(headmix_assign.main(["--table", table, "--out_dir", full]), 0)
            self.assertEqual(headmix_assign.main(["--rule", "random", "--out_dir", rand_only]), 0)
            names = [f"headmix_rand{p}.json" for p in (25, 50, 75)]
            self.assertEqual(sorted(os.listdir(rand_only)), names)
            for name in names:
                with open(os.path.join(full, name), "rb") as a, open(os.path.join(rand_only, name), "rb") as b:
                    data = a.read()
                    self.assertEqual(data, b.read())
                content = json.loads(data)
                self.assertFalse([k for k in content if k.startswith("source")])
                self.assertEqual((content["rule"], content["seed"]), ("random", 0))
                self.assertEqual(int((load_head_bits(os.path.join(rand_only, name), 28, 4) == 4).sum()),
                                 content["n_heads_4bit"])
            with open(os.path.join(full, "headmix_top25.json")) as f:
                self.assertEqual(json.load(f)["source_table_sha256"], headmix_assign.sha256(table))
            with open(os.path.join(full, "assign_summary.csv")) as f:
                summary = {s["name"]: s for s in csv.DictReader(f)}
            self.assertEqual(summary["rand25"]["source_table_sha256"], "")
            self.assertEqual(summary["top25"]["source_table_sha256"], headmix_assign.sha256(table))
            # Another seed gives other files
            other = os.path.join(d, "seed1")
            headmix_assign.main(["--rule", "random", "--out_dir", other, "--seed", "1"])
            with open(os.path.join(other, names[0])) as a, open(os.path.join(rand_only, names[0])) as b:
                self.assertNotEqual(json.load(a)["heads_4bit"], json.load(b)["heads_4bit"])

    def test_existing_rand_files(self):
        """The sensitivity rule keeps rand files with the same heads untouched and fails on different ones"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            _fake_shards(d, ["v0", "v1"])
            headmix_aggregate.main(["--sens_dir", d])
            table = os.path.join(d, "sensitivity_table.csv")
            out = os.path.join(d, "assign")
            headmix_assign.main(["--rule", "random", "--out_dir", out])
            path = os.path.join(out, "headmix_rand50.json")
            # An equivalent file with other bytes (an older layout with source fields): kept as it is
            with open(path) as f:
                a = json.load(f)
            a["source_table_sha256"] = "old"
            with open(path, "w") as f:
                json.dump(a, f)
            os.utime(path, (1, 1))
            with open(path, "rb") as f:
                before = f.read()
            self.assertEqual(headmix_assign.main(["--table", table, "--out_dir", out]), 0)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), before)
            self.assertEqual(os.stat(path).st_mtime, 1)
            self.assertTrue(os.path.exists(os.path.join(out, "headmix_top50.json")))
            # Other heads: exits before writing anything, the file untouched
            a["heads_4bit"] = a["heads_4bit"][1:] + [next(h for h in range(112) if h not in a["heads_4bit"])]
            with open(path, "w") as f:
                json.dump(a, f)
            with open(path, "rb") as f:
                before = f.read()
            os.remove(os.path.join(out, "headmix_top50.json"))
            with self.assertRaises(SystemExit) as cm:
                headmix_assign.main(["--table", table, "--out_dir", out])
            self.assertIn("not overwritten", str(cm.exception.code))
            self.assertFalse(os.path.exists(os.path.join(out, "headmix_top50.json")))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), before)
            with self.assertRaises(SystemExit):  # --rule random checks the same way
                headmix_assign.main(["--rule", "random", "--out_dir", out])

    def test_vis_share_file_format(self):
        """LF line endings and no trailing whitespace (git diff --check clean)"""
        with open(headmix_aggregate.DEFAULT_VIS_SHARE, "rb") as f:
            data = f.read()
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        self.assertEqual([i for i, line in enumerate(data.split(b"\n")) if line != line.rstrip()], [])

    def test_rank_ties(self):
        rows = [{"flat_head": i, "m": "1.0", "t": str(t)} for i, t in enumerate([0.5, 0.9, 0.5, 0.1])]
        rows.append({"flat_head": 4, "m": "2.0", "t": "0.0"})
        self.assertEqual(headmix_assign.rank_heads(rows, "m", "t"), [4, 1, 0, 2, 3])


if __name__ == "__main__":
    unittest.main()
