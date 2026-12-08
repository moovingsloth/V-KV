"""
scripts/analysis/quantonly_summary.py on synthetic runs (docs/quantonly.md)

    python -m pytest tests/test_quantonly_summary.py -v

Two conditions x two splits (one merged, one still in shards), a baseline with medium rows and missing fields,
attention sparsity npz files: the summary rows (per split and long_short), the latency / throughput without the
sparsity time, blanks for missing fields, and the long / per-head sparsity CSVs.
"""

import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantonly_summary import main as summary_main  # noqa: E402
from test_headmix import TEST_TMP  # noqa: E402

MODEL = "Qwen2-VL-7B-Instruct"


def row(qid, duration, correct, inf=10.0, sparse=1.0, **kw):
    r = {"question_id": qid, "video_name": f"v{qid}", "duration": duration, "is_correct": correct,
         "inference_time": inf, "prefill_time": inf - 2 - sparse, "decode_time": 2.0 + sparse,
         "decode_time_s": 2.0 + sparse,
         "decode_timed_tokens": 2, "gen_tokens": 2, "peak_mem_allocated_gib": 20.0, "peak_mem_reserved_gib": 22.0,
         "retained_vision_tokens_per_head": 8253.9, "fp16_tokens": 700, "quant_tokens_per_head": 7600.0,
         "kv_bytes": 64 * 1024 ** 2, "force_keep_ok": True, "attn_sparsity_time_s": sparse}
    r.update(kw)
    return r


def write_run(out_dir, tag, rows, config=None, shards=False, sparsity=None):
    run = os.path.join(out_dir, MODEL, tag)
    res = {"results": rows, "experiment_config": config or {"git_commit": "abc1234"}}
    if shards:
        shard = os.path.join(run, "shards", "shard_00_of_02")
        os.makedirs(shard)
        with open(os.path.join(shard, "results.json"), "w") as f:
            json.dump({**res, "results": rows[:1]}, f)
        shard = os.path.join(run, "shards", "shard_01_of_02")
        os.makedirs(shard)
        with open(os.path.join(shard, "partial.jsonl"), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows[1:]))
    else:
        os.makedirs(run)
        with open(os.path.join(run, "results.json"), "w") as f:
            json.dump(res, f)
    for qid, arr in (sparsity or {}).items():
        d = os.path.join(run, "attn_sparsity", "shard_00")
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, f"{qid}.npz"), sparsity=arr.astype(np.float16),
                            sparsity_head_mean=arr.mean(axis=2).astype(np.float32), question_id=qid,
                            video_name=f"v{qid}", n_keys=np.array([100] * arr.shape[0], dtype=np.int32))
    return run


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


class TestSummary(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            sp = np.zeros((2, 3, 4))
            sp[0, 1] = [0.5, 0.7, 0.9, 0.1]  # step 0, layer 1: head mean 0.55
            sp[1] = 0.25
            write_run(out, "quantonly_tok-all4_vmmelong_6k_pool_abc1234",
                      [row("1-1", "long", True, inf=10.0, sparse=1.0), row("1-2", "long", False, inf=14.0, sparse=3.0)],
                      sparsity={"1-1": sp})
            write_run(out, "quantonly_tok-all4_vmmeshort_6k_pool_abc1234",
                      [row("2-1", "short", True, inf=4.0, sparse=0.5)])
            write_run(out, "quantonly_tok-all2_vmmelong_6k_pool_abc1234",
                      [row("1-1", "long", False), row("1-2", "long", True), row("1-3", "long", True,
                                                                                force_keep_ok=False)],
                      shards=True)
            base = write_run(out, "ref121800", [
                {"question_id": "1-1", "duration": "long", "is_correct": True, "inference_time": 20.0},
                {"question_id": "3-1", "duration": "medium", "is_correct": False, "inference_time": 20.0},
            ], config={"kv_bits": 16})
            per_head = os.path.join(out, "per_head.csv")
            rc = summary_main([out, "--baseline", f"fp16_121800={base}", "--sparsity_per_head_out", per_head])
            self.assertEqual(rc, 0)
            rows = {(r["condition"], r["split"]): r for r in read(os.path.join(out, "quantonly_summary.csv"))}
            self.assertEqual(sorted(rows), [("fp16_121800", "long"), ("tok-all2", "long"), ("tok-all4", "long"),
                                            ("tok-all4", "long_short"), ("tok-all4", "short")])
            r = rows[("tok-all4", "long")]
            self.assertEqual((r["n"], float(r["accuracy"])), ("2", 0.5))
            self.assertAlmostEqual(float(r["latency_s"]), 12.0)
            self.assertAlmostEqual(float(r["latency_excl_sparsity_s"]), 10.0)
            self.assertAlmostEqual(float(r["prefill_s"]), 8.0)
            self.assertAlmostEqual(float(r["decode_s"]), 4.0)  # the sparsity time is inside the decode window
            self.assertAlmostEqual(float(r["questions_per_gpu_hour"]), 2 * 3600 / 24)
            self.assertAlmostEqual(float(r["questions_per_gpu_hour_excl_sparsity"]), 2 * 3600 / 20)
            self.assertAlmostEqual(float(r["decode_tok_per_s"]), 4 / 8.0)
            self.assertAlmostEqual(float(r["decode_tok_per_s_excl_sparsity"]), 4 / 4.0)
            self.assertAlmostEqual(float(r["attn_sparsity_time_s"]), 2.0)
            self.assertAlmostEqual(float(r["kv_mib"]), 64.0)
            self.assertAlmostEqual(float(r["retained_vision_tokens_per_head"]), 8253.9)
            self.assertEqual((r["force_keep_ok"], r["gen_tokens"], r["answer_mode"], r["commit"]),
                             ("2", "2", "letter", "abc1234"))
            self.assertEqual((float(r["peak_alloc_gib_max"]), float(r["peak_reserved_gib_mean"])), (20.0, 22.0))
            pooled = rows[("tok-all4", "long_short")]
            self.assertEqual(pooled["n"], "3")
            self.assertAlmostEqual(float(pooled["accuracy"]), 2 / 3)
            self.assertAlmostEqual(float(pooled["latency_s"]), 28 / 3)
            # Unmerged run: shard results.json + partial.jsonl, force_keep_ok counted
            r = rows[("tok-all2", "long")]
            self.assertEqual((r["n"], r["force_keep_ok"]), ("3", "2"))
            self.assertTrue(r["source"].startswith("shards(2)"))
            # Baseline: medium dropped, missing fields blank
            r = rows[("fp16_121800", "long")]
            self.assertEqual((r["n"], r["accuracy"], r["latency_s"]), ("1", "1", "20"))
            for key in ("prefill_s", "kv_mib", "force_keep_ok", "attn_sparsity_time_s", "decode_tok_per_s"):
                self.assertEqual(r[key], "", key)
            # Sparsity, long format: 2 steps x 3 layers of question 1-1
            sp_rows = read(os.path.join(out, "quantonly_sparsity.csv"))
            self.assertEqual(len(sp_rows), 6)
            self.assertEqual(list(sp_rows[0]), ["condition", "split", "video_name", "question_id", "decode_step",
                                                "layer", "sparsity_head_mean"])
            hit = [s for s in sp_rows if (s["decode_step"], s["layer"]) == ("0", "1")][0]
            self.assertEqual((hit["condition"], hit["split"], hit["video_name"], hit["question_id"]),
                             ("tok-all4", "long", "v1-1", "1-1"))
            self.assertAlmostEqual(float(hit["sparsity_head_mean"]), 0.55, places=3)
            heads = read(per_head)
            self.assertEqual(len(heads), 24)
            self.assertAlmostEqual(float([h for h in heads if (h["decode_step"], h["layer"], h["head"])
                                          == ("0", "1", "2")][0]["sparsity"]), 0.9, places=3)

    def test_no_runs(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as out:
            self.assertEqual(summary_main([out]), 1)
            with self.assertRaises(SystemExit):
                summary_main([out, "--baseline", "nameonly"])


if __name__ == "__main__":
    unittest.main()
