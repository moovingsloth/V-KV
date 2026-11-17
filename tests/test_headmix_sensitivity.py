"""
Tests for scripts/headmix_sensitivity.py (stage 1 of head-wise mixed precision, docs/headmix.md)

    python -m pytest tests/test_headmix_sensitivity.py -v

Head sharding, metrics, video selection, and one video end to end on a tiny random Qwen2.5-VL: baseline and
variant rows, the baseline's eviction-score dump, resume. CPU only.
"""

import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import headmix_sensitivity as sens  # noqa: E402
from test_headmix import TEST_TMP, write_rotation_dir  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402


class TestSensitivityHelpers(unittest.TestCase):
    def test_head_range(self):
        shards = [sens.head_range(112, shard_index=i, num_shards=16) for i in range(16)]
        self.assertTrue(all(len(s) == 7 for s in shards))
        self.assertEqual(sum(shards, []), list(range(112)))
        self.assertEqual(sens.head_range(112, 10, 13), [10, 11, 12])
        self.assertEqual(sens.head_range(112), list(range(112)))
        self.assertEqual(sum((sens.head_range(10, shard_index=i, num_shards=4) for i in range(4)), []),
                         list(range(10)))
        with self.assertRaises(ValueError):
            sens.head_range(112, 5, 5)
        with self.assertRaises(ValueError):
            sens.head_range(112, shard_index=16, num_shards=16)

    def test_variant_bits(self):
        bits = sens.variant_bits(28, 4, 4 * 13 + 2)
        self.assertEqual(int((bits == 2).sum()), 1)
        self.assertEqual(int(bits[13, 2]), 2)
        self.assertTrue(bool((sens.variant_bits(28, 4, None) == 4).all()))

    def test_compare(self):
        g = torch.Generator().manual_seed(0)
        S, Hq, D, V = 5, 4, 8, 50
        base = {"logits": torch.randn(V, generator=g), "attn_out": {1: torch.randn(S, 16, generator=g)},
                "pre_o": {1: torch.randn(S, Hq * D, generator=g)}, "last_hidden": torch.randn(S, 16, generator=g),
                "head_dim": D}
        same = sens.compare(base, base, 1, 1, 2, [3, 4, 5, 6])
        for m in ("attn_out_mse", "attn_head_mse", "last_hidden_mse", "kl_full", "kl_options", "attn_out_rel"):
            self.assertEqual(same[m], 0.0, m)
        self.assertFalse(same["answer_changed"] or same["argmax_changed"])
        var = {k: (v.clone() if torch.is_tensor(v) else ({kk: vv.clone() for kk, vv in v.items()}
                                                          if isinstance(v, dict) else v)) for k, v in base.items()}
        var["attn_out"][1] += 1.0
        pre = var["pre_o"][1].view(S, Hq, D)
        pre[:, 2:4] += 2.0  # query heads 2, 3 = KV head 1 with n_rep 2
        var["logits"][4] += 30.0
        out = sens.compare(base, var, 1, 1, 2, [3, 4, 5, 6])
        self.assertAlmostEqual(out["attn_out_mse"], 1.0, places=5)
        self.assertAlmostEqual(out["attn_head_mse"], 4.0, places=5)
        self.assertEqual(sens.compare(base, var, 1, 0, 2, [3, 4, 5, 6])["attn_head_mse"], 0.0)
        self.assertEqual((out["answer_var"], out["argmax_var"]), ("B", 4))
        self.assertTrue(out["answer_changed"] or out["answer_base"] == "B")
        lp_b, lp_v = torch.log_softmax(base["logits"].double(), -1), torch.log_softmax(var["logits"].double(), -1)
        self.assertAlmostEqual(out["kl_full"], float((lp_b.exp() * (lp_b - lp_v)).sum()), places=10)
        self.assertGreater(out["kl_options"], 0)

    def test_select_videos(self):
        data = [{"video_name": f"v{i}.mp4", "video": f"/d/video/{t}/v{i}.mp4", "task_type": t, "q": j}
                for i, t in enumerate(["a", "b", "a", "c"]) for j in range(2)]
        dataset = types.SimpleNamespace(data=data)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            items, source = sens.select_videos(dataset, d, None, 3)  # no calibration.json: pick_videos
            self.assertEqual([it["video_name"] for it in items], ["v0.mp4", "v1.mp4", "v3.mp4"])
            self.assertTrue(source.startswith("oscar_calibrate.pick_videos"))
            with open(os.path.join(d, "calibration.json"), "w") as f:
                json.dump({"videos": [{"video": "/old/root/video/c/v3.mp4", "task_type": "c"},
                                      {"video": "/old/root/video/a/v2.mp4", "task_type": "a"}]}, f)
            items, source = sens.select_videos(dataset, d, None, 8)
            self.assertEqual([(it["video_name"], it["q"]) for it in items], [("v3.mp4", 0), ("v2.mp4", 0)])
            self.assertTrue(source.startswith("calibration.json"))
            vl = os.path.join(d, "list.txt")
            with open(vl, "w") as f:
                f.write("v1.mp4\n# comment\nv0.mp4\n")
            items, _ = sens.select_videos(dataset, d, vl, 8)
            self.assertEqual([it["video_name"] for it in items], ["v1.mp4", "v0.mp4"])
            with open(vl, "w") as f:
                f.write("nope.mp4\n")
            with self.assertRaises(SystemExit):
                sens.select_videos(dataset, d, vl, 8)


class TestSensitivityRun(unittest.TestCase):
    """One video through run_video with the tiny model: 2 layers x 2 KV heads = 4 heads"""

    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        rot = write_rotation_dir(os.path.join(cls.tmp.name, "rot"), 2, 64)
        cls.ev = OfflineVideoEval(
            "tiny/Qwen2.5-VL-tiny", model=tiny_qwen25vl(), processor=object(), block_size=8, compress_frame_num=6,
            compression_method="infinipot-v", adaptive_pooling=True, query_ratio=0.25, kv_bits="mixed",
            head_bits=sens.variant_bits(2, 2, None), kivi_group_size=64, kivi_residual=24, oscar_rotation_dir=rot)
        cls.inputs = tiny_inputs(frames=48, grid_h=8, grid_w=12)[0]
        cls.item = {"video_name": "vid.mp4", "task_type": "t", "question_id": 3, "answer": "B"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_dump_and_resume(self):
        out = os.path.join(self.tmp.name, "out")
        jsonl = os.path.join(out, "shards", "s.jsonl")
        dump = os.path.join(out, "evict_dump", "vid.mp4.npz")
        emit = sens.JsonlWriter(jsonl)
        n = sens.run_video(self.ev, self.item, self.inputs, [0, 1, 2, 3], [10, 11, 12, 13], set(), emit, dump)
        self.assertEqual(n, 4)
        with open(jsonl) as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual([r["kind"] for r in rows], ["baseline"] + ["variant"] * 4)
        base = rows[0]
        self.assertEqual((base["video"], base["ground_truth"], base["n_vision_tokens"]), ("vid.mp4", "B", 48 * 24))
        self.assertGreater(base["num_compressions"], 1)
        self.assertGreater(base["evict_dump_raw_bytes"], 0)
        for r in rows[1:]:
            self.assertEqual(r["layer"] * 2 + r["kv_head"], r["flat_head"])
            for m in sens.METRICS:
                self.assertIn(m, r)
            for m in ("attn_out_mse", "attn_head_mse", "last_hidden_mse", "kl_full", "kl_options"):
                self.assertTrue(np.isfinite(r[m]) and r[m] >= 0, m)
            # The INT2 head keeps more tokens than at 4 bits, its layer's attention output changes
            self.assertGreater(r["kept_tokens_head"], r["kept_tokens_base"])
            self.assertGreater(r["attn_out_mse"], 0)
            self.assertGreater(r["attn_head_mse"], 0)
            self.assertLessEqual(r["kv_bytes"], base["kv_bytes"] * 1.01 + 1e6)
        # Eviction dump of the baseline pass: shapes, kept flags = the cache's tokens
        with np.load(dump) as z:
            self.assertEqual(z["score"].shape, (2, 2, 48 * 24))
            self.assertTrue(bool(z["kept_matches_cache"]))
            meta = json.loads(str(z["meta"]))
            self.assertEqual((meta["video"], meta["n_vision"]), ("vid.mp4", 48 * 24))
            self.assertTrue((z["evict_step"] >= 0).any())
        # Resume: nothing left for this video
        done = sens.finished_pairs(jsonl)
        self.assertEqual(done, {("vid.mp4", h) for h in range(4)})
        self.assertEqual(sens.run_video(self.ev, self.item, self.inputs, [0, 1, 2, 3], [10, 11, 12, 13], done, emit,
                                        dump), 0)
        with open(jsonl) as f:
            self.assertEqual(len(f.readlines()), 5)
        # Partially done: only the missing head runs, with a fresh baseline and no second dump
        done.discard(("vid.mp4", 2))
        mtime = os.path.getmtime(dump)
        self.assertEqual(sens.run_video(self.ev, self.item, self.inputs, [0, 1, 2, 3], [10, 11, 12, 13], done, emit,
                                        dump), 1)
        with open(jsonl) as f:
            rows2 = [json.loads(line) for line in f][5:]
        self.assertEqual([(r["kind"], r.get("flat_head")) for r in rows2], [("baseline", None), ("variant", 2)])
        self.assertEqual(os.path.getmtime(dump), mtime)
        # The baseline is deterministic: same answer logits, same variant metrics
        self.assertEqual(rows2[0]["option_logprobs"], base["option_logprobs"])
        first = next(r for r in rows[1:] if r["flat_head"] == 2)
        self.assertAlmostEqual(rows2[1]["kl_full"], first["kl_full"], places=9)

    def test_baseline_vs_itself_is_zero(self):
        base, _, _, _ = sens._run_config(self.ev, self.inputs, sens.variant_bits(2, 2, None), [0, 1])
        again, _, _, _ = sens._run_config(self.ev, self.inputs, sens.variant_bits(2, 2, None), [0, 1])
        for flat in range(4):
            m = sens.compare(base, again, flat // 2, flat % 2, 2, [10, 11, 12, 13])
            self.assertEqual((m["attn_out_mse"], m["attn_head_mse"], m["kl_full"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
