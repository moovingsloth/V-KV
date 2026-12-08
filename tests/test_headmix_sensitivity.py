"""
Tests for scripts/calibration/headmix_sensitivity.py (stage 1 of head-wise mixed precision, docs/headmix.md)

    python -m pytest tests/test_headmix_sensitivity.py -v

Head sharding, metrics, video selection, and one video end to end on a tiny random Qwen2.5-VL: baseline and
variant rows, the baseline's eviction-score dump, resume. CPU only.
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS = os.path.join(ROOT, "scripts", "calibration")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import headmix_sensitivity as sens  # noqa: E402
from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION  # noqa: E402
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


class TestJsonlResume(unittest.TestCase):
    """A task killed during an append leaves an incomplete last line: resume drops it, corruption elsewhere fails"""

    ROW = {"kind": "variant", "video": "v.mp4", "flat_head": 5, "kl_full": 0.1}

    def _write(self, d, text):
        path = os.path.join(d, "shards", "s.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_truncated_last_line(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            full = json.dumps(self.ROW) + "\n"
            text = json.dumps({"kind": "baseline", "video": "v.mp4"}) + "\n" + full + \
                json.dumps({**self.ROW, "flat_head": 6})[:25]
            path = self._write(d, text)
            self.assertEqual(sens.finished_pairs(path), {("v.mp4", 5)})
            with open(path) as f:
                self.assertEqual(f.read(), text)  # reading alone does not rewrite
            rows = sens.read_jsonl(path, repair=True)
            self.assertEqual([r["kind"] for r in rows], ["baseline", "variant"])
            with open(path) as f:
                text = f.read()
            self.assertTrue(text.endswith(full))  # rewritten without the partial record
            sens.JsonlWriter(path)({**self.ROW, "flat_head": 6})
            self.assertEqual(sens.finished_pairs(path), {("v.mp4", 5), ("v.mp4", 6)})

    def test_complete_last_line_without_newline(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = self._write(d, json.dumps(self.ROW))
            self.assertEqual(len(sens.read_jsonl(path, repair=True)), 1)
            sens.JsonlWriter(path)({**self.ROW, "flat_head": 6})  # not glued onto the previous record
            self.assertEqual(sens.finished_pairs(path), {("v.mp4", 5), ("v.mp4", 6)})

    def test_corruption_elsewhere_is_an_error(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = self._write(d, json.dumps(self.ROW)[:20] + "\n" + json.dumps(self.ROW) + "\n")
            with self.assertRaisesRegex(ValueError, "line 1"):
                sens.finished_pairs(path)
            with self.assertRaisesRegex(ValueError, "line 1"):
                sens.read_jsonl(path, repair=True)
            with open(path) as f:
                self.assertEqual(len(f.readlines()), 2)  # left as it is


class TestShardProvenance(unittest.TestCase):
    """
    main() on the tiny model (evaluator, dataset and video loading patched): a shard is resumed only with the
    experiment fingerprint it was measured with, and its stored meta is never replaced
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        cls.rot = write_rotation_dir(os.path.join(cls.tmp.name, "rot"), 2, 64)
        cls.model = tiny_qwen25vl()
        cls.inputs = tiny_inputs(frames=24, grid_h=8, grid_w=12)[0]
        cls.video_list = os.path.join(cls.tmp.name, "videos.txt")
        with open(cls.video_list, "w") as f:
            f.write("vid.mp4\n")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    ITEM = {"video_name": "vid.mp4", "video": "/data/video/t/vid.mp4", "task_type": "t", "question_id": 3,
            "answer": "B", "prompt": "Which one?", "choices": ["(A) a", "(B) b", "(C) c", "(D) d"]}

    def _main(self, out, *extra, item=None, rot=None):
        from unittest import mock

        from vkv.qwen_inference_ovu import OfflineVideoEval
        tokenizer = types.SimpleNamespace(encode=lambda s, add_special_tokens=False: [10 + ord(s) - ord("A")])
        dataset = types.SimpleNamespace(data=[item or self.ITEM])

        def make(**kw):
            ev = OfflineVideoEval(**kw, model=self.model, processor=types.SimpleNamespace(tokenizer=tokenizer))
            ev.load_dataset = lambda *a: dataset
            ev.prepare_video_input = lambda *a: self.inputs
            return ev
        argv = ["headmix_sensitivity.py", "--model_path", "tiny/Qwen2.5-VL-tiny", "--oscar_rotation_dir", rot or self.rot,
                "--out_dir", out, "--video_list", self.video_list, "--head_start", "0", "--head_end", "4",
                "--block_size", "12", "--compress_frame_num", "8", "--query_ratio", "0.25", *extra]
        with mock.patch.object(sens, "OfflineVideoEval", make), mock.patch.object(sys, "argv", argv), \
                mock.patch("transformers.AutoConfig.from_pretrained", return_value=self.model.config):
            sens.main()

    def _files(self, out):
        shards = os.path.join(out, "shards")
        out = {}
        for name in ("heads_000_004.jsonl", "heads_000_004.json"):
            with open(os.path.join(shards, name)) as f:
                out[name] = f.read()
        return out

    def test_resume_refuses_other_settings(self):
        out = os.path.join(self.tmp.name, "out1")
        rot = write_rotation_dir(os.path.join(self.tmp.name, "rot1"), 2, 64)
        self._main(out, rot=rot)
        first = self._files(out)
        meta = json.loads(first["heads_000_004.json"])
        rows = [json.loads(line) for line in first["heads_000_004.jsonl"].splitlines()]
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["fingerprint"] == meta["fingerprint_sha256"] for r in rows))
        exp = meta["fingerprint"]["experiment"]
        self.assertEqual((exp["settings"]["block_size"], exp["settings"]["kivi_group_size"]), (12, 64))
        self.assertEqual(exp["oscar_rotation_sha256"]["calibration.json"], None)  # not in this rotation dir
        self.assertEqual(exp["oscar_rotation_sha256"][OSCAR_K_ROTATION], sens.file_sha256(
            os.path.join(rot, OSCAR_K_ROTATION)))
        self.assertEqual(exp["videos"][0]["question_id"], 3)
        self.assertEqual(meta["fingerprint"]["heads"], [0, 1, 2, 3])
        self.assertEqual(exp["settings"]["git_commit"], meta["git"]["commit"])
        # The reviewer's case: every pair done with block 8, rerun with block 99 -> refused, nothing rewritten
        for extra, item, what in ((["--block_size", "99"], None, "settings.block_size"),
                                  (["--kivi_group_size", "32"], None, "settings.kivi_group_size"),
                                  (["--tar_ratio", "0.4"], None, "settings.tar_ratio"),
                                  ([], {**self.ITEM, "question_id": 4}, "videos"),
                                  ([], {**self.ITEM, "prompt": "Another?"}, "question_sha256")):
            with self.subTest(what):
                with self.assertRaises(SystemExit) as cm:
                    self._main(out, *extra, item=item, rot=rot)
                self.assertIn("refusing to resume", str(cm.exception.code))
                self.assertIn(what, str(cm.exception.code))
                self.assertEqual(self._files(out), first)
        # Same settings: nothing rerun, the stored meta kept (only the progress fields change)
        self._main(out, rot=rot)
        again = self._files(out)
        self.assertEqual(again["heads_000_004.jsonl"], first["heads_000_004.jsonl"])
        meta2 = json.loads(again["heads_000_004.json"])
        for key in ("fingerprint", "fingerprint_sha256", "started", "git", "settings", "args"):
            self.assertEqual(meta2[key], meta[key], key)
        self.assertEqual([r["pairs_at_start"] for r in meta2["runs"]], [0, 4])
        # Other rotation files at the same path: refused
        shutil.copyfile(os.path.join(rot, OSCAR_V_ROTATION), os.path.join(rot, OSCAR_K_ROTATION))
        with self.assertRaises(SystemExit) as cm:
            self._main(out, rot=rot)
        self.assertIn(f"oscar_rotation_sha256.{OSCAR_K_ROTATION}", str(cm.exception.code))
        self.assertEqual(self._files(out), again)

    def test_partial_resume_and_foreign_rows(self):
        out = os.path.join(self.tmp.name, "out2")
        self._main(out)
        jsonl = os.path.join(out, "shards", "heads_000_004.jsonl")
        with open(jsonl) as f:
            lines = f.readlines()
        # A partial shard (heads 2, 3 not done) resumes only the missing pairs, with the same fingerprint
        with open(jsonl, "w") as f:
            f.writelines(lines[:3])
        with self.assertRaises(SystemExit):
            self._main(out, "--block_size", "9")
        with open(jsonl) as f:
            self.assertEqual(f.readlines(), lines[:3])
        self._main(out)
        with open(jsonl) as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual([r.get("flat_head") for r in rows], [None, 0, 1, None, 2, 3])
        self.assertEqual(len({r["fingerprint"] for r in rows}), 1)
        # A row with another fingerprint in the shard: refused
        rows[1]["fingerprint"] = "0" * 64
        with open(jsonl, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with self.assertRaisesRegex(SystemExit, "another fingerprint"):
            self._main(out)
        # Rows without a meta, or a meta without a fingerprint (older script): refused
        os.remove(os.path.join(out, "shards", "heads_000_004.json"))
        with self.assertRaisesRegex(SystemExit, "settings are unknown"):
            self._main(out)
        with open(os.path.join(out, "shards", "heads_000_004.json"), "w") as f:
            json.dump({"videos": ["vid.mp4"]}, f)
        with self.assertRaisesRegex(SystemExit, "no experiment fingerprint"):
            self._main(out)


class TestVideoAttention(unittest.TestCase):
    """frame_attention_mass against a full softmax over all stored keys; the share / entropy summary"""

    def _reference(self, cache, layer_idx, query, scaling, sys_len, T, frames):
        """Non-causal softmax of every query token over the layer's stored keys (dequantized), mean over the query
        tokens, float16 per key, summed per frame -> [Hq, frames + 1]"""
        Hq, n_rep = query.shape[1], query.shape[1] // cache.num_kv_heads
        out = torch.zeros(Hq, frames + 1, dtype=torch.float64)
        groups = cache.head_groups(layer_idx) if hasattr(cache, "head_groups") else [
            (None, torch.arange(cache.num_kv_heads), cache.layers[layer_idx])]
        for _, heads, layer in groups:
            k_q, _ = layer.dequant_range(0, layer.num_quant(), query.dtype)
            keys = torch.cat([layer.fp_k[0], k_q[0]], dim=1).float()  # [h, N, D]
            pos = torch.cat([layer.fp_positions().view(1, -1).expand(len(heads), -1), layer.pos[0].long()], dim=1)
            for j, h in enumerate(heads.tolist()):
                bins = sens._frame_bins(pos[j], sys_len, T, frames)
                for r in range(n_rep):
                    qh = h * n_rep + r
                    w = torch.softmax(query[0, qh].float() @ keys[j].T * scaling, dim=-1).mean(0).half().double()
                    out[qh].scatter_add_(0, bins, w)
        return out

    def test_matches_reference(self):
        from test_headmix import SYS, T, _mixed, _run, _stream, _uniform
        frames = 32
        for name, cache in (("kivi", _uniform(4)), ("oscar", _uniform(2)),
                            ("mixed", _mixed([[4, 2, 2, 4], [2, 2, 2, 4]]))):
            with self.subTest(name):
                _run(cache, frames_per_block=(12, 4, 4, 4, 4, 4))
                k, v = _stream(5, seed=9, heads=4)
                for l in range(2):
                    cache.update(k, v, l)  # the question tokens
                g = torch.Generator().manual_seed(3)
                query = (torch.randn(1, 8, 5, 64, generator=g) * 0.3).half()
                for l in range(2):
                    layer = cache.layers[l]
                    got = sens.frame_attention_mass(layer, query, 0.125, SYS, T, frames, k_tile=7)
                    ref = self._reference(cache, l, query, 0.125, SYS, T, frames)
                    self.assertEqual(got.shape, (8, frames + 1))
                    torch.testing.assert_close(got, ref, atol=2e-3, rtol=0)
                    # All the weight: video frames + system / question tokens (float16 rounding aside)
                    torch.testing.assert_close(got.sum(-1), torch.ones(8, dtype=torch.float64), atol=5e-3, rtol=0)
                    self.assertGreater(float(got[:, :frames].sum()), 0)

    def test_summary(self):
        frames = 4
        mass = torch.zeros(1, 4, frames + 1, dtype=torch.float64)  # 1 layer, 4 query heads, 2 KV heads
        mass[0, 0] = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.6])  # uniform over the frames: entropy 1
        mass[0, 1] = torch.tensor([0.3, 0.0, 0.0, 0.0, 0.7])  # one frame: entropy 0
        mass[0, 2] = torch.tensor([0.2, 0.2, 0.0, 0.0, 0.6])  # two frames: entropy 0.5
        mass[0, 3] = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])  # no video weight: undefined
        out = sens.video_attention_summary(mass, 2)
        self.assertEqual(out["frames"], 4)
        self.assertEqual(out["vis_share_q"], [[0.4, 0.3, 0.4, 0.0]])
        self.assertEqual(out["entropy_q"], [[1.0, 0.0, 0.5, None]])
        self.assertEqual(out["vis_share_kv"], [[0.35, 0.2]])
        self.assertEqual(out["entropy_kv"], [[0.5, None]])  # KV head 1: a query head undefined
        self.assertEqual((out["n_undefined_q"], out["n_undefined_kv"]), (1, 1))

    def test_hook_installed_only_during_forward(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        before = {n: ALL_ATTENTION_FUNCTIONS[n] for n in ("flash_attention_2", "sdpa")}
        va = sens.VideoAttention(tiny_qwen25vl(), 3, 8, 4)
        va.install()
        self.assertTrue(all(ALL_ATTENTION_FUNCTIONS[n] is not f for n, f in before.items()))
        va.remove()
        self.assertTrue(all(ALL_ATTENTION_FUNCTIONS[n] is f for n, f in before.items()))
        with self.assertRaisesRegex(RuntimeError, "no video attention"):
            va.summary(2)


class TestSensitivityRun(unittest.TestCase):
    """One video through run_video with the tiny model: 2 layers x 2 KV heads = 4 heads"""

    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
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
        # The baseline distribution, for the aggregator's cross-shard check: option probabilities, full-vocab top-k
        self.assertAlmostEqual(sum(base["option_probs"]), 1.0, places=9)
        self.assertEqual(len(base["option_probs"]), 4)
        self.assertEqual("ABCD"[int(np.argmax(base["option_probs"]))], base["answer"])
        self.assertEqual(len(base["topk_ids"]), sens.BASELINE_TOPK)
        self.assertEqual(base["topk_ids"][0], base["argmax"])
        self.assertEqual(base["topk_probs"], sorted(base["topk_probs"], reverse=True))
        self.assertTrue(0 < sum(base["topk_probs"]) <= 1 + 1e-9)
        # Video attention of the baseline: per KV head [layers][kv heads] and query head [layers][Hq]
        va = base["video_attention"]
        self.assertEqual((va["frames"], va["question_tokens"]), (48, 5))  # <|vision_end|> + 4 question tokens
        self.assertEqual((len(va["vis_share_kv"]), len(va["vis_share_kv"][0]), len(va["vis_share_q"][0])), (2, 2, 4))
        for row_s, row_e in zip(va["vis_share_kv"], va["entropy_kv"]):
            for share, ent in zip(row_s, row_e):
                self.assertTrue(0 < share < 1)
                self.assertTrue(ent is None or 0 <= ent <= 1)
        self.assertNotIn("video_attention", rows[1])
        # Measured cost of every run (CPU: no peak GPU memory)
        for r in rows:
            self.assertTrue(0 < r["prefill_s"] <= r["total_s"], r["kind"])
            self.assertEqual((r["peak_mem_alloc_bytes"], r["peak_mem_reserved_bytes"]), (None, None))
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
        self.assertEqual((rows2[0]["option_probs"], rows2[0]["topk_ids"], rows2[0]["topk_probs"]),
                         (base["option_probs"], base["topk_ids"], base["topk_probs"]))
        self.assertEqual(rows2[0]["video_attention"], base["video_attention"])
        first = next(r for r in rows[1:] if r["flat_head"] == 2)
        self.assertAlmostEqual(rows2[1]["kl_full"], first["kl_full"], places=9)

    def test_stats_exclude_answer_prefix(self):
        """Retained vision tokens and bytes are the prefill cache's: the answer-prefix tokens appended by the
        forward (<|vision_end|> + 4 question tokens here) are not counted as vision"""
        system_size, T, frames = sens.stream_dims(self.ev, self.inputs)
        for flat in (None, 1):
            bits = sens.variant_bits(2, 2, flat)
            _, stats, _, _ = sens._run_config(self.ev, self.inputs, bits, [0])
            self.ev.set_head_bits(bits)
            cache, _ = self.ev._block_wise_prefill_quant(self.inputs, self.inputs["input_ids"], system_size, T, frames)
            ref = cache.stats()
            self.assertEqual(stats["retained_vision_tokens_per_kv_head"], ref["retained_vision_tokens_per_kv_head"])
            self.assertEqual((stats["kv_bytes"], stats["retained_vision_tokens_per_head"]),
                             (ref["kv_bytes"], ref["retained_vision_tokens_per_head"]))
            # Every counted token is a video position
            for l in range(2):
                for _, heads, layer in cache.head_groups(l):
                    pos = torch.cat([layer.fp_positions().view(1, -1).expand(len(heads), -1), layer.pos[0].long()], 1)
                    video = ((pos >= system_size) & (pos < system_size + frames * T)).sum(1)
                    for j, h in enumerate(heads.tolist()):
                        self.assertEqual(stats["retained_vision_tokens_per_kv_head"][l][h], int(video[j]))

    def test_baseline_vs_itself_is_zero(self):
        base, _, _, _ = sens._run_config(self.ev, self.inputs, sens.variant_bits(2, 2, None), [0, 1])
        again, _, _, _ = sens._run_config(self.ev, self.inputs, sens.variant_bits(2, 2, None), [0, 1])
        for flat in range(4):
            m = sens.compare(base, again, flat // 2, flat % 2, 2, [10, 11, 12, 13])
            self.assertEqual((m["attn_out_mse"], m["attn_head_mse"], m["kl_full"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()


class TestTrackedDirtyFingerprint(unittest.TestCase):
    def test_untracked_file_does_not_mark_dirty(self):
        """review 2 (Codex): an untracked file must not change the fingerprint's dirty flag; a modified tracked file does"""
        import subprocess
        import tempfile
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "calibration"))
        import headmix_sensitivity as hs
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "t@t")
            run("config", "user.name", "t")
            with open(os.path.join(d, "a.txt"), "w") as f:
                f.write("x")
            run("add", "a.txt")
            run("commit", "-q", "-m", "init")
            self.assertFalse(hs.tracked_dirty(d))
            with open(os.path.join(d, "untracked.md"), "w") as f:
                f.write("note")
            self.assertFalse(hs.tracked_dirty(d))
            with open(os.path.join(d, "a.txt"), "w") as f:
                f.write("changed")
            self.assertTrue(hs.tracked_dirty(d))
