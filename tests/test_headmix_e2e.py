"""
End-to-end tests of --kv_bits mixed --head_bits through OfflineVideoEval with a tiny random Qwen2.5-VL (2 layers,
2 KV heads, 4 query heads, head_dim 64)

    python -m pytest tests/test_headmix_e2e.py -v

(a) all-4 head_bits == --kv_bits 4 --kv_quantizer kivi and (b) all-2 == --kv_bits 2 --kv_quantizer oscar: same cache
tensors, block log bytes, kept tokens and logits; a mixed prefill keeps its budgets and records the head_bits in the
config, accuracy.json and merged results; (d) invalid combinations and head_bits rejected; CLI.
CPU only; OSCAR rotations are random orthogonal matrices written in --oscar_rotation_dir layout.
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import HEADMIX_QUANTIZER, HeadMixKVCache  # noqa: E402
from test_headmix import TEST_TMP, _assert_same_layer, write_rotation_dir  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402


class TestHeadMixEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        cls.rot = write_rotation_dir(os.path.join(cls.tmp.name, "rot"), 2, 64)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "adaptive_pooling": True,
              "kivi_group_size": 64, "kivi_residual": 24, **kw}
        if kv_bits == 2 or kv_bits == "mixed":
            kw.setdefault("oscar_rotation_dir", self.rot)
        if kw.get("kv_quantizer") != "kivi" and kv_bits != "mixed":
            kw.pop("kivi_group_size")
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def _prefill_and_logits(self, ev, inputs, sys_len, T, frames):
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ids = inputs["input_ids"][:, -4:]
        pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            logits = self.model(ids, past_key_values=cache, position_ids=pos).logits
        return cache, logits

    def test_uniform_head_bits_match_uniform_runs(self):
        """(a) all-4 == --kv_bits 4 --kv_quantizer kivi; (b) all-2 == --kv_bits 2 --kv_quantizer oscar"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        for bits, quantizer in ((4, "kivi"), (2, "oscar")):
            with self.subTest(bits=bits):
                ev_mix = self._evaluator("mixed", head_bits=[[bits, bits]] * 2)
                ev_ref = self._evaluator(bits, kv_quantizer=quantizer)
                cache_mix, logits_mix = self._prefill_and_logits(ev_mix, inputs, sys_len, T, frames)
                cache_ref, logits_ref = self._prefill_and_logits(ev_ref, inputs, sys_len, T, frames)
                self.assertTrue(torch.equal(logits_mix, logits_ref))
                self.assertEqual(cache_mix.nbytes(), cache_ref.nbytes())
                for a, b in zip(cache_mix.layers, cache_ref.layers):
                    self.assertGreater(b.num_quant(), 0)
                    _assert_same_layer(self, a, b)
                keys = ("frame_end", "bytes_before", "compressed", "bytes_after_insert", "target_bytes",
                        "bytes_after_compress")
                self.assertGreater(sum(e["compressed"] for e in ev_ref.last_block_log), 1)
                self.assertEqual([{k: e.get(k) for k in keys} for e in ev_mix.last_block_log],
                                 [{k: e.get(k) for k in keys} for e in ev_ref.last_block_log])
                self.assertEqual(cache_mix.stats()["retained_vision_tokens_per_head"],
                                 cache_ref.stats()["retained_vision_tokens_per_head"])

    def test_mixed_prefill(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        ev = self._evaluator("mixed", head_bits=[[4, 2], [2, 4]])
        cache, logits = self._prefill_and_logits(ev, inputs, sys_len, T, frames)
        self.assertIsInstance(cache, HeadMixKVCache)
        self.assertTrue(bool(torch.isfinite(logits).all()))
        for e in ev.last_block_log:
            self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
            if e["compressed"]:
                self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
        st = cache.stats()
        vis = torch.tensor(st["retained_vision_tokens_per_kv_head"])
        self.assertEqual(vis[0, 1].item(), vis[1, 0].item())
        self.assertGreater(vis[0, 1].item(), vis[0, 0].item())  # INT2 head keeps more than INT4 head
        self.assertEqual((st["avg_kv_bits"], st["n_heads_4bit"], st["n_heads_2bit"]), (3.0, 2, 2))
        config = ev.experiment_config("mlvu")
        self.assertEqual(config["kv_bits"], "mixed")
        self.assertEqual(config["kv_quantizer"], HEADMIX_QUANTIZER)
        self.assertEqual(config["head_bits"], [[4, 2], [2, 4]])
        self.assertEqual((config["avg_kv_bits"], config["n_heads_4bit"], config["n_heads_2bit"]), (3.0, 2, 2))
        self.assertEqual((config["kivi_group_size"], config["kivi_residual"]), (64, 24))
        self.assertEqual(config["oscar_rotation_dir"], self.rot)
        self.assertIsNone(config["head_bits_path"])

    def test_prefill_cache_released(self):
        """No reference cycle: a finished mixed prefill's cache is freed without the garbage collector"""
        import gc
        import weakref
        inputs, sys_len, T, frames = tiny_inputs(frames=24, grid_h=8, grid_w=12)
        ev = self._evaluator("mixed", head_bits=[[4, 2], [2, 4]])
        gc.disable()
        try:
            cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
            refs = [weakref.ref(cache)] + [weakref.ref(c) for c in cache.group_caches.values()]
            del cache
            self.assertTrue(all(r() is None for r in refs))
        finally:
            gc.enable()

    def test_block_process_and_results(self):
        """head_bits from a file: path + sha256 in the config, accuracy.json and through merge_shards"""
        import hashlib
        import types

        from vkv.qwen_inference_ovu import save_results, summarize_results
        inputs, _, _, _ = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "bits.json")
            with open(path, "w") as f:
                json.dump({"head_bits": [[4, 2], [4, 4]], "ratio": 0.75}, f)
            ev = self._evaluator("mixed", head_bits=path)
            ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
                eos_token_id=0, decode=lambda ids, **kw: "A"))
            ev.MAX_GEN_TOKENS = 2
            ev.block_process(inputs)
            st = ev.last_stats
            self.assertEqual(st["kv_bits"], "mixed")
            self.assertTrue(st["kv_budget_ok"])
            self.assertEqual(st["n_heads_2bit"], 1)
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            config = ev.experiment_config("mlvu")
            self.assertEqual((config["head_bits_path"], config["head_bits_sha256"]), (os.path.abspath(path), sha))
            row = {"task_type": "t", "is_correct": True, **st}
            run = os.path.join(d, "run")
            for i in range(2):
                save_results(summarize_results([row], "mlvu", dict(config)), "mlvu",
                             os.path.join(run, "shards", f"shard_{i:02d}_of_02"))
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval", "merge_shards.py"), run], check=True,
                           capture_output=True)
            for out in (run, os.path.join(run, "shards", "shard_00_of_02")):
                with open(os.path.join(out, "accuracy.json")) as f:
                    acc = json.load(f)
                self.assertEqual((acc["avg_kv_bits"], acc["n_heads_4bit"], acc["n_heads_2bit"]), (3.5, 3, 1))
                self.assertEqual((acc["head_bits_path"], acc["head_bits_sha256"]), (os.path.abspath(path), sha))
                with open(os.path.join(out, "results.json")) as f:
                    res = json.load(f)
                self.assertEqual(res["experiment_config"]["head_bits"], [[4, 2], [4, 4]])
                self.assertEqual(res["efficiency"]["overall"]["num_samples"], 2 if out == run else 1)

    def test_accuracy_json_unchanged_without_head_bits(self):
        from vkv.qwen_inference_ovu import save_results, summarize_results
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            config = self._evaluator(4, kv_quantizer="kivi").experiment_config("mlvu")
            self.assertNotIn("head_bits", config)
            self.assertNotIn("avg_kv_bits", config)
            save_results(summarize_results([{"task_type": "t", "is_correct": True}], "mlvu", config), "mlvu", d)
            with open(os.path.join(d, "accuracy.json")) as f:
                self.assertEqual(set(json.load(f)), {"t", "Acc", "git_commit", "git_dirty"})

    def test_evict_dump_in_prefill(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        ev = self._evaluator("mixed", head_bits=[[4, 4], [4, 4]])
        ev.dump_evict = True
        cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        dump = ev.last_evict_dump
        self.assertEqual(dump["kept"].shape, (2, 2, frames * T))
        self.assertTrue(bool(dump["kept_matches_cache"]))
        self.assertEqual(dump["cand_count"].shape[0], sum(e["compressed"] for e in ev.last_block_log))
        self.assertTrue((dump["evict_step"] >= 0).any())
        self.assertIsNone(cache.evict_recorder)
        ev.dump_evict = False
        ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        self.assertIsNone(ev.last_evict_dump)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "needs head_bits"):
            self._evaluator("mixed")
        with self.assertRaisesRegex(ValueError, "head_bits needs kv_bits mixed"):
            self._evaluator(4, kv_quantizer="kivi", head_bits=[[4, 4], [4, 4]])
        with self.assertRaisesRegex(ValueError, "leave kv_quantizer"):
            self._evaluator("mixed", head_bits=[[4, 4], [4, 4]], kv_quantizer="kivi")
        with self.assertRaisesRegex(ValueError, "set by kv_bits mixed"):
            self._evaluator(4, kv_quantizer=HEADMIX_QUANTIZER)
        with self.assertRaisesRegex(ValueError, "oscar_rotation_dir"):
            self._evaluator("mixed", head_bits=[[4, 2], [4, 4]], oscar_rotation_dir=None)
        self._evaluator("mixed", head_bits=[[4, 4], [4, 4]], oscar_rotation_dir=None)  # all KIVI: no rotations
        with self.assertRaisesRegex(ValueError, "shape"):
            self._evaluator("mixed", head_bits=[[4, 2, 4, 2]] * 28)
        with self.assertRaisesRegex(ValueError, "4 \\(KIVI\\) or 2"):
            self._evaluator("mixed", head_bits=[[4, 8], [4, 4]])
        with self.assertRaises(NotImplementedError):
            self._evaluator("mixed", head_bits=[[4, 4], [4, 4]], equal_bytes=True)
        with self.assertRaises(NotImplementedError):
            self._evaluator("mixed", head_bits=[[4, 4], [4, 4]], dump_positions=1)
        with self.assertRaises(ValueError):
            self._evaluator(3)

    def test_cli(self):
        from vkv.qwen_inference_ovu import build_parser, resolve_kv_args
        parser = build_parser()

        def parse(*extra):
            return resolve_kv_args(parser, parser.parse_args(["--dataset", "mlvu", *extra]))

        args = parse()
        self.assertEqual((args.kv_bits, args.kv_quantizer, args.head_bits), (16, "minmax", None))
        args = parse("--kv_bits", "4", "--kv_quantizer", "kivi")
        self.assertEqual((args.kv_bits, args.kv_quantizer), (4, "kivi"))
        args = parse("--kv_bits", "mixed", "--head_bits", "b.json", "--kivi_group_size", "64")
        self.assertEqual((args.kv_bits, args.kv_quantizer, args.head_bits), ("mixed", HEADMIX_QUANTIZER, "b.json"))
        for bad in (["--kv_bits", "3"], ["--kv_bits", "mix"], ["--kv_bits", "mixed"],
                    ["--kv_bits", "mixed", "--head_bits", "b.json", "--kv_quantizer", "kivi"],
                    ["--kv_bits", "4", "--head_bits", "b.json"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(*bad)
        self.assertIsInstance(parser, argparse.ArgumentParser)


if __name__ == "__main__":
    unittest.main()
