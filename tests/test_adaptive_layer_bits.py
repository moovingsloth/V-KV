"""
Adaptive layer-wise 2-bit / 4-bit selection (--layer_bits_adaptive, adaptive_bits.py, docs/adaptive_layer_bits.md):
the selection rule on synthetic scores, the probe pieces (keep fraction, trial byte target, query tap, sink-removed
distance), the rebuilt cache (an adaptive prefill equals a static --layer_bits prefill with the bits it chose; bits
per video), the per-question log and provenance, the CLI, the submit script conditions, the summary script, and the
regression that runs without the flag are unchanged (static layermix prefills against the BASE_SHA code).

    python -m pytest tests/test_adaptive_layer_bits.py -v

CPU only, with the tiny random Qwen2.5-VL of tests/test_quant_kv.py (2 layers, 2 KV heads, head_dim 64).
"""

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vkv.adaptive_bits as adaptive_bits  # noqa: E402
from vkv.adaptive_bits import (QueryTap, expected_keep_fraction, select_low_layers, sink_removed_distance,  # noqa: E402
                           transplant_fp16, trial_target_bytes)
from vkv.quant_kv import HeadMixKVCache, QuantizedKVCache  # noqa: E402
from test_headmix import TEST_TMP, _assert_same_layer, random_rotations, write_rotation_dir  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

BASE_SHA = "1d38fbd"  # main before this feature (seeded sampling commit): static runs must be unchanged against it


class TestSelection(unittest.TestCase):
    def test_topk_exact_budget_and_ties(self):
        scores = [0.1, 0.5, 0.5, -0.2, 0.3]
        sel = select_low_layers(scores, 2, "probe_topk")
        self.assertEqual(sel["low_bit_layers"], [1, 2])
        self.assertEqual(sel["layer_bits"], [4, 2, 2, 4, 4])
        self.assertEqual(sel["n_2bit_layers"], 2)
        # tie at 0.5 broken by the lower layer index
        self.assertEqual(select_low_layers(scores, 1, "dist_topk")["low_bit_layers"], [1])
        for k in range(len(scores) + 1):
            with self.subTest(k=k):
                self.assertEqual(select_low_layers(scores, k, "probe_topk")["n_2bit_layers"], k)

    def test_deterministic(self):
        g = torch.Generator().manual_seed(0)
        scores = torch.randn(28, generator=g).tolist()
        first = select_low_layers(scores, 14, "probe_topk")
        for _ in range(3):
            self.assertEqual(select_low_layers(list(scores), 14, "probe_topk"), first)
        self.assertEqual(sum(b == 2 for b in first["layer_bits"]), 14)
        self.assertAlmostEqual(sum(first["layer_bits"]) / 28, 3.0)
        self.assertAlmostEqual(sum(select_low_layers(scores, 4, "probe_topk")["layer_bits"]) / 28, 26 / 7)

    def test_cap_threshold(self):
        scores = [0.3, -0.1, 0.0, 0.2, 0.5]
        self.assertEqual(select_low_layers(scores, 4, "probe_cap")["low_bit_layers"], [0, 3, 4])  # 0.0 not > 0
        self.assertEqual(select_low_layers(scores, 2, "probe_cap")["low_bit_layers"], [0, 4])  # cap binds
        self.assertEqual(select_low_layers([-1.0] * 5, 3, "probe_cap")["n_2bit_layers"], 0)

    def test_nonfinite_and_fallback(self):
        sel = select_low_layers([float("nan"), 0.2, float("inf"), 0.1], 2, "probe_topk")
        self.assertEqual(sel["nonfinite_layers"], [0, 2])
        self.assertEqual(sel["low_bit_layers"], [1, 3])  # non-finite ranks last (inf too)
        self.assertIsNone(sel["fallback"])
        sel = select_low_layers([float("nan")] * 4, 2, "probe_topk")
        self.assertEqual((sel["low_bit_layers"], sel["fallback"]), ([0, 1], "all_scores_nonfinite"))
        self.assertEqual(select_low_layers([float("nan")] * 4, 2, "probe_cap")["n_2bit_layers"], 0)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            select_low_layers([0.0] * 3, 4, "probe_topk")
        with self.assertRaisesRegex(ValueError, "must be one of"):
            select_low_layers([0.0] * 3, 1, "topk")


def _filled_layer(quantizer, bits, frames=12, T=8, sys_len=3, H=2, D=64, seed=0):
    """A one-layer QuantizedKVCache with `frames` frames of random FP16-path tokens appended (nothing compressed)"""
    rot = {}
    if quantizer == "oscar":
        rot = {"oscar_rot_k": random_rotations(1, D, 0), "oscar_rot_v": random_rotations(1, D, 1)}
    cache = QuantizedKVCache(1, H, D, bits, sys_len, quantizer=quantizer, kivi_group_size=16, kivi_residual=8, **rot)
    cache.frame_grid = (2, 4)
    g = torch.Generator().manual_seed(seed)
    n = sys_len + frames * T
    layer = cache.layers[0]
    layer.append(torch.randn(1, H, n, D, generator=g), torch.randn(1, H, n, D, generator=g))
    return cache, layer


class TestProbePieces(unittest.TestCase):
    T, R = 8, 2

    def test_trial_target_keeps_requested_tokens(self):
        for quantizer, bits in (("oscar", 2), ("kivi", 4), ("kivi", 2), ("minmax", 4)):
            for keep in (0, 16, 40, 64):
                with self.subTest(quantizer=quantizer, keep=keep):
                    cache, layer = _filled_layer(quantizer, bits)
                    target = trial_target_bytes(layer, keep, self.T, self.R)
                    layer.compress(target, self.T, self.R, "infinipot-v", 0.25)
                    self.assertLessEqual(layer.nbytes(), target)
                    if quantizer == "kivi":
                        self.assertGreaterEqual(layer.num_quant(), keep)
                        self.assertLessEqual(layer.num_quant(), keep + 16)
                    else:
                        self.assertEqual(layer.num_quant(), keep)

    def test_keep_fraction(self):
        c4, l4 = _filled_layer("kivi", 4)  # keep the caches: layers hold weak references to them
        c2, l2 = _filled_layer("oscar", 2)
        per_layer = 40_000
        f4 = expected_keep_fraction(l4, per_layer, self.T, self.R, total_frames=200)
        f2 = expected_keep_fraction(l2, per_layer, self.T, self.R, total_frames=200)
        self.assertGreater(f2, f4)  # 2 bits: more tokens in the same bytes
        self.assertLess(f4, 1.0)
        # a short video fits entirely; a tiny share keeps nothing
        self.assertEqual(expected_keep_fraction(l4, per_layer, self.T, self.R, total_frames=14), 1.0)
        self.assertEqual(expected_keep_fraction(l4, 10, self.T, self.R, total_frames=200), 0.0)
        # longer video -> smaller fraction
        self.assertLess(expected_keep_fraction(l2, per_layer, self.T, self.R, 400), f2)

    def test_query_tap(self):
        cache, layer = _filled_layer("kivi", 4)
        tap = QueryTap(5)
        tap.attach(cache)
        q = torch.randn(1, 4, 9, 64)
        layer.attend(q, 0.125)
        got, scaling = tap.get(0)
        self.assertTrue(torch.equal(got, q[:, :, -5:]))
        self.assertEqual(scaling, 0.125)
        tap.detach(cache)
        self.assertIsNone(layer.query_tap)
        with self.assertRaisesRegex(RuntimeError, "no queries"):
            QueryTap(3).get(0)
        with self.assertRaises(ValueError):
            QueryTap(0)

    def test_sink_removed_distance_matches_loop(self):
        cache, layer = _filled_layer("kivi", 4, frames=6)
        q = torch.randn(1, 4, 8, 64)
        got = sink_removed_distance(layer, q, 0.125, self.T, sink_frames=1)
        k = layer.fp_k[0].float()
        L, n, first = k.shape[1], q.shape[2], cache.sys_len + self.T
        vals = []
        for hq in range(4):
            for i in range(n):
                pq = L - n + i
                logits = torch.tensor([float(q[0, hq, i] @ k[hq // 2, j]) * 0.125 for j in range(pq + 1)])
                p = logits.softmax(0)[first:]
                p = p / p.sum()
                d = torch.tensor([(pq - j) / max(1, pq - first) for j in range(first, pq + 1)])
                vals.append(float((p * d).sum()))
        self.assertAlmostEqual(got, sum(vals) / len(vals), places=5)
        self.assertTrue(0.0 <= got <= 1.0)

    def test_distance_prefers_far_keys(self):
        """A query that matches only an early key has a larger distance than one matching only recent keys"""
        cache, layer = _filled_layer("kivi", 4, frames=6)
        k = layer.fp_k
        far, near = cache.sys_len + self.T + 1, k.shape[2] - 3
        q_far = (k[:, :1, far:far + 1] * 50).expand(1, 2, 4, 64).contiguous()
        q_near = (k[:, :1, near:near + 1] * 50).expand(1, 2, 4, 64).contiguous()
        d_far = sink_removed_distance(layer, torch.cat([q_far, q_far], 1), 1.0, self.T)
        d_near = sink_removed_distance(layer, torch.cat([q_near, q_near], 1), 1.0, self.T)
        self.assertGreater(d_far, d_near)

    def test_transplant_refuses_compressed_cache(self):
        rot = {"oscar_rot_k": random_rotations(1, 64, 0), "oscar_rot_v": random_rotations(1, 64, 1)}
        old = HeadMixKVCache(1, 2, 64, [[4, 4]], sys_len=3, kivi_group_size=16, kivi_residual=8)
        new = HeadMixKVCache(1, 2, 64, [[2, 2]], sys_len=3, kivi_group_size=16, kivi_residual=8, **rot)
        old.frame_grid = (2, 4)
        g = torch.Generator().manual_seed(0)
        old.update(torch.randn(1, 2, 3 + 96, 64, generator=g), torch.randn(1, 2, 3 + 96, 64, generator=g), 0)
        transplant_fp16(old, new)
        self.assertIs(new.layers[0].fp_k, old.layers[0].fp_k)
        self.assertEqual((new.layers[0].seen, new.frame_grid), (99, (2, 4)))
        old.compress(old.nbytes() // 2, 8, 2, "infinipot-v", 0.25)
        with self.assertRaisesRegex(RuntimeError, "already compressed"):
            transplant_fp16(old, new)
        with self.assertRaisesRegex(NotImplementedError, "one bit width per layer"):
            transplant_fp16(HeadMixKVCache(1, 2, 64, [[4, 2]], sys_len=3, **rot), new)


class TestAdaptiveEndToEnd(unittest.TestCase):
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

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "adaptive_pooling": True,
              "kivi_group_size": 64, "kivi_residual": 24, "oscar_rotation_dir": self.rot, "kv_bits": "mixed", **kw}
        with contextlib.redirect_stdout(io.StringIO()):
            return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    def _prefill_and_logits(self, ev, inputs, sys_len, T, frames):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ids = inputs["input_ids"][:, -4:]
        pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            logits = self.model(ids, past_key_values=cache, position_ids=pos).logits
        return cache, logits, out.getvalue()

    def test_adaptive_equals_static_with_chosen_bits(self):
        """Each method: the rebuilt cache and logits equal a static --layer_bits run with the bits it chose"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        for method in ("probe_topk", "probe_cap", "dist_topk"):
            with self.subTest(method=method):
                ev = self._evaluator(layer_bits_adaptive=method, adaptive_budget_low_layers=1)
                cache, logits, log = self._prefill_and_logits(ev, inputs, sys_len, T, frames)
                rec = ev.last_adaptive
                self.assertEqual((rec["method"], rec["budget_low_layers"], rec["decision_step"]), (method, 1, 0))
                self.assertEqual((rec["decision_block"], rec["decision_frame"]), (1, 8))  # after block 0 (8 frames)
                self.assertEqual(len(rec["scores"]), 2)
                self.assertTrue(all(math.isfinite(s) for s in rec["scores"]))
                self.assertIsNone(rec["fallback"])
                if method == "probe_cap":
                    self.assertLessEqual(rec["n_2bit_layers"], 1)
                    self.assertEqual(rec["n_2bit_layers"], min(1, sum(s > 0 for s in rec["scores"])))
                else:
                    self.assertEqual(rec["n_2bit_layers"], 1)
                if method != "dist_topk":
                    for key in ("err_4bit", "err_2bit", "keep_frac_4bit", "keep_frac_2bit", "kept_4bit", "kept_2bit"):
                        self.assertEqual(len(rec[key]), 2, key)
                    self.assertEqual(rec["scores"], [a - b for a, b in zip(rec["err_4bit"], rec["err_2bit"])])
                self.assertIn(f"[adaptive-bits] method={method} K=1 frame=8/48", log)
                # the cache holds the chosen bits per layer
                self.assertEqual(cache.head_bits.tolist(), [[b] * 2 for b in rec["layer_bits"]])
                for li, b in enumerate(rec["layer_bits"]):
                    self.assertEqual(cache.layers[li].cache.bits, b)
                # same as the static run with those bits
                static = self._evaluator(layer_bits=rec["layer_bits"])
                ref_cache, ref_logits, _ = self._prefill_and_logits(static, inputs, sys_len, T, frames)
                self.assertTrue(torch.equal(logits, ref_logits))
                self.assertEqual(cache.nbytes(), ref_cache.nbytes())
                for a, b in zip(cache.layers, ref_cache.layers):
                    self.assertGreater(b.num_quant(), 0)
                    _assert_same_layer(self, a, b)
                # Block 0 ran on the all-4 placeholder (its bit summary differs); every byte count is the same, and
                # every block from the decision on is identical
                log, ref_log = (_untimed(json.dumps(x.last_block_log)) for x in (ev, static))
                self.assertEqual(log[1:], ref_log[1:])
                for key in ("frame_start", "frame_end", "bytes_before", "bytes_after_insert", "kv_bytes",
                            "budget_pre", "budget_post", "compressed", "retained_vision_tokens_per_head"):
                    self.assertEqual(log[0][key], ref_log[0][key], key)

    def test_probe_leaves_cache_untouched(self):
        """The trial compressions share the FP16 tensors but never write them"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        ev = self._evaluator(layer_bits_adaptive="probe_topk", adaptive_budget_low_layers=1)
        seen = {}
        real_probe = adaptive_bits.probe_scores

        def spy(cache, *args, **kw):
            before = [(l.fp_k.clone(), l.fp_v.clone()) for l in cache.layers]
            out = real_probe(cache, *args, **kw)
            seen["same"] = all(torch.equal(k, l.fp_k) and torch.equal(v, l.fp_v)
                               for (k, v), l in zip(before, cache.layers))
            return out

        import vkv.qwen_inference_ovu as qwen_inference_ovu
        qwen_inference_ovu.probe_scores = spy
        try:
            self._prefill_and_logits(ev, inputs, sys_len, T, frames)
        finally:
            qwen_inference_ovu.probe_scores = real_probe
        self.assertTrue(seen["same"])

    def test_bits_per_video(self):
        """One evaluator, two videos with different decisions: each prefill builds its cache with its own bits"""
        import vkv.qwen_inference_ovu as qwen_inference_ovu
        inputs, sys_len, T, frames = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        ev = self._evaluator(layer_bits_adaptive="probe_topk", adaptive_budget_low_layers=1)
        real = qwen_inference_ovu.select_low_layers
        forced = iter([[0.0, 1.0], [1.0, 0.0]])
        qwen_inference_ovu.select_low_layers = lambda scores, k, m: real(next(forced), k, m)
        try:
            caches = [self._prefill_and_logits(ev, inputs, sys_len, T, frames)[0] for _ in range(2)]
        finally:
            qwen_inference_ovu.select_low_layers = real
        self.assertEqual(caches[0].head_bits[:, 0].tolist(), [4, 2])
        self.assertEqual(caches[1].head_bits[:, 0].tolist(), [2, 4])
        self.assertEqual(ev.last_adaptive["low_bit_layers"], [0])
        # the placeholder all-4 bits of the evaluator are untouched
        self.assertEqual(ev.head_bits.unique().tolist(), [4])

    def test_no_compression_video(self):
        """A video that fits in one block is never compressed: no decision, bits unused"""
        inputs, sys_len, T, frames = tiny_inputs(frames=8, grid_h=8, grid_w=12)
        ev = self._evaluator(layer_bits_adaptive="probe_cap", adaptive_budget_low_layers=1)
        cache, logits, log = self._prefill_and_logits(ev, inputs, sys_len, T, frames)
        rec = ev.last_adaptive
        self.assertEqual((rec["decision_step"], rec["n_2bit_layers"], rec["fallback"]), (None, None, "no_compression"))
        self.assertNotIn("frame=", log)
        self.assertTrue(all(layer.query_tap is None and layer.num_quant() == 0 for layer in cache.layers))

    def test_question_stats_config_and_summaries(self):
        from vkv.qwen_inference_ovu import save_results, summarize_results
        inputs, _, _, _ = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        ev = self._evaluator(layer_bits_adaptive="probe_cap", adaptive_budget_low_layers=1)
        ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            eos_token_id=0, decode=lambda ids, **kw: "A"))
        ev.MAX_GEN_TOKENS = 2
        with contextlib.redirect_stdout(io.StringIO()):
            ev.block_process(inputs)
        st = ev.last_stats
        self.assertTrue(st["kv_budget_ok"])
        rec = st["adaptive_layer_bits"]
        self.assertEqual(st["n_2bit_layers"], rec["n_2bit_layers"])
        self.assertEqual(st["layer_bits"], rec["layer_bits"])
        self.assertEqual(st["n_heads_2bit"], 2 * rec["n_2bit_layers"])
        self.assertGreaterEqual(st["adaptive_decision_time_s"], 0.0)
        for key in ("retained_vision_tokens_per_head", "retained_vision_tokens_per_kv_head"):
            self.assertIn(key, st)
        json.dumps(st)  # the row goes to partial.jsonl
        config = ev.experiment_config("mlvu")
        self.assertEqual(config["layer_bits_adaptive"], {
            "method": "probe_cap", "budget_low_layers": 1, "version": adaptive_bits.ADAPTIVE_VERSION,
            "decision": "first compression of each video, fixed afterwards", "query_frames": 1,
            "cap_threshold": 0.0})
        self.assertEqual((config["kv_quantizer"], config["mixed_2bit_quantizer"]), ("kivi+oscar", "oscar"))
        self.assertEqual(config["oscar_rotation_dir"], self.rot)  # 2-bit layers possible: OSCAR recorded
        self.assertEqual(config["kivi_group_size"], 64)
        for key in ("head_bits", "layer_bits", "high_bit_layers", "layer_bits_path"):
            self.assertNotIn(key, config)
        rows = [{"task_type": "t", "is_correct": True, **st},
                {"task_type": "t", "is_correct": False, **st, "n_2bit_layers": None},
                {"task_type": "t", "is_correct": True, **st, "n_2bit_layers": 0}]
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            save_results(summarize_results(rows, "mlvu", dict(config)), "mlvu", d)
            with open(os.path.join(d, "accuracy.json")) as f:
                acc = json.load(f)
            with open(os.path.join(d, "efficiency.json")) as f:
                eff = json.load(f)["overall"]
        self.assertEqual(acc["layer_bits_adaptive"]["method"], "probe_cap")
        n = st["n_2bit_layers"]
        self.assertEqual((eff["n_undecided"], eff["n_2bit_layers_min"], eff["n_2bit_layers_max"]),
                         (1, min(n, 0), max(n, 0)))
        self.assertAlmostEqual(eff["n_2bit_layers_mean"], n / 2)
        self.assertEqual(acc["n_undecided"], 1)

    def test_static_runs_record_nothing_new(self):
        """Without the flag: no adaptive keys in the config, the rows or the efficiency summary"""
        from vkv.qwen_inference_ovu import summarize_results
        inputs, _, _, _ = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        ev = self._evaluator(layer_bits=[4, 2])
        ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            eos_token_id=0, decode=lambda ids, **kw: "A"))
        ev.MAX_GEN_TOKENS = 2
        with contextlib.redirect_stdout(io.StringIO()):
            ev.block_process(inputs)
        for key in ("adaptive_layer_bits", "n_2bit_layers", "low_bit_layers", "layer_bits", "adaptive_decision_time_s"):
            self.assertNotIn(key, ev.last_stats)
        config = ev.experiment_config("videomme")
        self.assertNotIn("layer_bits_adaptive", config)
        self.assertEqual(config["layer_bits"], [4, 2])
        eff = summarize_results([{"task_type": "t", "is_correct": True, **ev.last_stats}], "mlvu", config)["efficiency"]
        self.assertNotIn("n_2bit_layers_mean", eff["overall"])

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "needs kv_bits mixed"):
            self._evaluator(kv_bits=4, kv_quantizer="kivi", layer_bits_adaptive="probe_topk",
                            adaptive_budget_low_layers=1)
        with self.assertRaisesRegex(ValueError, "do not give head_bits / layer_bits"):
            self._evaluator(layer_bits=[4, 2], layer_bits_adaptive="probe_topk", adaptive_budget_low_layers=1)
        with self.assertRaisesRegex(ValueError, "needs adaptive_budget_low_layers"):
            self._evaluator(layer_bits_adaptive="probe_topk")
        with self.assertRaisesRegex(ValueError, "needs layer_bits_adaptive"):
            self._evaluator(layer_bits=[4, 2], adaptive_budget_low_layers=1)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            self._evaluator(layer_bits_adaptive="top4", adaptive_budget_low_layers=1)
        for k in (0, 2):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, r"in 1\.\.1"):
                self._evaluator(layer_bits_adaptive="probe_topk", adaptive_budget_low_layers=k)
        with self.assertRaisesRegex(ValueError, "oscar_rotation_dir"):
            self._evaluator(layer_bits_adaptive="probe_topk", adaptive_budget_low_layers=1, oscar_rotation_dir=None)
        # 2-bit KIVI ablation format needs no rotations
        ev = self._evaluator(layer_bits_adaptive="dist_topk", adaptive_budget_low_layers=1, oscar_rotation_dir=None,
                             mixed_2bit_quantizer="kivi")
        self.assertEqual(ev.experiment_config("mlvu")["kv_quantizer"], "kivi-mixed")

    def test_cli(self):
        from vkv.qwen_inference_ovu import build_parser, resolve_kv_args
        parser = build_parser()

        def parse(*extra):
            return resolve_kv_args(parser, parser.parse_args(["--dataset", "mlvu", *extra]))

        args = parse("--kv_bits", "mixed", "--layer_bits_adaptive", "probe_cap", "--adaptive_budget_low_layers", "14")
        self.assertEqual((args.layer_bits_adaptive, args.adaptive_budget_low_layers), ("probe_cap", 14))
        self.assertEqual((args.layer_bits, args.head_bits, args.kv_quantizer), (None, None, "kivi+oscar"))
        args = parse("--kv_bits", "mixed", "--layer_bits", "x.json")
        self.assertEqual((args.layer_bits_adaptive, args.adaptive_budget_low_layers), (None, None))
        for bad in (["--kv_bits", "mixed", "--layer_bits_adaptive", "probe_topk"],
                    ["--kv_bits", "mixed", "--layer_bits", "x.json", "--adaptive_budget_low_layers", "4"],
                    ["--kv_bits", "4", "--layer_bits_adaptive", "probe_topk", "--adaptive_budget_low_layers", "4"],
                    ["--kv_bits", "mixed", "--layer_bits", "x.json", "--layer_bits_adaptive", "probe_topk",
                     "--adaptive_budget_low_layers", "4"],
                    ["--kv_bits", "mixed", "--high_bit_layers", "1", "--layer_bits_adaptive", "dist_topk",
                     "--adaptive_budget_low_layers", "4"],
                    ["--kv_bits", "mixed", "--layer_bits_adaptive", "top4", "--adaptive_budget_low_layers", "4"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(*bad)


# Static layermix prefill (cache tensors, logits, block log, config) of the code in `code_dir`, printed as a .pt path
REGRESSION_SCRIPT = r"""
import json, os, sys, types, torch, contextlib, io
code_dir, tests_dir, rot, out, lb_file = sys.argv[1:6]
torch.set_num_threads(1)  # deterministic CPU reductions: both processes must compute bit-identical tensors
sys.path.insert(0, code_dir)
if os.path.isdir(os.path.join(code_dir, "vkv")):
    from vkv.qwen_inference_ovu import OfflineVideoEval
else:
    import dataset_utils, kvcache_utils, quant_kv, qwen_inference_ovu
    vkv_pkg = types.ModuleType("vkv")
    vkv_pkg.__path__ = []
    vkv_pkg.dataset_utils = dataset_utils
    vkv_pkg.kvcache_utils = kvcache_utils
    vkv_pkg.quant_kv = quant_kv
    vkv_pkg.qwen_inference_ovu = qwen_inference_ovu
    sys.modules["vkv"] = vkv_pkg
    sys.modules["vkv.dataset_utils"] = dataset_utils
    sys.modules["vkv.kvcache_utils"] = kvcache_utils
    sys.modules["vkv.quant_kv"] = quant_kv
    sys.modules["vkv.qwen_inference_ovu"] = qwen_inference_ovu
    OfflineVideoEval = qwen_inference_ovu.OfflineVideoEval
sys.path.insert(1, tests_dir)
from test_quant_kv import tiny_inputs, tiny_qwen25vl
model = tiny_qwen25vl()
res = {}
for name, kw in (("lb42", dict(kv_bits="mixed", layer_bits=[4, 2])), ("lb24", dict(kv_bits="mixed", layer_bits=[2, 4])),
                 ("lb44", dict(kv_bits="mixed", layer_bits=[4, 4])),
                 # Fixed layer lists in the configs/layermix forms: a .json file and a high_bit_layers dict
                 ("lbfile", dict(kv_bits="mixed", layer_bits=lb_file)),
                 ("lbdict", dict(kv_bits="mixed", layer_bits={"high_bit_layers": [0], "high_bits": 4, "low_bits": 2})),
                 ("hb", dict(kv_bits="mixed", head_bits=[[4, 2], [2, 4]])),
                 ("int4", dict(kv_bits=4, kv_quantizer="kivi"))):
    kw = dict(block_size=8, compress_frame_num=6, compression_method="infinipot-v", adaptive_pooling=True,
              kivi_group_size=64, kivi_residual=24, oscar_rotation_dir=rot, **kw)
    if kw["kv_bits"] == 4:
        kw.pop("oscar_rotation_dir")
    with contextlib.redirect_stdout(io.StringIO()):
        ev = OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=model, processor=object(), **kw)
    inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
    cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
    ids = inputs["input_ids"][:, -4:]
    pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
    with torch.no_grad():
        logits = model(ids, past_key_values=cache, position_ids=pos).logits
    layers = []
    for l in range(len(cache.layers)):
        groups = cache.head_groups(l) if hasattr(cache, "head_groups") else [(None, None, cache.layers[l])]
        for _, _, layer in groups:
            layers.append([None if t is None else t.clone() for t in layer._tensors()] + [layer.seen, layer.fp_carry])
    config = {k: v for k, v in ev.experiment_config("videomme").items() if k not in ("git_commit", "git_dirty")}
    sel = None if getattr(ev, "layer_bits", None) is None else ev.layer_bits.tolist()
    res[name] = {"logits": logits, "layers": layers, "layer_bits": sel, "log": json.dumps(ev.last_block_log, sort_keys=True),
                 "stats": json.dumps(cache.stats(), sort_keys=True), "config": json.dumps(config, sort_keys=True)}
torch.save(res, out)
"""


def _untimed(text):
    """JSON text without the wall-clock fields (compress_time etc.), which differ between runs"""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if "time" not in k}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    return strip(json.loads(text))


class TestStaticRegression(unittest.TestCase):
    """Without --layer_bits_adaptive, static layermix (fixed layer lists: list, .json file, high_bit_layers dict) /
    headmix / uniform prefills equal the code before the adaptive feature (BASE_SHA): same layer selection, same
    quantized cache tensors, logits, block log, stats and config"""

    def test_static_runs_unchanged(self):
        if subprocess.run(["git", "cat-file", "-e", f"{BASE_SHA}^{{commit}}"], cwd=ROOT,
                          capture_output=True).returncode != 0:
            self.skipTest(f"commit {BASE_SHA} not available")
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            old = os.path.join(d, "old")
            os.makedirs(old)
            for name in ("qwen_inference_ovu.py", "quant_kv.py", "kvcache_utils.py", "dataset_utils.py"):
                src = subprocess.run(["git", "show", f"{BASE_SHA}:{name}"], cwd=ROOT, capture_output=True,
                                     check=True).stdout
                with open(os.path.join(old, name), "wb") as f:
                    f.write(src)
            rot = write_rotation_dir(os.path.join(d, "rot"), 2, 64)
            lb_file = os.path.join(d, "lb_high1.json")  # same path for both runs: it is recorded in the config
            with open(lb_file, "w") as f:
                json.dump({"high_bit_layers": [1], "high_bits": 4, "low_bits": 2}, f)
            outs = {}
            for label, code_dir in (("old", old), ("new", os.path.abspath(ROOT))):
                outs[label] = os.path.join(d, f"{label}.pt")
                r = subprocess.run([sys.executable, "-c", REGRESSION_SCRIPT, code_dir, os.path.dirname(
                    os.path.abspath(__file__)), rot, outs[label], lb_file], capture_output=True, text=True,
                    env=dict(os.environ, PYTHONHASHSEED="0"))
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            old_res, new_res = torch.load(outs["old"]), torch.load(outs["new"])
        self.assertEqual(sorted(old_res), sorted(new_res))
        for name in old_res:
            with self.subTest(run=name):
                a, b = old_res[name], new_res[name]
                self.assertEqual(a["layer_bits"], b["layer_bits"])  # same fixed layer selection
                self.assertTrue(torch.equal(a["logits"], b["logits"]))
                for key in ("log", "stats", "config"):
                    self.assertEqual(_untimed(a[key]), _untimed(b[key]), key)
                self.assertEqual(len(a["layers"]), len(b["layers"]))
                for la, lb in zip(a["layers"], b["layers"]):
                    for x, y in zip(la, lb):
                        if torch.is_tensor(x):
                            self.assertTrue(torch.equal(x, y))
                        else:
                            self.assertEqual(x, y)


class TestScripts(unittest.TestCase):
    def test_submit_script_conditions(self):
        with open(os.path.join(ROOT, "scripts", "eval", "submit_layermix_eval.sh")) as f:
            body = f.read().split("set -euo pipefail", 1)[1]
        self.assertIn('[[ "$1" =~ ^ada_(probe_topk|probe_cap|dist_topk)_lo([0-9]+)$ ]]', body)
        self.assertIn("--kv_bits mixed --layer_bits_adaptive ${BASH_REMATCH[1]} --adaptive_budget_low_layers "
                      "${BASH_REMATCH[2]} --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR", body)
        self.assertIn("""grep -q -- '"--layer_bits_adaptive"' vkv/qwen_inference_ovu.py""", body)
        self.assertNotIn("--mixed_2bit_quantizer", body)

    @unittest.skipUnless(os.path.isdir("/data/dlehddnjs245"), "seraph only (OSCAR rotations, git worktree)")
    def test_submit_script_dry_run(self):
        """DRY_RUN=1 on a clean checkout: Video-MME short / medium / long and MLVU commands of the ada_* conditions;
        skipped when the checkout has modified tracked files (the script refuses them)"""
        if subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip():
            self.skipTest("modified tracked files")
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        conds = "ada_probe_topk_lo4 ada_probe_cap_lo14"

        def dry(**env):
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as out:
                e = {**os.environ, "WT": os.path.abspath(ROOT), "EXPECTED_SHA": sha, "DRY_RUN": "1", "CONDS": conds,
                     "OUTPUT_DIR": out, **env}
                r = subprocess.run(["bash", "scripts/eval/submit_layermix_eval.sh"], cwd=ROOT, env=e, capture_output=True,
                                   text=True)
            return r, [line for line in r.stdout.splitlines() if line.startswith("(lmix-")]

        r, cmds = dry(SPLITS="short medium long")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(cmds), 2 * (2 + 2 + 4))
        for c in cmds:
            self.assertIn("--kv_bits mixed --layer_bits_adaptive", c)
            self.assertIn("--kivi_group_size 64 --oscar_rotation_dir", c)
            self.assertNotIn("--layer_bits ", c)
            self.assertNotIn("--do_sample", c)
        self.assertTrue(any(c.startswith(f"(lmix-{sha}-ada_probe_topk_lo4-long-3of4)") and
                            "--layer_bits_adaptive probe_topk --adaptive_budget_low_layers 4" in c and
                            f"EXP_TAG=layermix_ada_probe_topk_lo4_vmmelong_6k_pool_{sha} " in c and
                            "--durations long" in c for c in cmds))
        self.assertTrue(any(c.startswith(f"(lmix-{sha}-ada_probe_cap_lo14-medium-1of2)") and "TOTAL_SHARDS=2" in c
                            for c in cmds))
        r, cmds = dry(DATASET="mlvu")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(cmds), 16)
        self.assertTrue(any(c.startswith(f"(lmix-{sha}-ada_probe_cap_lo14-mlvu-7of8)") and "DATASET=mlvu" in c and
                            "--adaptive_budget_low_layers 14" in c and "--durations" not in c for c in cmds))
        r, cmds = dry(SMOKE="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(cmds), 2)
        self.assertTrue(all("--max_samples 2" in c and "-smoke)" in c.split()[0] for c in cmds))
        r, _ = dry(CONDS="ada_topk_lo4")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("adaptive condition must be", r.stderr)

    def test_summary_rows(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
        from layermix_summary import RUN_RE, rows_of
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "results.json")
            rs = [{"is_correct": i % 2 == 0, "inference_time": 2.0, "n_2bit_layers": n,
                   "retained_vision_tokens_per_head": 100.0 + i, "retained_vision_tokens_per_head_4bit": 90.0,
                   "retained_vision_tokens_per_head_2bit": None if n == 0 else 180.0}
                  for i, n in enumerate([4, 2, None, 0])]
            with open(path, "w") as f:
                json.dump({"results": rs, "experiment_config": {"dataset": "mlvu", "kv_quantizer": "kivi+oscar"}}, f)
            (row,) = rows_of(path, "ada_probe_cap_lo4", ["short", "medium", "long", "mlvu"])
            self.assertEqual((row["split"], row["n"], row["accuracy"]), ("mlvu", 4, 0.5))
            self.assertEqual((row["n_2bit_layers_mean"], row["n_2bit_layers_min"], row["n_2bit_layers_max"],
                              row["n_undecided"]), (2.0, 0, 4, 1))
            self.assertEqual((row["retained_vision_tokens"], row["retained_vision_tokens_2bit"]), (101.5, 180.0))
            # static run: count from layer_bits
            with open(path, "w") as f:
                json.dump({"results": [{"duration": "long", "is_correct": True}],
                           "experiment_config": {"dataset": "videomme", "layer_bits": [4, 2, 2]}}, f)
            (row,) = rows_of(path, "c", ["long"])
            self.assertEqual((row["n_2bit_layers_mean"], row["n_undecided"]), (2, None))
        self.assertEqual(RUN_RE.match("layermix_ada_dist_topk_lo14_mlvu_6k_pool_abc").group(1), "ada_dist_topk_lo14")
        self.assertEqual(RUN_RE.match("layermix_long4lo_vmmemedium_6k_pool_abc").group(1), "long4lo")


if __name__ == "__main__":
    unittest.main()
