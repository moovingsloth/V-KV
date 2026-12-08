"""
Tests for the error -> accuracy hook: attention KL (scripts/analysis/kl_accuracy_corr.py) and the correlation statistics
(scripts/analysis/analyze_kl_accuracy.py). CPU only, no model.

    python -m unittest discover -s tests -v
"""

import json
import math
import os
import random
import sys
import tempfile
import types
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_kl_accuracy import analyze, correlate, correlation_pvalue, pearson, rankdata  # noqa: E402
from kl_accuracy_corr import (MODES, KLProbe, attention_divergence, build_parser, check_config,  # noqa: E402
                              check_oscar_args, load_finished, question_ids, run_config, topk_retention)
from vkv.quant_kv import KeptKVQuantizer  # noqa: E402
from test_kl_oscar import oscar_codec_factory  # noqa: E402


def _brute_force(q, k_ref, v_ref, k_quant, v_quant, scaling):
    """One query head and query token at a time, plain softmax over the keys the query may see"""
    Hq, Q, _ = q.shape
    Hk, L, _ = k_ref.shape
    kl = torch.zeros(Hq, Q, dtype=torch.float64)
    err = torch.zeros(Hq, Q, dtype=torch.float64)
    for h in range(Hq):
        g = h // (Hq // Hk)
        for t in range(Q):
            n = L - Q + t + 1  # causal: query t sits at key position L - Q + t
            qt = q[h, t].double()
            p = torch.softmax(k_ref[g, :n].double() @ qt * scaling, dim=0)
            pq = torch.softmax(k_quant[g, :n].double() @ qt * scaling, dim=0)
            kl[h, t] = (p * (p.log() - pq.log())).sum()
            o, oq = p @ v_ref[g, :n].double(), pq @ v_quant[g, :n].double()
            err[h, t] = (oq - o).norm() / o.norm()
    return kl, err


class AttentionDivergenceTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.Hq, self.Hk, self.Q, self.L, self.D = 6, 2, 4, 11, 16
        self.q = torch.randn(self.Hq, self.Q, self.D, generator=g)
        self.k = torch.randn(self.Hk, self.L, self.D, generator=g)
        self.v = torch.randn(self.Hk, self.L, self.D, generator=g)
        self.kq = self.k + 0.3 * torch.randn(self.Hk, self.L, self.D, generator=g)
        self.vq = self.v + 0.3 * torch.randn(self.Hk, self.L, self.D, generator=g)
        self.scaling = self.D ** -0.5

    def test_identical_cache_has_zero_error(self):
        kl, err = attention_divergence(self.q, self.k, self.v, self.k, self.v, self.scaling)
        self.assertEqual(kl.shape, (self.Hq, self.Q))
        self.assertTrue(torch.allclose(kl, torch.zeros_like(kl), atol=1e-6))
        self.assertTrue(torch.allclose(err, torch.zeros_like(err), atol=1e-6))

    def test_matches_brute_force_causal_gqa(self):
        kl, err = attention_divergence(self.q, self.k, self.v, self.kq, self.vq, self.scaling)
        kl_ref, err_ref = _brute_force(self.q, self.k, self.v, self.kq, self.vq, self.scaling)
        self.assertFalse(torch.isnan(kl).any())
        self.assertTrue((kl >= -1e-6).all())
        self.assertGreater(kl.min().item(), 0)
        self.assertTrue(torch.allclose(kl.double(), kl_ref, rtol=1e-4, atol=1e-6))
        self.assertTrue(torch.allclose(err.double(), err_ref, rtol=1e-4, atol=1e-6))

    def test_value_error_does_not_change_kl(self):
        kl, err = attention_divergence(self.q, self.k, self.v, self.k, self.vq, self.scaling)
        self.assertTrue(torch.allclose(kl, torch.zeros_like(kl), atol=1e-6))
        self.assertGreater(err.min().item(), 0)


class TopkRetentionTest(unittest.TestCase):
    def test_identical_attention_keeps_everything(self):
        p = torch.randn(3, 5, 100, generator=torch.Generator().manual_seed(2)).softmax(-1)
        r = topk_retention(p, p.clone(), 32)
        self.assertEqual(r.shape, (3, 5))
        self.assertTrue(torch.equal(r, torch.ones(3, 5)))

    def test_disjoint_top_k_keeps_nothing(self):
        n, k = 100, 32
        ref = torch.zeros(2, n)
        quant = torch.zeros(2, n)
        ref[:, :k] = torch.arange(k, 0, -1).float()  # ref ranks keys 0..31 first, quant keys 32..63
        quant[:, k:2 * k] = 1.0 + torch.arange(k).float()
        self.assertTrue(torch.equal(topk_retention(ref.softmax(-1), quant.softmax(-1), k), torch.zeros(2)))

    def test_partial_overlap(self):
        n, k = 64, 8
        ref = torch.linspace(1.0, 0.0, n)  # top 8: keys 0..7
        quant = ref.clone()
        quant[[0, 1, 2]] = -1.0  # 0, 1, 2 leave the top 8 and 8, 9, 10 move in: 5 of 8 kept
        self.assertAlmostEqual(topk_retention(ref, quant, k).item(), 5 / 8)
        # Per row: one head unchanged, one with the partial swap
        both = topk_retention(torch.stack([ref, ref]), torch.stack([ref, quant]), k)
        self.assertTrue(torch.allclose(both, torch.tensor([1.0, 5 / 8])))

    def test_k_capped_at_number_of_keys(self):
        ref = torch.tensor([0.5, 0.3, 0.2])
        self.assertEqual(topk_retention(ref, torch.tensor([0.2, 0.3, 0.5]), 32).item(), 1.0)  # k = 3: all keys

    def test_attention_divergence_retention_at_last_query(self):
        g = torch.Generator().manual_seed(3)
        Hq, Hk, Q, L, D, k = 4, 2, 3, 50, 16, 8
        q = torch.randn(Hq, Q, D, generator=g)
        key, value = torch.randn(Hk, L, D, generator=g), torch.randn(Hk, L, D, generator=g)
        kq = key + 0.5 * torch.randn(Hk, L, D, generator=g)
        kl, err, ret = attention_divergence(q, key, value, key, value, D ** -0.5, topk=k)
        self.assertTrue(torch.equal(ret, torch.ones(Hq)))
        _, _, ret = attention_divergence(q, key, value, kq, value, D ** -0.5, topk=k)
        want = []
        for h in range(Hq):  # last query: all L keys, plain softmax
            g_ = h // (Hq // Hk)
            p = torch.softmax(key[g_] @ q[h, -1] * D ** -0.5, dim=0)
            pq = torch.softmax(kq[g_] @ q[h, -1] * D ** -0.5, dim=0)
            want.append(len(set(p.topk(k).indices.tolist()) & set(pq.topk(k).indices.tolist())) / k)
        self.assertTrue(torch.allclose(ret, torch.tensor(want)))
        self.assertLess(ret.min().item(), 1.0)
        _, _, ret = attention_divergence(q, key, value, kq, value, D ** -0.5, topk=10 * L)  # k = L: every key
        self.assertTrue(torch.equal(ret, torch.ones(Hq)))


class KLProbeTest(unittest.TestCase):
    """The hook must measure the keys the int-b decoding cache (KeptKVQuantizer.finalize) actually holds"""

    def test_hook_matches_finalized_cache(self):
        g = torch.Generator().manual_seed(1)
        layers, Hq, Hk, D, sys_len, n_vis, Q = 2, 4, 2, 64, 3, 40, 5
        cache = types.SimpleNamespace(layers=[
            types.SimpleNamespace(keys=torch.randn(1, Hk, sys_len + n_vis, D, generator=g) + 2.0,
                                  values=torch.randn(1, Hk, sys_len + n_vis, D, generator=g))
            for _ in range(layers)])
        cache.get_seq_length = lambda: cache.layers[0].keys.shape[2]
        new_codec = oscar_codec_factory(layers, Hk, D)
        probe = KLProbe(layers, MODES, new_codec=new_codec, topk=16)
        probe.start(cache, sys_len)
        scaling = D ** -0.5
        queries, full = [], []
        for layer in range(layers):
            q = torch.randn(1, Hq, Q, D, generator=g)
            new_k, new_v = torch.randn(1, Hk, Q, D, generator=g), torch.randn(1, Hk, Q, D, generator=g)
            key = torch.cat([cache.layers[layer].keys, new_k], dim=2)
            value = torch.cat([cache.layers[layer].values, new_v], dim=2)
            probe.hook(types.SimpleNamespace(layer_idx=layer), q, key, value, scaling)
            queries.append(q)
            full.append((key, value))
        self.assertFalse(probe.active)

        def copy():
            return types.SimpleNamespace(layers=[types.SimpleNamespace(keys=l.keys.clone(), values=l.values.clone())
                                                 for l in cache.layers])

        # The decoding caches: int4 = KeptKVQuantizer.finalize, int2_oscar = the --kv_quantizer oscar codec's round
        # trip of the vision tokens (as FakeQuantEviction applies it)
        reference = {"int4": copy(), "int2_oscar": copy()}
        KeptKVQuantizer(layers, 4).finalize(reference["int4"], sys_len)
        codec = new_codec(sys_len, 2)
        for i, l in enumerate(reference["int2_oscar"].layers):
            k_hat, v_hat = codec.layers[i].roundtrip(l.keys[:, :, sys_len:], l.values[:, :, sys_len:])
            l.keys = torch.cat([l.keys[:, :, :sys_len], k_hat], dim=2)
            l.values = torch.cat([l.values[:, :, :sys_len], v_hat], dim=2)
        for mode in MODES:
            qcache = copy()
            probe.new_roundtrip(mode, sys_len).finalize(qcache, sys_len)  # what main() decodes from
            for got, want in zip(qcache.layers, reference[mode].layers):
                self.assertTrue(torch.equal(got.keys, want.keys))
                self.assertTrue(torch.equal(got.values, want.values))
            expected, expected_ret = [], []
            for layer in range(layers):
                key, value = full[layer]
                kq = torch.cat([qcache.layers[layer].keys, key[:, :, sys_len + n_vis:]], dim=2)
                vq = torch.cat([qcache.layers[layer].values, value[:, :, sys_len + n_vis:]], dim=2)
                kl, _ = attention_divergence(queries[layer][0], key[0], value[0], kq[0], vq[0], scaling)
                expected.append(kl[:, -1].mean().item())
                q_last = queries[layer][0, :, -1]  # [Hq, D]
                scores = [torch.einsum("hd,hld->hl", q_last, kk[0].repeat_interleave(Hq // Hk, dim=0))
                          for kk in (key, kq)]
                expected_ret.append(topk_retention(*scores, 16).mean().item())
            res = probe.result(mode)
            self.assertEqual(len(res["kl_layers"]), layers)
            for got, want in zip(res["kl_layers"], expected):
                self.assertAlmostEqual(got, want, places=6)
            self.assertAlmostEqual(res["kl"], sum(expected) / layers, places=6)
            self.assertGreater(res["kl"], 0)
            self.assertEqual(res["topk_k"], 16)
            self.assertEqual(len(res["topk_retention_layers"]), layers)
            for got, want in zip(res["topk_retention_layers"], expected_ret):
                self.assertAlmostEqual(got, want, places=6)
            self.assertAlmostEqual(res["topk_retention"], sum(expected_ret) / layers, places=6)
            self.assertLess(res["topk_retention"], 1.0)
        self.assertGreater(probe.result("int2_oscar")["kl"], probe.result("int4")["kl"])

    def test_question_ids(self):
        data = [{"video_name": v} for v in ("a", "a", "b", "a", "b")]
        self.assertEqual(question_ids(data), ["a-1", "a-2", "b-1", "a-3", "b-2"])


ROT_DIR = "/r/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096"


def _config(*extra):
    return run_config(build_parser().parse_args(["--model_path", "/m/Qwen2-VL-7B-Instruct/",
                                                 "--oscar_rotation_dir", ROT_DIR, *extra]))


class ResumeTest(unittest.TestCase):
    """Resuming must not mix settings, skip questions with missing modes, or choke on an interrupted write"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jsonl = os.path.join(self.tmp.name, "shard_00_of_01.jsonl")
        self.sidecar = os.path.join(self.tmp.name, "shard_00_of_01.config.json")
        self.config = _config()

    def tearDown(self):
        self.tmp.cleanup()

    def _rows(self, qid, modes, config=None):
        return "".join(json.dumps({"question_id": qid, "mode": m, "config": config or self.config}) + "\n"
                       for m in modes)

    def _write(self, text):
        with open(self.jsonl, "w") as f:
            f.write(text)

    def test_run_config(self):
        self.assertEqual(self.config["model"], "Qwen2-VL-7B-Instruct")
        self.assertEqual(self.config["modes"], ["int2_oscar", "int4"])
        self.assertEqual(self.config["kv_quantizers"], {"int2_oscar": "oscar", "int4": "minmax"})
        self.assertEqual(self.config["topk"], 32)
        self.assertNotEqual(_config("--topk", "16"), self.config)
        self.assertEqual(self.config["oscar"], {"rotation_dir": ROT_DIR, "k_rotation": "k_rotation_qqt_r_h_pbr.pt",
                                                "v_rotation": "v_rotation_sst_r_h_pbr.pt", "clip_k": 0.96,
                                                "clip_v": 0.92, "center_keys": True})
        self.assertEqual(_config("--modes", "int4", "int2_oscar"), self.config)  # order does not matter
        self.assertEqual(_config("--limit", "6"), self.config)  # a smoke test may be continued by the full run
        self.assertNotEqual(_config("--kv_budget", "6000"), self.config)
        self.assertNotEqual(_config("--modes", "int4"), self.config)
        self.assertIsNone(_config("--modes", "int4")["oscar"])
        for extra in (("--oscar_clip_k", "0.9"), ("--oscar_clip_v", "0.9"), ("--oscar_rotation_dir", "/r/other")):
            self.assertNotEqual(_config(*extra), self.config)
        with self.assertRaises(SystemExit):  # plain min-max INT2 is not a mode
            _config("--modes", "int2")

    def test_oscar_args_checked_before_model_load(self):
        ap = build_parser()
        with self.assertRaises(SystemExit):  # int2_oscar (default) without rotations
            check_oscar_args(ap, ap.parse_args(["--model_path", "/m"]))
        check_oscar_args(ap, ap.parse_args(["--model_path", "/m", "--modes", "int4"]))
        with self.assertRaises(SystemExit):  # one rotation file missing
            open(os.path.join(self.tmp.name, "k_rotation_qqt_r_h_pbr.pt"), "w").close()
            check_oscar_args(ap, ap.parse_args(["--model_path", "/m", "--oscar_rotation_dir", self.tmp.name]))
        open(os.path.join(self.tmp.name, "v_rotation_sst_r_h_pbr.pt"), "w").close()
        check_oscar_args(ap, ap.parse_args(["--model_path", "/m", "--oscar_rotation_dir", self.tmp.name]))

    def test_int2_oscar_is_centered_and_clipped(self):
        """int2_oscar refuses uncentered keys and clip ratios outside (0, 1) before the model loads"""
        for name in ("k_rotation_qqt_r_h_pbr.pt", "v_rotation_sst_r_h_pbr.pt"):
            open(os.path.join(self.tmp.name, name), "w").close()
        ap = build_parser()
        base = ["--model_path", "/m", "--oscar_rotation_dir", self.tmp.name]
        for modes in (["int2_oscar"], ["int4", "int2_oscar"]):
            for extra in (["--no_oscar_center_keys"], ["--oscar_clip_k", "0"], ["--oscar_clip_v", "0"],
                          ["--oscar_clip_k", "-0.5"], ["--oscar_clip_v", "-1"], ["--oscar_clip_k", "1"],
                          ["--oscar_clip_v", "1.5"], ["--oscar_clip_k", "nan"],
                          # in (0, 1) but clip index 127 = head_dim - 1, the row max (no-op)
                          ["--oscar_clip_k", "0.999"], ["--oscar_clip_v", "0.999"], ["--oscar_clip_k", "0.9921875"]):
                with self.subTest(modes=modes, extra=extra), self.assertRaises(SystemExit):
                    check_oscar_args(ap, ap.parse_args([*base, "--modes", *modes, *extra]))
        check_oscar_args(ap, ap.parse_args([*base, "--oscar_clip_k", "0.9", "--oscar_clip_v", "0.5"]))
        # largest ratios below 127/128 still clip (index 126)
        check_oscar_args(ap, ap.parse_args([*base, "--oscar_clip_k", "0.99", "--oscar_clip_v", "0.992"]))
        # int4 alone does not use the OSCAR options
        check_oscar_args(ap, ap.parse_args(["--model_path", "/m", "--modes", "int4", "--no_oscar_center_keys",
                                            "--oscar_clip_k", "0"]))

    def test_sidecar_written_then_mismatch_refused(self):
        check_config(self.sidecar, self.jsonl, self.config)
        with open(self.sidecar) as f:
            self.assertEqual(json.load(f), self.config)
        check_config(self.sidecar, self.jsonl, self.config)  # same settings: resume
        for extra, key in ((("--kv_budget", "6000"), "kv_budget"), (("--modes", "int4"), "modes"),
                           (("--block_size", "32"), "block_size"), (("--oscar_clip_k", "0.9"), "oscar")):
            with self.assertRaises(SystemExit) as cm:
                check_config(self.sidecar, self.jsonl, _config(*extra))
            self.assertIn(key, str(cm.exception))
        with self.assertRaises(SystemExit):
            check_config(self.sidecar, self.jsonl, run_config(build_parser().parse_args(
                ["--model_path", "/m/other", "--oscar_rotation_dir", ROT_DIR])))

    def test_jsonl_without_sidecar_refused(self):
        self._write(self._rows("v-1", ["fp16", "int4", "int2_oscar"]))
        with self.assertRaises(SystemExit):
            check_config(self.sidecar, self.jsonl, self.config)
        self.assertFalse(os.path.exists(self.sidecar))

    def test_missing_file(self):
        self.assertEqual(load_finished(self.jsonl, self.config, ["int4"]), (set(), set()))

    def test_only_complete_groups_are_done(self):
        self._write(self._rows("v-1", ["fp16", "int4", "int2_oscar"]) + self._rows("v-2", ["fp16"])
                    + self._rows("v-3", ["fp16", "int4"]))
        self.assertEqual(load_finished(self.jsonl, self.config, ["int4", "int2_oscar"]), ({"v-1"}, {"v-2", "v-3"}))
        self.assertEqual(load_finished(self.jsonl, self.config, ["int4"]), ({"v-1", "v-3"}, {"v-2"}))

    def test_truncated_final_line_cut_and_recomputed(self):
        whole = self._rows("v-1", ["fp16", "int4", "int2_oscar"])
        cut = self._rows("v-2", ["fp16", "int4", "int2_oscar"])
        self._write(whole + cut[:len(cut) // 2])  # killed mid-write: v-2 has a complete fp16 row, then a stub
        done, partial = load_finished(self.jsonl, self.config, ["int4", "int2_oscar"])
        self.assertEqual((done, partial), ({"v-1"}, {"v-2"}))
        with open(self.jsonl) as f:
            text = f.read()
        self.assertEqual(text, whole + cut.splitlines(keepends=True)[0])  # only the stub is cut
        # The rerun appends the whole group; every line parses and v-2 is done
        with open(self.jsonl, "a") as f:
            f.write(cut)
        with open(self.jsonl) as f:
            [json.loads(line) for line in f]
        self.assertEqual(load_finished(self.jsonl, self.config, ["int4", "int2_oscar"]), ({"v-1", "v-2"}, set()))

    def test_complete_final_row_without_newline_is_dropped(self):
        rows = self._rows("v-1", ["fp16", "int4", "int2_oscar"])
        self._write(rows[:-1])
        self.assertEqual(load_finished(self.jsonl, self.config, ["int4", "int2_oscar"]), (set(), {"v-1"}))

    def test_corrupt_middle_line_raises(self):
        self._write(self._rows("v-1", ["fp16"]) + "{not json\n" + self._rows("v-2", ["fp16"]))
        with self.assertRaises(RuntimeError):
            load_finished(self.jsonl, self.config, ["int4"])

    def test_row_with_other_config_refused(self):
        self._write(self._rows("v-1", ["fp16", "int4"], config=_config("--kv_budget", "6000")))
        with self.assertRaises(SystemExit):
            load_finished(self.jsonl, self.config, ["int4"])


class CorrelationTest(unittest.TestCase):
    def test_pearson_and_point_biserial(self):
        # x = 0, 0, 1, 1; y = 1..4: r = 2 / sqrt(5)
        self.assertAlmostEqual(pearson([1, 2, 3, 4], [0, 0, 1, 1]), 2 / math.sqrt(5), places=12)
        self.assertAlmostEqual(pearson([1, 2, 3], [3, 2, 1]), -1.0, places=12)
        self.assertIsNone(pearson([1, 2, 3], [1, 1, 1]))

    def test_rankdata_ties(self):
        self.assertEqual(rankdata([3, 1, 2, 2]), [4.0, 1.0, 2.5, 2.5])
        self.assertEqual(rankdata([0, 1, 0, 1, 1]), [1.5, 4.0, 1.5, 4.0, 4.0])

    def test_pvalue_closed_forms(self):
        # df = 2: two-sided p = 1 - |t| / sqrt(t^2 + 2); r = 2 / sqrt(5), n = 4 -> t = sqrt(8) -> p = 1 - 2/sqrt(5)
        self.assertAlmostEqual(correlation_pvalue(2 / math.sqrt(5), 4), 1 - 2 / math.sqrt(5), places=10)
        # df = 1: two-sided p = 1 - (2 / pi) atan(|t|); r = 0.6, n = 3 -> t = 0.75
        self.assertAlmostEqual(correlation_pvalue(0.6, 3), 1 - 2 / math.pi * math.atan(0.75), places=10)
        # df = 10, t = 2.228139 (the 97.5 % quantile) -> p = 0.05
        t, df = 2.228138852, 10
        r = t / math.sqrt(df + t * t)
        self.assertAlmostEqual(correlation_pvalue(r, df + 2), 0.05, places=7)
        self.assertEqual(correlation_pvalue(1.0, 10), 0.0)
        self.assertAlmostEqual(correlation_pvalue(0.0, 10), 1.0, places=12)
        self.assertIsNone(correlation_pvalue(0.5, 2))

    def test_correlate_sign_and_degenerate(self):
        errors = [0.1, 0.2, 0.3, 0.9, 1.0, 1.1]
        correct = [1, 1, 1, 0, 0, 0]
        res = correlate(errors, correct)
        self.assertEqual(res["n"], 6)
        self.assertLess(res["point_biserial"]["r"], -0.9)
        # ranks 1..6 vs tied ranks 5, 5, 5, 2, 2, 2: rho = -13.5 / sqrt(17.5 * 13.5)
        self.assertAlmostEqual(res["spearman"]["rho"], -math.sqrt(27 / 35), places=12)
        self.assertLess(res["point_biserial"]["p"], 0.01)
        self.assertAlmostEqual(res["mean_if_correct"], 0.2)
        self.assertAlmostEqual(res["mean_if_wrong"], 1.0)
        flat = correlate([0.1, 0.2, 0.3], [1, 1, 1])
        self.assertIsNone(flat["point_biserial"]["r"])
        self.assertIsNone(flat["spearman"]["p"])

    def test_matches_scipy(self):
        try:
            from scipy import stats
        except ImportError:
            self.skipTest("scipy not installed")
        rng = random.Random(0)
        errors = [rng.random() for _ in range(200)]
        correct = [int(rng.random() > e * 0.8) for e in errors]
        res = correlate(errors, correct)
        r, p = stats.pointbiserialr(correct, errors)
        self.assertAlmostEqual(res["point_biserial"]["r"], r, places=10)
        self.assertAlmostEqual(res["point_biserial"]["p"], p, places=10)
        rho, p = stats.spearmanr(errors, correct)
        self.assertAlmostEqual(res["spearman"]["rho"], rho, places=10)
        self.assertAlmostEqual(res["spearman"]["p"], p, places=10)

    def test_analyze_per_mode_last_record_wins(self):
        rows = []
        for i, (kl, c) in enumerate([(0.1, 1), (0.2, 1), (0.8, 0), (0.9, 0)]):
            base = {"question_id": f"v-{i}", "fp16_correct": 1}
            rows.append({**base, "mode": "fp16", "kl": 0.0, "kl_prompt": 0.0, "attn_out_err": 0.0, "correct": 1})
            rows.append({**base, "mode": "int2_oscar", "kv_quantizer": "oscar", "kl": kl, "kl_prompt": kl,
                         "attn_out_err": kl, "correct": c})
        rows.append({"question_id": "v-0", "fp16_correct": 1, "mode": "int2_oscar", "kv_quantizer": "oscar",
                     "kl": 0.1, "kl_prompt": 0.1, "attn_out_err": 0.1, "correct": 1})  # a resumed duplicate
        out = analyze(rows)
        self.assertEqual(list(out), ["int2_oscar"])
        res = out["int2_oscar"]
        self.assertEqual(res["n"], 4)
        self.assertEqual(res["accuracy"], 0.5)
        self.assertEqual(res["fp16_accuracy"], 1.0)
        self.assertEqual(res["kv_quantizer"], "oscar")
        self.assertLess(res["kl"]["point_biserial"]["r"], 0)
        self.assertEqual(set(res), {"n", "accuracy", "fp16_accuracy", "kv_quantizer", "kl", "kl_prompt",
                                    "attn_out_err"})
        rows[-1] = {**rows[-1], "question_id": "v-9", "kv_quantizer": "minmax"}
        with self.assertRaises(ValueError):  # one mode name, two quantizers
            analyze(rows)


if __name__ == "__main__":
    unittest.main()
