"""CPU tests; reference lookup/checker need only the standard library, cache tests use CPU torch."""

import ast
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
(ROOT / ".tmp").mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from keep_match import (  # noqa: E402
    KeepReference,
    KeepTarget,
    cap_keep,
    check_budget,
    compact_ranked_selection,
)
from scripts.check_keep_match import check  # noqa: E402


def row(qid="q", **updates):
    r = {"question_id": qid, "quant_tokens_per_head": 12, "quant_tokens_per_head_per_layer": [12, 10],
             "fp16_tokens": 19, "retained_tokens_per_head": 31, "system_tokens": 3, "total_frames": 10, "token_per_frame": 8,
             "block_size": 8, "compress_frame_num": 5, "kv_bytes": 800, "kv_budget_before_compress": 1000, "kv_budget_ok": True,
             "max_kv_bytes_before_compress": 900}
    r.update(updates)
    return r


class TestReference(unittest.TestCase):
    def test_lookup_by_question_id_and_missing(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
            path = Path(tmp) / "partial.jsonl"
            path.write_text(json.dumps(row("second")) + "\n" + json.dumps(row("first")) + "\n")
            ref = KeepReference(path)
            self.assertEqual(ref.for_question("first").per_layer, (12, 10))
            for qid in [None, "absent"]:
                with self.assertRaisesRegex(ValueError, "missing"):
                    ref.for_question(qid)
            path.write_text(json.dumps(row()) + "\n" + json.dumps(row()) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                KeepReference(path)

    def test_bad_reference(self):
        for kw in [{"quant_tokens_per_head": 11}, {"quant_tokens_per_head_per_layer": [12, -1]},
                   {"kv_bytes": 1001}, {"kv_budget_ok": False}, {"retained_tokens_per_head": 30}]:
            with self.assertRaises(ValueError):
                KeepTarget.from_row(row(**kw))

    def test_final_boundary_and_tail(self):
        target = KeepTarget.from_row(row())
        # 64 quantizable positions, 2 recent frames: final compression at frame 10, carry zero.
        self.assertEqual(target.final_compression_frame(2, 8), 10)
        target = KeepTarget.from_row(row(fp16_tokens=27, retained_tokens_per_head=39))
        self.assertEqual(target.final_compression_frame(2, 8), 9)
        with self.assertRaises(ValueError):
            target.final_compression_frame(2, 64)

    def test_metadata_and_budget(self):
        target = KeepTarget.from_row(row())
        m = target.metadata(row(), 1000)
        self.assertTrue(m["keep_match_ok"])
        self.assertEqual(m["keep_match_target_tokens_per_head_per_layer"], [12, 10])
        for bad in [row(kv_bytes=1001), row(quant_tokens_per_head_per_layer=[12, 9]), row(fp16_tokens=18)]:
            with self.assertRaises(ValueError):
                target.metadata(bad, 1000)
        with self.assertRaises(ValueError):
            target.metadata(row(), 2000)
        check_budget(1000, 1000)
        for value in [-1, 1001, None]:
            with self.assertRaises(ValueError):
                check_budget(value, 1000)


class TestFit(unittest.TestCase):
    def test_cap_and_off(self):
        self.assertEqual(cap_keep(100, None), 100)
        self.assertEqual(cap_keep(100, 20), 20)
        self.assertEqual(cap_keep(10, 20), 10)
        self.assertEqual(cap_keep(10, 0), 0)

    def test_more_case_preserves_ranking_prefix(self):
        picks, compacted = compact_ranked_selection([[0, 1, 0, 1], [1, 0, 1, 0]], 2, 4, 8, 24)
        self.assertEqual(picks, [[0, 1], [0, 1]])
        self.assertFalse(compacted)

    def test_fewer_case_compacts_live_groups(self):
        # Best two tokens use 3 groups (32 B). Dense group 2 supplies both heads in 16 B.
        ranking = [[0, 1, 2, 2], [1, 0, 2, 2]]
        picks, compacted = compact_ranked_selection(ranking, 2, 4, 8, 16)
        self.assertEqual(picks, [[2, 3], [2, 3]])
        self.assertTrue(compacted)
        self.assertEqual(compact_ranked_selection(ranking, 2, 4, 8, 16), (picks, compacted))

    def test_impossible_fails_instead_of_underfilling_or_overrunning(self):
        for target, budget in [(3, 16), (5, 100), (2, 7)]:
            with self.assertRaises(ValueError):
                compact_ranked_selection([[0, 1, 2, 2], [1, 0, 2, 2]], target, 4, 8, budget)
        self.assertEqual(compact_ranked_selection([[0], [1]], 0, 4, 8, 0), ([[], []], False))


class TestChecker(unittest.TestCase):
    def test_checker_success_mismatch_missing_duplicate_budget_and_coverage(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as tmp:
            ref, new = Path(tmp) / "ref.jsonl", Path(tmp) / "new.jsonl"
            refs = [row("a"), row("b")]
            ref.write_text("".join(json.dumps(r) + "\n" for r in refs))
            good = [dict(r, **KeepTarget.from_row(r).metadata(r, 1000)) for r in refs]

            def verify(rows, n=2):
                new.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return check(new, ref, n)[0]

            self.assertEqual(verify(good), [])
            command = [sys.executable, str(ROOT / "scripts/check_keep_match.py"), "--new", str(new),
                       "--ref", str(ref), "--n", "2"]
            self.assertEqual(subprocess.run(command, capture_output=True, check=False).returncode, 0)
            for rows in [good[:1], good + [good[0]], [dict(good[0], question_id="other"), good[1]],
                         [dict(good[0], kv_bytes=1001), good[1]], [dict(good[0], keep_match_ok=False), good[1]],
                         [dict(good[0], quant_tokens_per_head_per_layer=[12, 9]), good[1]],
                         [dict(good[0], kv_budget_before_compress=2000), good[1]]]:
                self.assertTrue(verify(rows))
            self.assertTrue(verify(good, n=3))
            bad = copy.deepcopy(good)
            del bad[0]["keep_match_ok"]
            self.assertTrue(verify(bad))
            self.assertEqual(subprocess.run(command, capture_output=True, check=False).returncode, 1)


def baseline_method(path, cls, name, namespace):
    """Compile the actual 50092c4 method for regression tests, without importing an old module."""
    source = subprocess.run(["git", "show", f"50092c4:{path}"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout
    tree = ast.parse(source)
    node = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"50092c4:{path}", "exec"), scope)  # noqa: S102
    return scope[name]


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch unavailable")
class TestCache(unittest.TestCase):
    @staticmethod
    def cache(targets=None):
        from quant_kv import QuantizedKVCache
        c = QuantizedKVCache(2, 2, 64, 4, 3, fp_elem_bytes=2, quantizer="kivi", kivi_residual=16,
                             kivi_group_size=8, use_flash=False, adaptive_pooling=True, keep_match_targets=targets)
        c.frame_grid = (2, 4)
        return c

    @staticmethod
    def feed(c, seed, n):
        import torch
        g = torch.Generator().manual_seed(seed)
        for i in range(2):
            k = torch.randn(1, 2, n, 64, generator=g).half()
            v = (torch.randn(1, 2, n, 64, generator=g) * torch.rand(1, 2, n, 1, generator=g)).half()
            c.update(k, v, i)

    def test_exact_and_cap_all_fit_shortcut(self):
        c = self.cache([20, 18])
        self.feed(c, 1, 3 + 24 * 8)
        c.compress(10**8, 8, 2)
        self.assertEqual(c.stats()["quant_tokens_per_head_per_layer"], [20, 18])
        self.feed(c, 2, 6 * 8)
        c.compress(10**8, 8, 2, keep_match_exact=True)
        self.assertEqual(c.stats()["quant_tokens_per_head_per_layer"], [20, 18])
        self.assertLessEqual(c.nbytes(), 10**8)
        c = self.cache([1000, 1000])
        self.feed(c, 1, 3 + 24 * 8)
        with self.assertRaisesRegex(ValueError, "need 1000"):
            c.compress(10**8, 8, 2, keep_match_exact=True)

    def test_exact_compaction_in_real_kivi_compressor(self):
        import torch

        import quant_kv as q

        c = self.cache([20, 20])
        self.feed(c, 1, 3 + 24 * 8)

        def scattered_score(layer, keep, tar_share, old_k, old_v, all_pos, *args, **kwargs):
            n = all_pos.shape[2]
            order = list(range(0, n, 8)) + [i for i in range(n) if i % 8]
            score = torch.empty_like(all_pos, dtype=torch.float32)
            score[:, :, order] = torch.arange(n, 0, -1).float()
            return score

        per_layer = (3 + 16) * c.fp16_token_bytes // 2 + 20 * 2 * c.quant_token_bytes + 3 * c.kivi_group_bytes
        with mock.patch.object(q.QuantKVLayer, "_infinipot_score", scattered_score):
            c.compress(2 * per_layer, 8, 2, keep_match_exact=True)
        self.assertEqual(c.stats()["quant_tokens_per_head_per_layer"], [20, 20])
        self.assertEqual(c.keep_match_compactions, 2)
        self.assertLessEqual(c.nbytes(), 2 * per_layer)

    def test_off_cache_tensors_stats_and_attention_equal_50092c4(self):
        import torch

        import quant_kv as q
        baseline = baseline_method("quant_kv.py", "QuantKVLayer", "_compress_kivi", vars(q))
        snapshots = []
        for old in (False, True):
            c = self.cache()
            patch = mock.patch.object(q.QuantKVLayer, "_compress_kivi", baseline) if old else mock.patch.dict({})
            with patch:
                for seed, n in [(1, 3 + 24 * 8), (2, 6 * 8), (3, 6 * 8)]:
                    self.feed(c, seed, n)
                    c.compress((3 + 10 * 8) * c.fp16_token_bytes, 8, 2)
            tensors = [{k: v.clone() for k, v in vars(layer).items() if isinstance(v, torch.Tensor)} for layer in c.layers]
            query = torch.ones(1, 2, 1, 64, dtype=torch.float16)
            attention = c.layers[0].attend(query, 64 ** -0.5)
            snapshots.append((tensors, json.dumps(c.stats()), attention))
        self.assertEqual(snapshots[0][1], snapshots[1][1])
        self.assertTrue(torch.equal(snapshots[0][2], snapshots[1][2]))
        self.assertFalse(any(k.startswith("keep_match") for k in c.stats()))
        for left, right in zip(snapshots[0][0], snapshots[1][0]):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), key)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch unavailable")
class TestPrefill(unittest.TestCase):
    """Exercise the real prefill method with a deterministic CPU backbone; no transformers or GPU needed."""

    @staticmethod
    def prefill(pool, target=None, frames=75, seed=4, baseline=False):
        import time
        from types import SimpleNamespace

        import torch

        import quant_kv as q

        source = (subprocess.check_output(["git", "show", "50092c4:qwen_inference_ovu.py"], cwd=ROOT, text=True)
                  if baseline else (ROOT / "qwen_inference_ovu.py").read_text())
        tree = ast.parse(source)
        node = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "OfflineVideoEval"
                    for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "_block_wise_prefill_quant")
        ns = {"torch": torch, "time": time, "tar_share_of_past": q.tar_share_of_past, "check_budget": check_budget}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "prefill", "exec"), ns)  # noqa: S102
        T, s = 6, 3
        g = torch.Generator().manual_seed(seed)
        ks = torch.randn(2, 1, 2, s + frames * T, 64, generator=g).half()
        vs = (torch.randn(2, 1, 2, s + frames * T, 64, generator=g)
              * torch.rand(2, 1, 2, s + frames * T, 1, generator=g)).half()

        class Backbone:
            def get_input_embeddings(self):
                return lambda ids: torch.zeros(1, ids.shape[1], 1)

            def get_rope_index(self, ids, **kwargs):
                return torch.arange(ids.shape[1]).expand(3, 1, -1), None

            def __call__(self, position_ids, past_key_values, **kwargs):
                positions = position_ids[0, 0]
                for layer in range(2):
                    past_key_values.update(ks[layer, :, :, positions], vs[layer, :, :, positions], layer)

        c = q.QuantizedKVCache(2, 2, 64, 4, s, quantizer="kivi", kivi_group_size=8, kivi_residual=12,
                               use_flash=False, fp_elem_bytes=2, adaptive_pooling=pool)
        ev = SimpleNamespace(
            block_size=12, compress_frame_num=8, recent_fp16_frames=2, tar_ratio=0.5, van=True,
            uniform_select=False, compression_method="infinipot-v", equal_bytes=False, kivi_residual=12,
            model=SimpleNamespace(model=Backbone(), config=SimpleNamespace(vision_config=None)),
            _new_quant_cache=lambda system_size: c, keep_match_target=target,
            keep_reference=object() if target else None, _timed_compress=lambda fn, **kw: fn(**kw),
            _visual_encoding_block=lambda pixels, grid, start, end, total: torch.zeros((end-start)*T, 1))
        ids = torch.zeros(1, s + frames * T, dtype=torch.long)
        inputs = {"pixel_values_videos": None, "video_grid_thw": torch.tensor([[frames, 4, 6]])}
        c, _ = ns["_block_wise_prefill_quant"](ev, inputs, ids, s, T, frames)
        stats = dict(c.stats(), total_frames=frames, token_per_frame=T, block_size=ev.block_size,
                     compress_frame_num=ev.compress_frame_num, kv_budget_before_compress=(s+12*T)*c.fp16_token_bytes,
                     kv_budget_ok=True)
        return c, stats, ev.last_block_log

    def test_off_prefill_prediction_and_record_bytes_equal_50092c4(self):
        import torch

        for pool in (False, True):
            current, stats, log = self.prefill(pool)
            old, old_stats, old_log = self.prefill(pool, baseline=True)
            query = torch.ones(1, 2, 1, 64, dtype=torch.float16)
            prediction = current.layers[0].attend(query, 64 ** -0.5).flatten().argmax().item()
            old_prediction = old.layers[0].attend(query, 64 ** -0.5).flatten().argmax().item()
            self.assertEqual(json.dumps(dict(predicted_answer=prediction, **stats)),
                             json.dumps(dict(predicted_answer=old_prediction, **old_stats)))
            self.assertEqual([{k: v for k, v in e.items() if k != "compress_time"} for e in log],
                             [{k: v for k, v in e.items() if k != "compress_time"} for e in old_log])

    def test_reference_counts_and_fp16_tail_with_pooling(self):
        for seed, frames in [(4, 75), (7, 48), (9, 100), (1, 10)]:
            with self.subTest(seed=seed, frames=frames):
                _, ref, _ = self.prefill(False, frames=frames, seed=seed)
                target = KeepTarget.from_row(dict(ref, question_id="q"))
                cache, actual, log = self.prefill(True, target, frames=frames, seed=seed)
                self.assertTrue(target.metadata(actual, actual["kv_budget_before_compress"])["keep_match_ok"])
                for entry in log:
                    self.assertLessEqual(entry["bytes_after_insert"], entry["budget_pre"])
                    if entry["compressed"]:
                        self.assertLessEqual(entry["bytes_after_compress"], entry["target_bytes"])
                    self.assertTrue(all(a <= b for a, b in zip(entry["quant_tokens_per_head_per_layer"],
                                                              target.per_layer)))
                self.assertLessEqual(cache.nbytes(), actual["kv_budget_before_compress"])

    def test_terminal_compression_is_counted_and_budget_checked(self):
        cache, ref, _ = self.prefill(False, frames=76)
        cache.compress(ref["kv_budget_before_compress"], 6, 2)
        ref.update(cache.stats())
        target = KeepTarget.from_row(dict(ref, question_id="terminal"))
        self.assertEqual(target.final_compression_frame(2, 8), 76)
        _, actual, log = self.prefill(True, target, frames=76)
        self.assertTrue(target.metadata(actual, actual["kv_budget_before_compress"])["keep_match_ok"])
        self.assertEqual(log[-1]["frame_start"], 76)
        self.assertTrue(log[-1]["compressed"])

    def test_reference_geometry_and_layer_errors(self):
        _, ref, _ = self.prefill(False, frames=48)
        for changed in [{"total_frames": 49}, {"quant_tokens_per_head_per_layer": [ref["quant_tokens_per_head"]]},
                        {"kv_budget_before_compress": ref["kv_budget_before_compress"] + 1}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                target = KeepTarget.from_row(dict(ref, question_id="bad", **changed))
                self.prefill(True, target, frames=48)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers unavailable; run on seraph")
class TestEvaluator(unittest.TestCase):
    def test_off_predictions_and_records_byte_identical_to_50092c4(self):
        import itertools

        import transformers

        import quant_kv as q
        import qwen_inference_ovu as inference

        if int(transformers.__version__.split(".")[0]) >= 5:
            self.skipTest("requires seraph's Transformers 4.57 API; helper cache has Transformers 5")
        sys.path.insert(0, str(ROOT / "tests"))
        from test_decode_tps import _Processor
        from test_quant_kv import tiny_inputs, tiny_qwen25vl

        model = tiny_qwen25vl()
        inputs, _, _, _ = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        outputs = []
        for old in (False, True):
            patches = []
            if old:
                for cls, name, path, ns in [(q.QuantKVLayer, "_compress_kivi", "quant_kv.py", vars(q)),
                                            (inference.OfflineVideoEval, "_block_wise_prefill_quant",
                                             "qwen_inference_ovu.py", vars(inference)),
                                            (inference.OfflineVideoEval, "block_process", "qwen_inference_ovu.py",
                                             vars(inference)),
                                            (inference.OfflineVideoEval, "experiment_config", "qwen_inference_ovu.py",
                                             vars(inference))]:
                    patches.append(mock.patch.object(cls, name, baseline_method(path, cls.__name__, name, ns)))
            for p in patches:
                p.start()
            try:
                ev = inference.OfflineVideoEval("tiny", model=model, processor=_Processor(-1), kv_bits=4,
                                               kv_quantizer="kivi", kivi_group_size=8, kivi_residual=16,
                                               block_size=12, compress_frame_num=8, compression_method="infinipot-v",
                                               adaptive_pooling=True)
                ev.MAX_GEN_TOKENS = 3
                clock = itertools.count(1)
                with mock.patch.object(inference.time, "time", side_effect=clock.__next__), \
                        mock.patch.object(inference.time, "perf_counter", side_effect=clock.__next__):
                    response = ev.block_process(inputs)
                outputs.append(json.dumps([response, ev.last_stats, ev.experiment_config("videomme")]))
            finally:
                for p in reversed(patches):
                    p.stop()
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    (ROOT / ".tmp").mkdir(exist_ok=True)
    unittest.main()
