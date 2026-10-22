"""CPU tests: python -m unittest discover -s tests -p test_van_granularity.py -v.

Exact token regressions load the unpatched code from commit 50092c4. Tensor-only
checks run without Transformers; the tiny-model integration class needs it.
"""
import ast
import contextlib
import copy
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import kvcache_utils as kv  # noqa: E402
import quant_kv as quant  # noqa: E402
from van_utils import aggregate_van, check_van_budget, select_van_units, validate_van_options  # noqa: E402
from scripts.check_van_budget import check_results  # noqa: E402


def baseline(path):
    return subprocess.check_output(["git", "show", f"50092c4:{path}"], cwd=ROOT, text=True)


def frozen(path):
    module = types.ModuleType("van_baseline_" + Path(path).stem)
    exec(compile(baseline(path), path, "exec"), module.__dict__)
    return module


def model_cache(layers=2, frames=12, T=6):
    g = torch.Generator().manual_seed(19)
    cache = types.SimpleNamespace(layers=[types.SimpleNamespace(
        keys=torch.randn(1, 2, 3 + frames * T, 64, generator=g),
        values=torch.randn(1, 2, 3 + frames * T, 64, generator=g)) for _ in range(layers)])
    cache.get_seq_length = lambda: cache.layers[0].keys.shape[2]
    model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(
        layers=[None] * layers)), config=types.SimpleNamespace(height_width=2))
    return model, cache


def make_quant(quantizer="kivi", bits=4, module=quant, **kw):
    if quantizer == "oscar":
        rot = torch.eye(64).expand(2, -1, -1).contiguous()
        kw.update(oscar_rot_k=rot, oscar_rot_v=rot)
    cache = module.QuantizedKVCache(2, 2, 64, bits, 3, quantizer=quantizer, use_flash=False,
        kivi_group_size=64, kivi_residual=12, **kw)
    cache.frame_grid = (2, 3)
    return cache


def feed(cache, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    for i in range(2):
        cache.update(torch.randn(1, 2, n, 64, generator=g).half(),
                     torch.randn(1, 2, n, 64, generator=g).half(), i)


def oracle(scores, positions, keep, T, N, agg, protected):
    """Independent Python unit selector, including sparse frames and TaR holes."""
    first = min(p // T for row in positions for p in row)
    result = []
    for row, pos, mask in zip(scores, positions, protected):
        units = {}
        for i, p in enumerate(pos):
            units.setdefault((p // T - first) // N, []).append(i)
        def score(indices):
            values = [row[i] for i in indices]
            return max(values) if agg == "max" else sum(values) / (len(values) if agg == "mean" else 1)
        ranked = sorted(units, key=lambda u: (-score(units[u]), u))
        picks = sorted((i for i, yes in enumerate(mask) if yes), key=lambda i: (-row[i], pos[i]))
        for unit in ranked:
            picks.extend(sorted((i for i in units[unit] if not mask[i]), key=lambda i: (-row[i], pos[i])))
        result.append(picks[:keep])
    return result


class TestUnits(unittest.TestCase):
    def test_token_exact_topk(self):
        scores = torch.tensor([[3., 3., 1., 8., 2.]])
        for keep in range(6):
            self.assertTrue(torch.equal(select_van_units(scores, keep, torch.arange(5)[None], 2),
                                        scores.topk(keep, dim=-1).indices))

    def test_aggregation(self):
        s = torch.tensor([[1., 9., 5., 7., 2.]])
        pos = torch.arange(5)[None]
        for agg, want in (("mean", [5, 5, 6, 6, 2]), ("sum", [10, 10, 12, 12, 2]),
                          ("max", [9, 9, 7, 7, 2])):
            self.assertEqual(aggregate_van(s, pos, 2, "frame", agg=agg).tolist(), [want])
        self.assertEqual(aggregate_van(s, pos, 2, "segment", 2).tolist(), [[5.5] * 4 + [2.]])
        # FP16 aggregation accumulates in FP32 (large sum cannot overflow).
        self.assertEqual(aggregate_van(torch.full((1, 4), 60000., dtype=torch.float16),
                                      torch.arange(4)[None], 2, "segment", 2, "sum").max(), 240000)

    def test_whole_units_and_boundary(self):
        s = torch.tensor([[1., 9., 5., 7., 2.]])
        p = torch.arange(5)[None]
        self.assertEqual(select_van_units(s, 2, p, 2, "frame").tolist(), [[3, 2]])
        self.assertEqual(select_van_units(s, 3, p, 2, "frame").tolist(), [[3, 2, 1]])
        # A partial final segment ranks like any other unit, without padding.
        s = torch.tensor([[1., 2., 3., 4., 10.]])
        self.assertEqual(select_van_units(s, 3, p, 2, "segment", 2).tolist(), [[4, 3, 2]])

    def test_per_head_sparse_ties_tar_oracle(self):
        g = torch.Generator().manual_seed(32)
        for mode, N in (("frame", 1), ("segment", 3)):
            for agg in ("mean", "sum", "max"):
                scores = torch.rand(2, 17, generator=g)
                pos = torch.stack([torch.randperm(41, generator=g)[:17].sort().values for _ in range(2)])
                for keep in (0, 1, 6, 11, 17):
                    mask = torch.zeros_like(scores, dtype=torch.bool)
                    mask[:, :min(2, keep)] = True
                    got = select_van_units(scores, keep, pos, 3, mode, N, agg, mask)
                    want = oracle(scores.tolist(), pos.tolist(), keep, 3, N, agg, mask.tolist())
                    # Protected-token order has no effect on membership.
                    self.assertEqual(got.sort(-1).values.tolist(), [sorted(row) for row in want])
        scores = torch.ones(1, 6)
        got = select_van_units(scores, 3, torch.arange(6)[None], 2, "frame")
        self.assertEqual(got.tolist(), [[0, 1, 2]])

    def test_validation_and_budget(self):
        for args in (("bad", 1, "mean"), ("frame", 1, "bad"), ("segment", 0, "mean"),
                     ("segment", -1, "mean"), ("segment", 1.5, "mean")):
            with self.assertRaises(ValueError):
                validate_van_options(*args)
        check_van_budget(100, 100)
        with self.assertRaises(ValueError):
            check_van_budget(101, 100)
        for keep in (-1, 4):
            with self.assertRaises(ValueError):
                select_van_units(torch.ones(1, 3), keep, torch.arange(3)[None], 1, "frame")
        with self.assertRaises(ValueError):
            select_van_units(torch.ones(1, 3), 1, torch.arange(3)[None], 1, "frame",
                             protected=torch.ones(1, 3, dtype=torch.bool))


class TestCachePaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref_kv = frozen("kvcache_utils.py")
        cls.ref_quant = frozen("quant_kv.py")

    def test_fp16_token_identical_to_50092c4(self):
        for pool in (False, True):
            for tar in (0., .5):
                model, source = model_cache()
                # Rebuild separately: get_seq_length closes over its cache.
                _, reference = model_cache()
                for frames in (6, 4):
                    kw = dict(model=model, system_size=3, inst_size=0, token_per_frame=6,
                              compress_frame_num=frames, method="infinipot-v", tar_ratio=tar,
                              query_ratio=.125, adaptive_pooling=pool)
                    _, actual_idx = kv.process_kv_cache(source, **kw)
                    _, expected_idx = self.ref_kv.process_kv_cache(reference, **kw)
                    for a, b, ia, ib in zip(source.layers, reference.layers, actual_idx, expected_idx):
                        self.assertTrue(torch.equal(ia, ib))
                        self.assertTrue(torch.equal(a.keys, b.keys))
                        self.assertTrue(torch.equal(a.values, b.values))

    def test_quant_token_cache_and_attention_identical_to_50092c4(self):
        for quantizer, bits in (("minmax", 4), ("kivi", 4), ("oscar", 2)):
            for pool in (False, True):
                with self.subTest(quantizer=quantizer, pool=pool):
                    actual = make_quant(quantizer, bits, adaptive_pooling=pool, van_granularity="token")
                    ref = make_quant(quantizer, bits, module=self.ref_quant, adaptive_pooling=pool)
                    for step, n in enumerate((3 + 48 * 6, 20 * 6, 20 * 6)):
                        for cache in (actual, ref):
                            feed(cache, n, step)
                        target = (3 + 20 * 6) * actual.fp16_token_bytes
                        for cache in (actual, ref):
                            cache.compress(target, 6, 2, "infinipot-v", .3)
                        for a, b in zip(actual.layers, ref.layers):
                            self.assertEqual(a.nbytes(), b.nbytes())
                            for ta, tb in zip(a._tensors(), b._tensors()):
                                self.assertEqual(ta is None, tb is None)
                                if ta is not None:
                                    self.assertEqual(ta.dtype, tb.dtype)
                                    self.assertTrue(torch.equal(ta, tb))
                            query = torch.randn(1, 4, 1, 64)
                            self.assertTrue(torch.equal(a.attend(query, .125), b.attend(query, .125)))

    def test_fp16_unit_selection_and_tar_unchanged(self):
        for mode, N in (("frame", 1), ("segment", 4)):
            for agg in ("mean", "sum", "max"):
                model, cache = model_cache(frames=13)
                expected_masks = []
                for layer in cache.layers:
                    keys = layer.keys[:, :, 3:]
                    normalized = keys / (keys.norm(dim=-1, keepdim=True) + 1e-9)
                    q = normalized[:, :, -6:].reshape(1, 2, 1, 6, 64)
                    old = normalized[:, :, :-6].reshape(1, 2, -1, 6, 64)
                    score = -(q.unsqueeze(3) * old.unsqueeze(2)).sum(-1).mean(2).reshape(1, 2, -1)
                    mask = torch.zeros(2, 13 * 6, dtype=torch.bool)
                    mask.scatter_(1, score.topk(9, dim=-1).indices[0], True)
                    mask[:, -6:] = True
                    expected_masks.append(mask)
                with mock.patch.object(kv, "select_van_units", wraps=select_van_units) as select:
                    kv.process_kv_cache(cache, model, 3, 0, 6, 5, method="infinipot-v", tar_ratio=.5,
                        query_ratio=.125, van_granularity=mode, van_segment_frames=N, van_agg=agg)
                for call, expected_mask in zip(select.call_args_list, expected_masks):
                    scores, keep, positions, T, gran, seg, reduction, mask = call.args
                    got = select_van_units(*call.args)
                    want = oracle(scores.tolist(), positions.tolist(), keep, T, seg, reduction, mask.tolist())
                    self.assertEqual(got.sort(-1).values.tolist(), [sorted(row) for row in want])
                    self.assertTrue(torch.equal(mask, expected_mask))
                self.assertEqual(cache.get_seq_length(), 3 + 30)

    def test_quant_units_budget_and_kivi_reselection(self):
        for quantizer, bits in (("kivi", 4), ("oscar", 2)):
            for mode, N in (("frame", 1), ("segment", 4)):
                for agg in ("mean", "max", "sum"):
                    with self.subTest(quantizer=quantizer, mode=mode, agg=agg):
                        cache = make_quant(quantizer, bits, van_granularity=mode, van_segment_frames=N,
                                           van_agg=agg, adaptive_pooling=True)
                        for step, n in enumerate((3 + 64 * 6, 32 * 6)):
                            feed(cache, n, step)
                            target = (3 + 13 * 6) * cache.fp16_token_bytes + 7
                            with mock.patch.object(quant, "select_van_units", wraps=select_van_units) as select:
                                cache.compress(target, 6, 2, "infinipot-v", .3)
                            self.assertLessEqual(cache.nbytes(), target)
                            self.assertGreater(len(select.call_args_list), 0)
                            if quantizer == "kivi":
                                self.assertGreater(len(select.call_args_list), 2)  # byte fit re-selected
                            for call in select.call_args_list:
                                scores, keep, positions, T, gran, seg, reduction, mask = call.args
                                got = select_van_units(*call.args)
                                want = oracle(scores[0].tolist(), positions[0].tolist(), keep, T, seg,
                                              reduction, mask[0].tolist())
                                self.assertEqual(got[0].sort(-1).values.tolist(), [sorted(row) for row in want])
                                self.assertEqual(got.shape[-1], keep)

    def test_impossible_budget_raises(self):
        for quantizer, bits in (("kivi", 4), ("oscar", 2)):
            for mode in ("token", "frame", "segment"):
                cache = make_quant(quantizer, bits, van_granularity=mode, van_segment_frames=4)
                feed(cache, 3 + 40 * 6)
                with self.assertRaises(ValueError):
                    cache.compress(1, 6, 2)

    def test_kivi_unit_fit_exhaustion_raises_without_truncation(self):
        for mode in ("frame", "segment"):
            with self.subTest(mode=mode):
                cache = make_quant(van_granularity=mode, van_segment_frames=4)
                feed(cache, 3 + 40 * 6)
                layer = cache.layers[0]
                target = (3 + 13 * 6) * cache.fp16_token_bytes // len(cache.layers)
                # Force even the final (empty) selection to fail its fit. Unit
                # mode must raise rather than truncate the last stale ranking.
                with mock.patch.object(layer, "_kivi_fit", side_effect=lambda rows, *a: rows.shape[-1] - 1):
                    with self.assertRaisesRegex(ValueError, "unit selection failed to converge"):
                        layer._compress_kivi(target, 6, 2, "infinipot-v", .3)


class TestConfigWithoutTransformers(unittest.TestCase):
    """Exercise the actual parser/config methods via AST, without importing optional model packages."""
    def test_token_call_signatures_remain_legacy(self):
        tree = ast.parse((ROOT / "qwen_inference_ovu.py").read_text())
        evaluator = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "OfflineVideoEval")
        methods = {x.name: x for x in evaluator.body if isinstance(x, ast.FunctionDef)}
        prefill_call = next(x for x in ast.walk(methods["_block_wise_prefill"]) if isinstance(x, ast.Call) and
                            isinstance(x.func, ast.Attribute) and x.func.attr == "_timed_compress" and
                            isinstance(x.args[0], ast.Name) and x.args[0].id == "process_kv_cache")
        quant_call = next(x for x in ast.walk(methods["_new_quant_cache"]) if isinstance(x, ast.Call) and
                          isinstance(x.func, ast.Name) and x.func.id == "QuantizedKVCache")
        ref_kv, ref_quant = frozen("kvcache_utils.py"), frozen("quant_kv.py")
        for mode in ("token", "frame", "segment"):
            for call, name, legacy, current in (
                (prefill_call, "process_kv_cache", ref_kv.process_kv_cache, kv.process_kv_cache),
                (quant_call, "QuantizedKVCache", ref_quant.QuantizedKVCache, quant.QuantizedKVCache),
            ):
                with self.subTest(mode=mode, caller=name):
                    config = dict(van_granularity=mode, van_segment_frames=4, van_agg="mean")
                    obj = mock.Mock(van_granularity=mode, dump_positions=0,
                                    model=types.SimpleNamespace(dtype=torch.float32))
                    obj.van_config.return_value = config
                    obj._timed_compress.side_effect = lambda fn, **kw: fn(**kw)
                    # Execute the production call expression against a strict
                    # legacy signature in token mode, without Transformers.
                    fn = mock.create_autospec(legacy if mode == "token" else current)
                    env = {x.id: getattr(mock.sentinel, x.id) for x in ast.walk(call) if isinstance(x, ast.Name)}
                    env.update(self=obj, torch=torch, **{name: fn})
                    eval(compile(ast.Expression(call), "call_signature", "eval"), env)
                    passed = {k: v for k, v in fn.call_args.kwargs.items() if k.startswith("van_")}
                    self.assertEqual(passed, {} if mode == "token" else config)

    def test_args_and_metadata(self):
        tree = ast.parse((ROOT / "qwen_inference_ovu.py").read_text())
        evaluator = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "OfflineVideoEval")
        methods = [x for x in evaluator.body if isinstance(x, ast.FunctionDef) and
                   x.name in ("van_config", "experiment_config", "selection_label")]
        parser = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "build_parser")
        import argparse
        namespace = dict(argparse=argparse, CORE_METHODS=quant.CORE_METHODS,
                         QUANTIZERS=quant.QUANTIZERS, KIVI_GROUP=32, KIVI_RESIDUAL=128,
                         OSCAR_CLIP_K=quant.OSCAR_CLIP_K, OSCAR_CLIP_V=quant.OSCAR_CLIP_V,
                         OSCAR_K_ROTATION=quant.OSCAR_K_ROTATION, OSCAR_V_ROTATION=quant.OSCAR_V_ROTATION,
                         git_repo_state=lambda: {"commit": "test", "dirty": False})
        cls = ast.ClassDef(name="OfflineVideoEval", bases=[], keywords=[], body=methods, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls, parser], type_ignores=[])), "config", "exec"), namespace)
        Ev = namespace["OfflineVideoEval"]
        Ev.DEFAULT_MAX_PIXELS = 128 * 28 * 28
        args = namespace["build_parser"]().parse_args(["--dataset", "videomme"])
        self.assertEqual((args.van_granularity, args.van_segment_frames, args.van_agg), ("token", 1, "mean"))
        for invalid in ("0", "-1", "1.5"):
            with contextlib.redirect_stderr(__import__("io").StringIO()), self.assertRaises(SystemExit):
                namespace["build_parser"]().parse_args(["--dataset", "videomme", "--van_granularity", "segment",
                                                        "--van_segment_frames", invalid])
        for mode in ("frame", "segment"):
            args = namespace["build_parser"]().parse_args(["--dataset", "videomme", "--van_granularity", mode,
                                                          "--van_segment_frames", "4", "--van_agg", "max"])
            self.assertEqual((args.van_granularity, args.van_segment_frames, args.van_agg), (mode, 4, "max"))
        # Same production expression that adds metadata to result rows.
        evaluate = next(x for x in evaluator.body if isinstance(x, ast.FunctionDef) and x.name == "evaluate_dataset")
        row_if = next(x for x in ast.walk(evaluate) if isinstance(x, ast.IfExp) and
                      isinstance(x.body, ast.Call) and isinstance(x.body.func, ast.Attribute) and x.body.func.attr == "van_config")
        obj = Ev()
        obj.van_segment_frames, obj.van_agg = 4, "mean"
        for mode in ("token", "frame", "segment"):
            obj.van_granularity = mode
            per_row = eval(compile(ast.Expression(row_if), "row", "eval"), {"self": obj})
            self.assertEqual(per_row, {} if mode == "token" else obj.van_config())
        for tar, van, pool, expected in ((True, True, False, "tar+van"), (True, True, True, "tar+van+pool"),
                                        (True, False, True, "tar"), (False, True, False, "van")):
            obj.tar, obj.van, obj.adaptive_pooling, obj.uniform_select = tar, van, pool, False
            for mode, suffix in (("token", ""), ("frame", "+van_frame"), ("segment", "+van_segment4")):
                obj.van_granularity = mode
                self.assertEqual(obj.selection_label(), expected + suffix)
            obj.van_granularity, obj.uniform_select = "token", True
            self.assertEqual(obj.selection_label(), "uniform")

    def test_checker_and_cli(self):
        meta = dict(van_granularity="frame", van_segment_frames=1, van_agg="mean")
        row = dict(kv_budget_ok=True, kv_bytes=100, kv_budget_before_compress=100,
                   max_kv_bytes_before_compress=100, prefill_time=1., decode_time=.1,
                   decode_time_s=.1, compress_time_s=.1, **meta)
        data = dict(experiment_config=meta, results=[row])
        self.assertEqual(check_results(data, "frame", expected_rows=1), 1)
        for key, bad in (("kv_bytes", 101), ("kv_budget_ok", False), ("van_granularity", "token"),
                         ("compress_time_s", None), ("kv_bytes", float("nan"))):
            broken = copy.deepcopy(data)
            broken["results"][0][key] = bad
            with self.assertRaises(ValueError):
                check_results(broken, "frame", expected_rows=1)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "results.json"
            cmd = [sys.executable, str(ROOT / "scripts/check_van_budget.py"), str(path),
                   "--granularity", "frame", "--expected-rows", "1"]
            path.write_text(json.dumps(data))
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            data["results"][0]["kv_budget_ok"] = False
            path.write_text(json.dumps(data))
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)


class TestSmokeScript(unittest.TestCase):
    def test_three_runs_fresh_dirs_and_fail_closed(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            data_root = Path(tmp) / "data"
            repo = data_root / "projects/InfiniPot-V-wt/van-granularity"
            (repo / "scripts").mkdir(parents=True)
            script = (ROOT / "scripts/smoke_van_granularity.sh").read_text().replace(
                "/data/dlehddnjs245", str(data_root))
            (repo / "scripts/smoke_van_granularity.sh").write_text(script)
            shutil.copyfile(ROOT / "scripts/check_van_budget.py", repo / "scripts/check_van_budget.py")
            # Mimic env.sh overwriting ROOT; REPO_DIR must survive it.
            (repo / "env.sh").write_text(f"ROOT={data_root}\nexport TMPDIR={data_root}/cache/tmp\n")
            (repo / "scripts/resolve_model.sh").write_text(
                f"export MODEL_PATH={data_root}/models/Qwen2-VL-7B-Instruct\n")
            dev_list = data_root / "dev.txt"
            dev_list.write_text("video\n")
            fakepy = data_root / "python"
            fakepy.write_text("#!" + sys.executable + "\n" + r'''
import json, os, pathlib, sys
if sys.argv[1] != "qwen_inference_ovu.py":
    os.execv(sys.executable, [sys.executable] + sys.argv[1:])
args = sys.argv[2:]
def arg(key):
    return args[args.index(key) + 1]
assert arg("--max_samples") == "5"
assert arg("--kv_bits") == "4" and arg("--kivi_group_size") == "64"
assert arg("--block_size") == "23" and arg("--compress_frame_num") == "17"
mode = arg("--van_granularity")
meta = dict(van_granularity=mode, van_segment_frames=int(arg("--van_segment_frames")), van_agg=arg("--van_agg"))
row = dict(kv_budget_ok=True, kv_bytes=100, kv_budget_before_compress=100, max_kv_bytes_before_compress=100,
           prefill_time=1, decode_time=1, decode_time_s=1, compress_time_s=1)
if mode != "token":
    row.update(meta)
if os.environ.get("BROKEN_MODE") == mode:
    row["kv_bytes"] = 101
out = pathlib.Path(arg("--output_dir")) / "Qwen2-VL-7B-Instruct" / arg("--exp_tag")
(out / "results.json").write_text(json.dumps(dict(experiment_config=meta, results=[row] * 5)))
with open("calls.txt", "a") as f:
    f.write(mode + "\n")
''')
            fakepy.chmod(0o755)
            env = dict(os.environ, PYTHON_BIN=str(fakepy), DEV_LIST=str(dev_list),
                       EXP_TAG="fresh", CUDA_VISIBLE_DEVICES="0")
            cmd = ["bash", "scripts/smoke_van_granularity.sh"]
            good = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            self.assertEqual((repo / "calls.txt").read_text().splitlines(), ["token", "frame", "segment"])
            again = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
            self.assertEqual(again.returncode, 1)
            self.assertEqual(len((repo / "calls.txt").read_text().splitlines()), 3)
            env.update(EXP_TAG="broken", BROKEN_MODE="frame")
            bad = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
            self.assertEqual((repo / "calls.txt").read_text().splitlines()[-2:], ["token", "frame"])


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers unavailable; rerun on seraph")
class TestTinyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_quant_kv import tiny_qwen25vl, tiny_inputs
        from qwen_inference_ovu import OfflineVideoEval
        cls.model, cls.Eval = tiny_qwen25vl(), OfflineVideoEval
        cls.inputs = staticmethod(tiny_inputs)
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT)
        rot = torch.eye(64).expand(2, -1, -1).contiguous()
        for filename in (quant.OSCAR_K_ROTATION, quant.OSCAR_V_ROTATION):
            torch.save({"layers": {i: {"rotation": rot[i]} for i in range(2)}}, Path(cls.tmp.name) / filename)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def evaluator(self, bits, mode):
        tokenizer = types.SimpleNamespace(eos_token_id=-1, decode=lambda ids, **kw: json.dumps(ids.tolist()))
        kw = dict(kv_quantizer="kivi", kivi_group_size=64, kivi_residual=48) if bits == 4 else (
             dict(kv_quantizer="oscar", oscar_rotation_dir=self.tmp.name) if bits == 2 else {})
        ev = self.Eval("tiny/Qwen2.5-VL", model=self.model, processor=types.SimpleNamespace(tokenizer=tokenizer),
                       block_size=8, compress_frame_num=6, compression_method="infinipot-v", kv_bits=bits,
                       van_granularity=mode, van_segment_frames=4, adaptive_pooling=True, **kw)
        ev.MAX_GEN_TOKENS = 3
        return ev

    def test_all_three_paths_and_token_baseline_outputs(self):
        import qwen_inference_ovu as qwen
        ref_quant, ref_kv = frozen("quant_kv.py"), frozen("kvcache_utils.py")
        for bits in (16, 4, 2):
            inputs = self.inputs(frames=40, grid_h=8, grid_w=12)[0]
            ev = self.evaluator(bits, "token")
            response = ev.block_process(inputs)
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(qwen, "process_kv_cache", ref_kv.process_kv_cache))
                for name, fn in vars(ref_quant.QuantKVLayer).items():
                    if callable(fn):
                        stack.enter_context(mock.patch.object(quant.QuantKVLayer, name, fn))
                stack.enter_context(mock.patch.object(quant.QuantizedKVCache, "compress", ref_quant.QuantizedKVCache.compress))
                ref_ev = self.evaluator(bits, "token")
                self.assertEqual(response, ref_ev.block_process(inputs))
            for mode in ("frame", "segment"):
                ev = self.evaluator(bits, mode)
                ev.block_process(inputs)
                self.assertEqual(ev.last_stats["gen_tokens"], 3)
                self.assertGreaterEqual(ev.last_stats["compress_time_s"], 0)
                if bits < 16:
                    self.assertTrue(ev.last_stats["kv_budget_ok"])
                    self.assertLessEqual(ev.last_stats["kv_bytes"], ev.last_stats["kv_budget_before_compress"])
                config = ev.experiment_config("videomme")
                self.assertEqual(config["van_granularity"], mode)
                self.assertEqual(config["van_segment_frames"], 4)

    def test_invalid_args(self):
        for bits in (16, 4, 2):
            with self.assertRaises(ValueError):
                self.Eval("unused", kv_bits=bits, compression_method="infinipot-v",
                          van_granularity="segment", van_segment_frames=0)


if __name__ == "__main__":
    unittest.main()
