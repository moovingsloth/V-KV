"""
Tests for the dev queue additions: --kivi_group_size, --video_list and scripts/submit_dev_queue.sh

    python -m pytest tests/test_dev_queue.py -v

- KIVI with kivi_group_size 64: key groups of 64 positions, value groups of 64 values, kept tokens hold the codes of
  the whole stream, nbytes() is every stored tensor and the byte formula, budgets hold; the default stays 32.
- The INT4 KIVI prefill with group 64 keeps its budgets and records the group size; kivi_group_size needs kivi.
- --video_list keeps the listed videos' samples (before sharding).
- submit_dev_queue.sh: budgets, eval args (kept_* modes too), EXP_TAG, MODEL, PYTHON_BIN, "<jobid> <run>", nothing
  submitted on a bad run or on oscar runs of another model without ROT_DIR; QUESTION_IDS appends --question_ids, the
  commands without it are unchanged.
CPU only.
"""

import os
import stat
import subprocess
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quant_kv import (  # noqa: E402
    KIVI_GROUP, QuantizedKVCache, dequantize_groups, kivi_dequantize_keys, kivi_group_bytes, kivi_quantize_keys,
    kivi_token_bytes, quantize_groups,
)
from test_kivi import _layer_bytes, _stream  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "submit_dev_queue.sh"


class TestKiviGroupSize(unittest.TestCase):
    H, D, sys_len, T = 2, 64, 3, 6

    def _cache(self, group, L=1, bits=4):
        return QuantizedKVCache(L, self.H, self.D, bits, self.sys_len, quantizer="kivi", use_flash=False,
                                fp_elem_bytes=2, kivi_residual=12, kivi_group_size=group)

    def _feed(self, cache, k, v):
        for l in range(len(cache.layers)):
            cache.update(k, v, l)

    def test_default_and_bytes(self):
        self.assertEqual(QuantizedKVCache(2, 4, 128, 4, 10, quantizer="kivi").group_size, KIVI_GROUP)
        for group in (32, 64):
            cache = QuantizedKVCache(2, 4, 128, 4, 10, quantizer="kivi", kivi_group_size=group)
            self.assertEqual(cache.group_size, group)
            # V scale / zero per group of values; a key group's stats do not depend on its length
            self.assertEqual(cache.quant_token_bytes, 64 + 64 + 2 * (128 // group) * 2 + 4)
            self.assertEqual(cache.quant_token_bytes, kivi_token_bytes(128, 4, group))
            self.assertEqual(cache.kivi_group_bytes, kivi_group_bytes(4, 128))
        with self.assertRaises(AssertionError):  # must divide head_dim
            QuantizedKVCache(2, 4, 128, 4, 10, quantizer="kivi", kivi_group_size=48)
        with self.assertRaises(ValueError):
            QuantizedKVCache(2, 4, 128, 4, 10, quantizer="kivi", kivi_group_size=0)
        # Ignored by the other quantizers
        self.assertEqual(QuantizedKVCache(2, 4, 128, 4, 10, kivi_group_size=64).group_size, 64)  # minmax's own 64
        self.assertEqual(QuantizedKVCache(2, 4, 128, 4, 10, kivi_group_size=32).group_size, 64)

    def test_explicit_default_is_identical(self):
        s, T = self.sys_len, self.T
        k, v = _stream(self.H, s + 30 * T, self.D, 5)
        caches = [QuantizedKVCache(1, self.H, self.D, 4, s, quantizer="kivi", use_flash=False, fp_elem_bytes=2,
                                   kivi_residual=12, **kw) for kw in ({}, {"kivi_group_size": KIVI_GROUP})]
        for cache in caches:
            self._feed(cache, k, v)
            cache.compress(cache.nbytes() * 6 // 10, T, 1, "infinipot-v", 0.25)
        a, b = (c.layers[0] for c in caches)
        for name in ("k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos", "k_groups"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)

    def test_group_64_stream_codes_and_budget(self):
        s, T, H, D, G = self.sys_len, self.T, self.H, self.D, 64
        k_all, v_all = _stream(H, s + 80 * T, D, 3)
        for bits in (4, 2):
            cache = self._cache(G, L=2, bits=bits)
            layer = cache.layers[0]
            end = s + 30 * T
            self._feed(cache, k_all[:, :, :end], v_all[:, :, :end])
            target = (s + 20 * T) * cache.fp16_token_bytes  # FP16 part: at most 3 + 63 carried + 12 recent tokens
            for step in range(4):
                self.assertTrue(cache.compress(target, T, 1, "infinipot-v", 0.25))
                self.assertLessEqual(cache.nbytes(), target)
                self.assertLess(layer.fp_carry, G)
                for l in cache.layers:
                    n, n_groups = l.num_quant(), l.k_groups.numel()
                    formula = (2 * H * D * 2 * l.num_fp() + H * n * (2 * D * bits // 8 + 2 * 2 * D // G + 4)
                               + n_groups * (2 * H * D * 2 + 4))
                    self.assertEqual(l.nbytes(), _layer_bytes(l))
                    self.assertEqual(l.nbytes(), formula)
                    self.assertEqual(tuple(l.v_scale.shape), (1, H, n, D // G))
                self._feed(cache, k_all[:, :, end:end + 8 * T], v_all[:, :, end:end + 8 * T])
                end += 8 * T
            # Kept tokens: KIVI of the whole stream with groups of 64 positions
            n_q = layer.num_quant()
            n_groups = int(layer.k_groups.max()) + 1
            vis_k = k_all[:, :, s:s + n_groups * G]
            vis_v = v_all[:, :, s:s + n_groups * G]
            kp, ks, kz = kivi_quantize_keys(vis_k, bits, G)
            k_ref = kivi_dequantize_keys(kp, ks.repeat_interleave(G, dim=-2), kz.repeat_interleave(G, dim=-2), bits,
                                         torch.float32)
            v_ref = dequantize_groups(*quantize_groups(vis_v, bits, G), bits, torch.float32, G)
            idx = (layer.pos.long() - s).unsqueeze(-1).expand(-1, -1, -1, D)
            k_hat, v_hat = layer.dequant_range(0, n_q, torch.float32)
            self.assertTrue(torch.equal(k_hat, k_ref.gather(2, idx)))
            self.assertTrue(torch.equal(v_hat, v_ref.gather(2, idx)))
            self.assertTrue(torch.equal(layer.k_groups.long(), torch.unique((layer.pos.long() - s) // G)))


class TestKiviGroupSizeEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def test_prefill_group_64(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=64, grid_h=8, grid_w=12)  # 24 tokens per frame
        ev = self._evaluator(4, kv_quantizer="kivi", kivi_residual=48, kivi_group_size=64)
        cache, _ = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        self.assertEqual(cache.group_size, 64)
        budget_pre = (sys_len + ev.block_size * T) * cache.fp16_token_bytes
        self.assertTrue(any(e["compressed"] for e in ev.last_block_log))
        self.assertLessEqual(cache.nbytes(), budget_pre)
        for layer in cache.layers:
            self.assertGreater(layer.num_quant(), 0)
            self.assertEqual(layer.nbytes(), _layer_bytes(layer))
        config = ev.experiment_config("videomme")
        self.assertEqual((config["kivi_group_size"], config["kivi_residual"]), (64, 48))
        self.assertEqual(self._evaluator(4, kv_quantizer="kivi").experiment_config("videomme")["kivi_group_size"],
                         32)

    def test_group_size_needs_kivi(self):
        for quantizer in ("minmax", "oscar"):
            with self.assertRaises(ValueError):
                self._evaluator(4, kv_quantizer=quantizer, kivi_group_size=64, oscar_rotation_dir="x")
        with self.assertRaises(ValueError):
            self._evaluator(4, kv_quantizer="kivi", kivi_group_size=0)
        # Default: configs of the other quantizers unchanged
        self.assertNotIn("kivi_group_size", self._evaluator(4).experiment_config("videomme"))


class TestVideoList(unittest.TestCase):
    def test_filter(self):
        from qwen_inference_ovu import build_parser, filter_by_video_list, read_video_list, shard_by_video
        import tempfile
        data = [{"video": f"/v/{name}.mp4", "video_name": name, "q": i}
                for i, name in enumerate(["a", "a", "b", "c", "c", "c", "d"])]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("c\n\n# comment\n a \nzz  # not in the dataset\nc\n")
        try:
            names = read_video_list(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(names, ["c", "a", "zz"])
        kept, missing = filter_by_video_list(data, names)
        self.assertEqual([item["q"] for item in kept], [0, 1, 3, 4, 5])  # dataset order
        self.assertEqual(missing, ["zz"])
        # Sharding splits the filtered videos
        self.assertEqual({item["video_name"] for item in shard_by_video(kept, 2, 0)}, {"a"})
        self.assertEqual({item["video_name"] for item in shard_by_video(kept, 2, 1)}, {"c"})
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertIsNone(args.video_list)
        self.assertEqual(args.kivi_group_size, KIVI_GROUP)


class TestSubmitDevQueue(unittest.TestCase):
    BUDGETS = {"3k": (23, 17), "4.5k": (35, 26), "6k": (46, 34), "9k": (69, 51), "12k": (92, 68)}

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        sbatch = bin_dir / "sbatch"
        # Records env and argv of each call, answers like --parsable
        sbatch.write_text('#!/usr/bin/env bash\nn=$(ls "$REC" | wc -l)\n'
                          '{ printf "%s\\0" "$BLOCK_SIZE" "$COMPRESS_FRAMES" "$EXP_TAG" "$MODEL" "$DATASET" '
                          '"$METHOD" "$MAX_FRAMES" "${PYTHON_BIN:-}" "$@"; } > "$REC/$n"\necho "$((900 + n));cl"\n')
        sbatch.chmod(sbatch.stat().st_mode | stat.S_IXUSR)
        (self.tmp / "rec").mkdir()
        self.dev_list = self.tmp / "dev.txt"
        self.dev_list.write_text("abc\n")
        self.rot = self.tmp / "rot"
        self.rot.mkdir()
        for f in ("k_rotation_qqt_r_h_pbr.pt", "v_rotation_sst_r_h_pbr.pt"):
            (self.rot / f).write_text("")
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("PYTHON_BIN", "DRY_RUN", "MODEL", "EXP_TAG", "BLOCK_SIZE", "COMPRESS_FRAMES",
                                 "EXTRA_ARGS", "TAG_SUFFIX", "QUESTION_IDS", "NTASKS", "JOB_PREFIX")}
        self.env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", REC=str(self.tmp / "rec"),
                        DEV_LIST="dev.txt", ROT_DIR="rot")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp)

    def _run(self, *runs, **env):
        return subprocess.run(["bash", str(SCRIPT), *runs], env={**self.env, **env}, cwd=self.tmp,
                              capture_output=True, text=True)

    def _calls(self):
        calls = []
        for rec in sorted((self.tmp / "rec").iterdir(), key=lambda p: int(p.name)):
            fields = rec.read_text().split("\0")[:-1]
            calls.append((fields[:8], fields[8:]))
        return calls

    def test_executable(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))

    def test_runs(self):
        runs = ["fp16_3k", "int4_kivi_4.5k", "int4_kivi_g64_6k", "int4_kivi_r32_9k", "int4_kivi_r128_12k",
                "int4_kivi_r256_3k", "int4_oscar_6k", "int4_minmax_4.5k"]
        py = self.tmp / "py"
        py.symlink_to(sys.executable)
        res = self._run(*runs, PYTHON_BIN="py")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.splitlines(), [f"{900 + i} {run}" for i, run in enumerate(runs)])
        calls = self._calls()
        self.assertEqual(len(calls), len(runs))
        paper = ["--video_max_pixels", "0", "--video_total_pixels", "19267584", "--tar_ratio", "0.5",
                 "--query_ratio", "0.125", "--video_list", str(self.dev_list)]
        modes = {
            "fp16": ["--kv_bits", "16"],
            "int4_kivi": ["--kv_bits", "4", "--kv_quantizer", "kivi"],
            "int4_kivi_g64": ["--kv_bits", "4", "--kv_quantizer", "kivi", "--kivi_group_size", "64"],
            "int4_kivi_r32": ["--kv_bits", "4", "--kv_quantizer", "kivi", "--kivi_residual", "32"],
            "int4_kivi_r128": ["--kv_bits", "4", "--kv_quantizer", "kivi", "--kivi_residual", "128"],
            "int4_kivi_r256": ["--kv_bits", "4", "--kv_quantizer", "kivi", "--kivi_residual", "256"],
            "int4_oscar": ["--kv_bits", "4", "--kv_quantizer", "oscar", "--oscar_rotation_dir", str(self.rot)],
            "int4_minmax": ["--kv_bits", "4", "--kv_quantizer", "minmax"],
        }
        for run, (env, argv) in zip(runs, calls):
            mode, budget = run.rsplit("_", 1)
            block, compress = self.BUDGETS[budget]
            # The venv-style symlink is kept, not resolved to the base interpreter
            self.assertEqual(env, [str(block), str(compress), f"dev_{run}", "Qwen/Qwen2-VL-7B-Instruct", "videomme",
                                   "infinipot-v", "768", str(py)])
            self.assertEqual(argv, ["--parsable", "--array=0", "-J", f"ipv-dev-{run}", "--export=ALL",
                                    "scripts/eval_ovu_slurm.sbatch", *modes[mode], *paper])

    def test_kept_runs_and_model(self):
        """kept_* modes (FP16 eviction, real INT storage of the kept tokens); MODEL selects the model"""
        runs = ["kept_int4_kivi_g64_3k", "kept_int4_kivi_g64_12k", "kept_int2_oscar_3k", "kept_int2_oscar_12k"]
        modes = {
            "kept_int4_kivi_g64": ["--kv_bits", "16", "--kept_kv_bits", "4", "--kv_quantizer", "kivi",
                                   "--kivi_group_size", "64"],
            "kept_int2_oscar": ["--kv_bits", "16", "--kept_kv_bits", "2", "--kv_quantizer", "oscar",
                                "--oscar_rotation_dir", str(self.rot)],
        }
        for model in (None, "Qwen/Qwen2.5-VL-7B-Instruct"):
            with self.subTest(model=model):
                for rec in (self.tmp / "rec").iterdir():
                    rec.unlink()
                res = self._run(*runs, **({"MODEL": model} if model else {}))
                self.assertEqual(res.returncode, 0, res.stderr)
                calls = self._calls()
                self.assertEqual(len(calls), len(runs))
                for run, (env, argv) in zip(runs, calls):
                    mode, budget = run.rsplit("_", 1)
                    self.assertEqual(env[:5], [str(self.BUDGETS[budget][0]), str(self.BUDGETS[budget][1]),
                                               f"dev_{run}", model or "Qwen/Qwen2-VL-7B-Instruct", "videomme"])
                    self.assertEqual(argv[5:6 + len(modes[mode])], ["scripts/eval_ovu_slurm.sbatch", *modes[mode]])
        for rec in (self.tmp / "rec").iterdir():
            rec.unlink()
        env = {k: v for k, v in self.env.items() if k != "ROT_DIR"}
        # Another model's oscar runs need its own rotations; non-oscar runs do not
        res = subprocess.run(["bash", str(SCRIPT), "kept_int2_oscar_3k"], env={**env, "MODEL": "Qwen/Qwen2.5-VL-7B-Instruct"},
                             cwd=self.tmp, capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("ROT_DIR", res.stderr)
        self.assertEqual(self._calls(), [])
        res = subprocess.run(["bash", str(SCRIPT), "kept_int4_kivi_g64_3k"],
                             env={**env, "MODEL": "Qwen/Qwen2.5-VL-7B-Instruct"}, cwd=self.tmp, capture_output=True,
                             text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotEqual(self._run("kept_int4_kivi_gx_3k").returncode, 0)
        # Rotations calibrated on another model (calibration.json of scripts/oscar_calibrate.py) are refused
        (self.rot / "calibration.json").write_text(
            '{\n  "args": {\n    "model_path": "/data/x/models/Qwen2.5-VL-7B-Instruct",\n    "dataset": "mlvu"\n')
        for rec in (self.tmp / "rec").iterdir():
            rec.unlink()
        res = self._run("kept_int2_oscar_3k")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("calibrated on Qwen2.5-VL-7B-Instruct", res.stderr)
        self.assertEqual(self._run("kept_int2_oscar_3k", MODEL="Qwen/Qwen2.5-VL-7B-Instruct").returncode, 0)
        self.assertEqual(len(self._calls()), 1)

    def test_bad_run_submits_nothing(self):
        for runs in (["fp16_6k", "fp16_5k"], ["fp16_6k", "int4_foo_6k"], ["fp16_6k", "6k"],
                     ["int4_kivi_gx_6k"], []):
            res = self._run(*runs)
            self.assertNotEqual(res.returncode, 0, runs)
            self.assertEqual(self._calls(), [], runs)

    def test_missing_inputs_submit_nothing(self):
        self.assertNotEqual(self._run("fp16_6k", DEV_LIST="nope.txt").returncode, 0)
        self.assertNotEqual(self._run("int4_oscar_6k", ROT_DIR="nope").returncode, 0)
        self.assertNotEqual(self._run("fp16_6k", PYTHON_BIN="nope").returncode, 0)
        self.assertEqual(self._calls(), [])
        # OSCAR rotations are only needed by oscar runs
        self.assertEqual(self._run("fp16_6k", ROT_DIR="nope").returncode, 0)

    def test_dry_run(self):
        res = self._run("int4_kivi_6k", DRY_RUN="1")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("BLOCK_SIZE=46 COMPRESS_FRAMES=34", res.stdout)
        self.assertEqual(self._calls(), [])

    def test_kept_overlap_dry_run(self):
        runs = ["kept_int4_kivi_g64_3k", "kept_int4_kivi_g64_12k", "kept_int2_oscar_3k", "kept_int2_oscar_12k"]
        video_list = ROOT / "scripts" / "kept_overlap_videos.txt"
        self.assertEqual(video_list.read_text().splitlines(), ["InHaW59CmDw", "xKiRmesHWIA"])
        res = self._run(*runs, DRY_RUN="1", DEV_LIST=str(video_list), EXTRA_ARGS="--kept_overlap_diag",
                        TAG_SUFFIX="_overlap", NTASKS="1", JOB_PREFIX="ipv-ovl1g")
        self.assertEqual(res.returncode, 0, res.stderr)
        commands = res.stdout.splitlines()
        self.assertEqual(len(commands), 4)
        for run, command in zip(runs, commands):
            self.assertIn(f"EXP_TAG=dev_{run}_overlap ", command)
            self.assertIn(f"--video_list {video_list} --kept_overlap_diag", command)
            self.assertIn(f"-J ipv-ovl1g-{run} ", command)
            self.assertIn("--ntasks=1 ", command)
        self.assertEqual(self._calls(), [])

    def test_question_ids_dry_run(self):
        """QUESTION_IDS appends --question_ids after EXTRA_ARGS; unset or empty, the commands are those of 4a33a21"""
        runs = {"kept_int4_kivi_g64_3k": "--kv_bits 16 --kept_kv_bits 4 --kv_quantizer kivi --kivi_group_size 64",
                "fp16_12k": "--kv_bits 16"}
        unchanged = [
            f"MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v BLOCK_SIZE={self.BUDGETS[budget][0]} "
            f"COMPRESS_FRAMES={self.BUDGETS[budget][1]} MAX_FRAMES=768 OUTPUT_DIR=results/ovu EXP_TAG=dev_{run} "
            f"sbatch --parsable --array=0 -J ipv-dev-{run} --export=ALL scripts/eval_ovu_slurm.sbatch {mode} "
            f"--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 "
            f"--video_list {self.dev_list} --kept_overlap_diag"
            for run, mode in runs.items() for budget in [run.rsplit("_", 1)[1]]]
        for env in ({}, {"QUESTION_IDS": ""}):
            res = self._run(*runs, DRY_RUN="1", EXTRA_ARGS="--kept_overlap_diag", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.splitlines(), unchanged, env)
        res = self._run(*runs, DRY_RUN="1", EXTRA_ARGS="--kept_overlap_diag", QUESTION_IDS="592-1,605-1")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.splitlines(), [line + " --question_ids 592-1,605-1" for line in unchanged])
        self.assertEqual(self._calls(), [])
        # Submitted: one argument, after the other args
        self.assertEqual(self._run("fp16_12k", QUESTION_IDS="592-1,605-1").returncode, 0)
        self.assertEqual(self._run("fp16_12k").returncode, 0)
        (_, with_ids), (_, without) = self._calls()
        self.assertEqual(with_ids, without + ["--question_ids", "592-1,605-1"])
        self.assertEqual(without[-2:], ["--video_list", str(self.dev_list)])

    def test_budgets_proportional(self):
        """Budgets are 3k x {1, 1.5, 2, 3, 4} (= frames at 130 tokens per frame), 4.5k rounded half up"""
        import math
        for name, (block, compress) in self.BUDGETS.items():
            scale = float(name[:-1]) / 3
            self.assertEqual(block, math.floor(23 * scale + 0.5))
            self.assertEqual(compress, math.floor(17 * scale + 0.5))
            self.assertEqual(block, round(float(name[:-1]) * 1000 / 130))


if __name__ == "__main__":
    unittest.main()
