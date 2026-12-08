"""
Quantization-only conditions A and B (docs/quantonly_ab.md): QuantizedKVCache(sys_fp16_tokens=...,
value_bits_per_layer=...) on a synthetic forced-replay stream, the CLI checks, the tiny-model replay and the submit
script's two new conditions.

    python -m pytest tests/test_quantonly_ab.py -v      (or python -m unittest tests.test_quantonly_ab)

A: uniform INT2 OSCAR, only system position 0 FP16 (sys_fp16_tokens=1): position 0 is bit-identical, positions
   1..sys_len-1 hold their OSCAR INT2 round trip (from the first compression on), nbytes counts them as INT.
B: uniform INT2 OSCAR keys, values of some layers KIVI INT4 (value_bits_per_layer): those layers' values are the
   KIVI value codes (quantize_groups, groups of kivi_group_size), every other tensor equals the uniform INT2 cache.
CPU only.
"""

import os
import shutil
import subprocess
import sys
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import (POS_DTYPE, QuantizedKVCache, dequantize_groups, parse_layer_ranges,  # noqa: E402
                      quant_token_bytes, quantize_groups, validate_quantonly_ab, value_bits_from_layers,
                      OSCAR_STAT_DTYPE)
from test_equal_bytes import random_rotations  # noqa: E402

L, H, D, SYS, T = 4, 2, 64, 5, 4
GS = 32  # value group of the INT4 layers (kivi_group_size); the runs use 64 with head_dim 128


def _cache(**kw):
    return QuantizedKVCache(L, H, D, 2, SYS, quantizer="oscar", use_flash=False, fp_elem_bytes=2,
                            oscar_rot_k=random_rotations(L, D), oscar_rot_v=random_rotations(L, D, 1),
                            kivi_group_size=GS, **kw)


def _stream(cache, seed=0, blocks=(5, 3, 3), recent=2, keep_frames=4):
    """Forced compressions after each block but the last; returns K, V [L, 1, H, n, D] and the final kept positions"""
    g = torch.Generator().manual_seed(seed)
    n_total = SYS + sum(blocks) * T
    K = torch.randn(L, 1, H, n_total, D, generator=g) * 2 + 0.5
    K[:, :, :, 0] *= 8  # a large first token (attention sink-like)
    V = torch.randn(L, 1, H, n_total, D, generator=g)
    for li in range(L):
        cache.update(K[li, :, :, :SYS], V[li, :, :, :SYS], li)
    kept = torch.empty(H, 0, dtype=torch.long)
    seen = SYS
    states = []
    for b, nf in enumerate(blocks):
        for li in range(L):
            cache.update(K[li, :, :, seen:seen + nf * T], V[li, :, :, seen:seen + nf * T], li)
        kept = torch.cat([kept, torch.arange(seen, seen + nf * T).expand(H, -1)], dim=1)
        seen += nf * T
        states.append([cache.layers[li].fp_k[:, :, :SYS].clone() for li in range(L)])
        if b == len(blocks) - 1:
            break
        score = torch.rand(H, kept.shape[1], generator=g)
        score[:, -recent * T:] = 2.0
        kept = kept.gather(1, score.topk(keep_frames * T, dim=1).indices.sort(dim=1).values)
        cache.compress_forced([kept] * L, T, recent)
    return K, V, kept, states


def _real_bytes(layer):
    return sum(t.numel() * t.element_size() for t in layer._tensors() if t is not None)


class TestConditionA(unittest.TestCase):
    def test_only_position0_fp16(self):
        cache = _cache(sys_fp16_tokens=1)
        K, V, _, states = _stream(cache)
        base = _cache()
        Kb, Vb, _, _ = _stream(base)
        for li in range(L):
            layer = cache.layers[li]
            # Before the first compression every system token is still the model's FP16 value
            self.assertTrue(torch.equal(states[0][li], K[li, :, :, :SYS]))
            # Position 0 stays bit-identical, positions 1..SYS-1 are their INT2 OSCAR round trip
            self.assertTrue(torch.equal(layer.fp_k[:, :, 0], K[li, :, :, 0]))
            self.assertTrue(torch.equal(layer.fp_v[:, :, 0], V[li, :, :, 0]))
            kq, vq = layer._dequant(*layer._quantize(K[li, :, :, 1:SYS], V[li, :, :, 1:SYS]), K.dtype)
            self.assertTrue(torch.equal(layer.fp_k[:, :, 1:SYS], kq))
            self.assertTrue(torch.equal(layer.fp_v[:, :, 1:SYS], vq))
            self.assertFalse(torch.equal(layer.fp_k[:, :, 1:SYS], K[li, :, :, 1:SYS]))
            self.assertEqual(layer.sys_quantized, SYS - 1)
            # Quantized once: unchanged after the second compression
            self.assertTrue(torch.equal(states[2][li], layer.fp_k[:, :, :SYS]))
            # The vision tokens are stored exactly as in the uniform INT2 cache
            bl = base.layers[li]
            for a, b in zip(layer._tensors()[2:], bl._tensors()[2:]):
                self.assertTrue((a is None and b is None) or torch.equal(a, b))
            self.assertTrue(torch.equal(layer.fp_k[:, :, SYS:], bl.fp_k[:, :, SYS:]))
            self.assertTrue(torch.equal(bl.fp_k[:, :, :SYS], Kb[li, :, :, :SYS]))  # baseline: all system FP16
            # Bytes: the SYS-1 system tokens counted as INT2 tokens instead of FP16
            per_tok = quant_token_bytes(D, 2, D, OSCAR_STAT_DTYPE)
            self.assertEqual(cache.layer_quant_token_bytes(li), per_tok)
            fp_tok = 2 * D * layer.fp_k.element_size()  # K and V of one token and head (fp32 here, fp16 in runs)
            self.assertEqual(layer.nbytes(), _real_bytes(layer) - (SYS - 1) * H * (fp_tok - per_tok))
            self.assertEqual(layer.nbytes(), bl.nbytes() - (SYS - 1) * H * (fp_tok - per_tok))
        st = cache.stats()
        self.assertEqual((st["sys_fp16_tokens"], st["sys_quant_tokens"]), (1, SYS - 1))
        self.assertEqual(st["kv_bytes"], cache.nbytes())
        self.assertNotIn("sys_fp16_tokens", base.stats())

    def test_zero_and_all(self):
        cache = _cache(sys_fp16_tokens=0)
        K, _, _, _ = _stream(cache)
        self.assertEqual(cache.layers[0].sys_quantized, SYS)
        self.assertFalse(torch.equal(cache.layers[0].fp_k[:, :, 0], K[0, :, :, 0]))
        cache = _cache(sys_fp16_tokens=SYS)  # every system token FP16 = the baseline
        K, _, _, _ = _stream(cache)
        self.assertEqual(cache.layers[0].sys_quantized, 0)
        self.assertTrue(torch.equal(cache.layers[0].fp_k[:, :, :SYS], K[0, :, :, :SYS]))


class TestConditionB(unittest.TestCase):
    def test_late_layer_values_int4(self):
        vbits = value_bits_from_layers([2, 3], L)
        self.assertEqual(vbits, [2, 2, 4, 4])
        cache = _cache(value_bits_per_layer=vbits)
        K, V, kept, _ = _stream(cache)
        base = _cache()
        _stream(base)
        for li in range(L):
            layer, bl = cache.layers[li], base.layers[li]
            # Keys (codes, scale, zero, key mean) and positions as in the uniform INT2 cache, every layer
            for a, b in ((layer.k_codes, bl.k_codes), (layer.k_scale, bl.k_scale), (layer.k_zero, bl.k_zero),
                         (layer.k_mean, bl.k_mean), (layer.pos, bl.pos), (layer.fp_k, bl.fp_k),
                         (layer.fp_v, bl.fp_v)):
                self.assertTrue(torch.equal(a, b))
            pos = layer.pos[0].long()
            v = V[li, 0].gather(1, pos.unsqueeze(-1).expand(-1, -1, D)).unsqueeze(0)
            if vbits[li] == 2:
                for a, b in ((layer.v_codes, bl.v_codes), (layer.v_scale, bl.v_scale), (layer.v_zero, bl.v_zero)):
                    self.assertTrue(torch.equal(a, b))
                self.assertEqual(layer.v_codes.shape[-1], D * 2 // 8)
            else:
                # KIVI INT4 values: per token, groups of GS along head_dim, fp16 scale / zero
                exp = quantize_groups(v, 4, GS)
                for a, b in zip((layer.v_codes, layer.v_scale, layer.v_zero), exp):
                    self.assertTrue(torch.equal(a, b))
                self.assertEqual(layer.v_codes.shape[-1], D * 4 // 8)
                self.assertEqual(layer.v_scale.shape[-1], D // GS)
                self.assertEqual(layer.v_scale.dtype, torch.float16)
                # dequant_range gives the KIVI dequantization; error well below the INT2 one
                _, v4 = layer.dequant_range(0, layer.num_quant(), torch.float32)
                self.assertTrue(torch.equal(v4, dequantize_groups(*exp, 4, torch.float32, GS)))
                _, v2 = bl.dequant_range(0, bl.num_quant(), torch.float32)
                self.assertLess(float((v4 - v).pow(2).mean()), 0.5 * float((v2 - v).pow(2).mean()))
            # Real storage: nbytes = tensors; per-token bytes match layer_quant_token_bytes
            self.assertEqual(layer.nbytes(), _real_bytes(layer))
            q_bytes = sum(t.numel() * t.element_size() for t in (layer.k_codes, layer.k_scale, layer.k_zero,
                                                                  layer.v_codes, layer.v_scale, layer.v_zero,
                                                                  layer.pos))
            self.assertEqual(q_bytes, H * layer.num_quant() * cache.layer_quant_token_bytes(li))
        exp4 = D * 4 // 8 + (D // GS) * 2 * 2 + D * 2 // 8 + 2 * 4 + torch.iinfo(POS_DTYPE).bits // 8
        self.assertEqual(cache.layer_quant_token_bytes(3), exp4)
        self.assertGreater(cache.nbytes(), base.nbytes())
        self.assertEqual(cache.stats()["value_bits_per_layer"], vbits)

    def test_attend_runs(self):
        cache = _cache(value_bits_per_layer=[2, 4, 2, 4])
        _stream(cache)
        q = torch.randn(1, 2 * H, 3, D)
        out = cache.layers[1].attend(q, D ** -0.5)
        self.assertEqual(tuple(out.shape[:1]), (1,))
        self.assertTrue(torch.isfinite(out).all())


class TestValidation(unittest.TestCase):
    def test_parse_layer_ranges(self):
        self.assertEqual(parse_layer_ranges("14-27"), list(range(14, 28)))
        self.assertEqual(parse_layer_ranges("1,3,5-6"), [1, 3, 5, 6])
        for bad in ("", "a", "5-3", "1,1", "1-2,2"):
            with self.assertRaises(ValueError):
                parse_layer_ranges(bad)
        self.assertEqual(value_bits_from_layers(parse_layer_ranges("14-27"), 28), [2] * 14 + [4] * 14)
        with self.assertRaises(ValueError):
            value_bits_from_layers([28], 28)

    def test_validate(self):
        self.assertEqual(validate_quantonly_ab(None, None, 4, 4, "kivi"), (None, None))
        for args in ((1, None, 4, 4, "oscar"), (1, None, 4, 2, "kivi"), (-1, None, 4, 2, "oscar"),
                     (None, [2, 4], 4, 2, "oscar"), (None, [2, 2, 2, 8], 4, 2, "oscar")):
            with self.assertRaises(ValueError):
                validate_quantonly_ab(*args)

    def test_cli(self):
        import contextlib
        import io
        from vkv.qwen_inference_ovu import build_parser, resolve_kv_args
        parser = build_parser()

        def parse(*extra):
            return resolve_kv_args(parser, parser.parse_args(["--dataset", "videomme", *extra]))
        ok = ["--kv_bits", "2", "--kv_quantizer", "oscar", "--force_keep_indices_from", "ref"]
        self.assertEqual(parse(*ok, "--value_4bit_layers", "14-27").value_4bit_layers, list(range(14, 28)))
        self.assertEqual(parse(*ok, "--sys_fp16_tokens", "1").sys_fp16_tokens, 1)
        self.assertIsNone(parse(*ok).sys_fp16_tokens)
        for bad in (["--kv_bits", "4", "--kv_quantizer", "kivi", "--force_keep_indices_from", "r",
                     "--sys_fp16_tokens", "1"],
                    ["--kv_bits", "2", "--kv_quantizer", "oscar", "--sys_fp16_tokens", "1"],
                    ok + ["--value_4bit_layers", "x"], ok + ["--sys_fp16_tokens", "-1"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(*bad)


class TestTinyModelReplay(unittest.TestCase):
    """The reference / replay of tests/test_force_keep.py's tiny model with conditions A and B"""

    @classmethod
    def setUpClass(cls):
        import test_force_keep as tfk
        cls.base = tfk.TestTinyModel
        cls.base.setUpClass()

    @classmethod
    def tearDownClass(cls):
        cls.base.tearDownClass()

    def _replay(self, **kw):
        b = self.base
        ev = b._make(force_keep_indices_from=b.ref_dir, adaptive_pooling=True, kv_bits=2, kv_quantizer="oscar",
                     oscar_rotation_dir=b.rot_dir, **kw)
        cache, _, stats = b._run(ev)
        return ev, stats

    def test_conditions(self):
        _, s2 = self._replay()
        evA, sA = self._replay(sys_fp16_tokens=1)
        # a non-default kivi_group_size (the runs pass 64) must pass the constructor checks with kv_quantizer oscar
        evB, sB = self._replay(value_4bit_layers=[1], kivi_group_size=16)
        for st in (s2, sA, sB):
            self.assertTrue(st["force_keep_ok"])
            self.assertEqual(st["quant_tokens_per_head"], s2["quant_tokens_per_head"])
        self.assertEqual((sA["sys_fp16_tokens"], sA["sys_quant_tokens"]), (1, self.base.sys_len - 1))
        self.assertLess(sA["kv_bytes"], s2["kv_bytes"])
        self.assertEqual(sB["value_bits_per_layer"], [2, 4])
        self.assertGreater(sB["kv_bytes"], s2["kv_bytes"])
        cA, cB = evA.experiment_config("videomme"), evB.experiment_config("videomme")
        self.assertEqual(cA["sys_fp16_tokens"], 1)
        self.assertNotIn("value_bits_per_layer", cA)
        self.assertEqual((cB["value_4bit_layers"], cB["value_bits_per_layer"], cB["value_kivi_group_size"]),
                         ([1], [2, 4], 16))
        with self.assertRaises(ValueError):  # kivi_group_size with oscar only for value_4bit_layers
            self.base._make(force_keep_indices_from=self.base.ref_dir, kv_bits=2, kv_quantizer="oscar",
                            oscar_rotation_dir=self.base.rot_dir, kivi_group_size=16)
        with self.assertRaises(ValueError):  # replay only
            self.base._make(kv_bits=2, kv_quantizer="oscar", oscar_rotation_dir=self.base.rot_dir,
                            sys_fp16_tokens=1)


class TestSbatchFailureLog(unittest.TestCase):
    """scripts/eval/eval_ovu_slurm.sbatch: a failing srun copies the worker stderr tail into the slurm log (job 124058_0
    failed with only 'srun: error ... exit code 1' there; the traceback was in $RUN_DIR/logs/job-*-worker-0.err)"""

    def _block(self):
        text = open(os.path.join(ROOT, "scripts", "eval", "eval_ovu_slurm.sbatch")).read()
        start = text.index("srun_rc=0")
        end = text.index('    exit "$srun_rc"\nfi\n', start) + len('    exit "$srun_rc"\nfi\n')
        return text[start:end]

    def _run(self, rc):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            stub = (f'srun() {{ printf "Traceback\\nValueError: bad option\\n" > "$RUN_DIR/logs/job-7-worker-0.err"; '
                    f'return {rc}; }}\n')
            script = "set -euo pipefail\n" + stub + self._block() + 'echo "after srun"\n'
            env = dict(os.environ, RUN_DIR=d, SLURM_JOB_ID="7", num_workers="1")
            os.makedirs(os.path.join(d, "logs"))
            return subprocess.run(["bash", "-c", 'gpu_args=(); ' + script], env=env, capture_output=True, text=True)

    def test_failure_prints_worker_stderr(self):
        p = self._run(1)
        self.assertEqual(p.returncode, 1)
        self.assertIn("srun failed (exit 1)", p.stdout)
        self.assertIn("ValueError: bad option", p.stdout)
        self.assertNotIn("after srun", p.stdout)

    def test_success_continues(self):
        p = self._run(0)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("after srun", p.stdout)
        self.assertNotIn("srun failed", p.stdout)


class TestSubmitAB(unittest.TestCase):
    """The two new conditions in scripts/eval/submit_quantonly_eval.sh and the submit_quantonly_ab.sh wrapper (DRY_RUN)"""

    def setUp(self):
        import test_quantonly_submit as tqs
        self.tqs = tqs
        self.case = tqs.TestSubmitQuantonly("test_syntax")
        self.case.setUp()
        # The scratch checkout needs the new flags and the wrapper next to the rewritten script
        os.makedirs(os.path.join(self.case.wt, "vkv"), exist_ok=True)
        with open(os.path.join(self.case.wt, "vkv", "qwen_inference_ovu.py"), "a") as f:
            f.write('parser.add_argument("--sys_fp16_tokens")\nparser.add_argument("--value_4bit_layers")\n')
        git = ["git", "-C", self.case.wt, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git + ["commit", "-qam", "flags"], check=True)
        self.case.sha = subprocess.run(["git", "-C", self.case.wt, "rev-parse", "--short", "HEAD"],
                                       capture_output=True, text=True, check=True).stdout.strip()

    def tearDown(self):
        self.case.tearDown()

    def test_dry_run_ab(self):
        c = self.case
        res = c._run(DRY_RUN="1", CONDS="tok-all2-sys0fp16 tok-all2-v4l14to27", unset=("SHORT_SHARDS",
                                                                                         "ANSWER_MODE",
                                                                                         "MAX_NEW_TOKENS"))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = c._cmds(res.stdout)
        self.assertEqual(len(cmds), 20)
        rot, ref = f"{c.data}/{self.tqs.ROT_REL}", c.ref
        expect = {
            "tok-all2-sys0fp16": f"--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir {rot} "
                                 f"--force_keep_indices_from {ref} --sys_fp16_tokens 1 ",
            "tok-all2-v4l14to27": f"--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir {rot} "
                                  f"--force_keep_indices_from {ref} --value_4bit_layers 14-27 --kivi_group_size 64 ",
        }
        for cond, args in expect.items():
            mine = [x for x in cmds if f"-{cond}-reasonmin128-" in x]
            self.assertEqual(len(mine), 10)
            for x in mine:
                self.assertIn("scripts/eval/eval_ovu_slurm.sbatch " + args, x)
                self.assertIn("--answer_mode reason --max_new_tokens 512 --min_new_tokens 128", x)
                self.assertIn("--gpus-per-task=1 -t 08:00:00", x)
                self.assertIn(f"_reasonmin128_{c.sha}", x)
                self.assertIn("PYTHON_BIN=", x)
                self.assertIn("VIRTUAL_ENV=", x)
        self.assertEqual(sum("-long-" in x for x in cmds), 12)

    def test_wrapper(self):
        c = self.case
        subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "eval", "submit_quantonly_ab.sh")], check=True)
        # Wrapper copy next to the rewritten script, WT default moved under the scratch /data
        with open(os.path.join(ROOT, "scripts", "eval", "submit_quantonly_ab.sh")) as f:
            text = f.read().replace(self.tqs.DATA, c.data)
        wt_ab = os.path.join(c.data, "projects/InfiniPot-V-wt/quantonly-ab")
        shutil.copytree(c.wt, wt_ab, symlinks=True)
        wrapper = os.path.join(os.path.dirname(c.script), "submit_quantonly_ab.sh")
        with open(wrapper, "w") as f:
            f.write(text)
        env = {k: v for k, v in os.environ.items() if k not in ("CONDS", "OUTPUT_DIR", "WT", "SHORT_SHARDS")}
        env.update(EXPECTED_SHA=c.sha, EXPECT_PER_SPLIT="3", DRY_RUN="1")
        res = subprocess.run(["bash", wrapper], capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = c._cmds(res.stdout)
        self.assertEqual(len(cmds), 20)
        self.assertTrue(all(f"OUTPUT_DIR={wt_ab}/results/quantonly_ab_20261118" in x for x in cmds))
        smoke = subprocess.run(["bash", wrapper], capture_output=True, text=True,
                               env={**env, "SMOKE": "1", "CONDS": "tok-all2-v4l14to27", "SPLITS": "long"})
        self.assertEqual(smoke.returncode, 0, smoke.stderr)
        self.assertEqual(len(c._cmds(smoke.stdout)), 1)
        self.assertIn("--max_samples 2", c._cmds(smoke.stdout)[0])
        self.assertFalse(os.path.exists(os.path.join(wt_ab, "results")))


class TestSummaryTag(unittest.TestCase):
    """scripts/analysis/quantonly_summary.py names the runs of these tags by condition + mode (long and short pooled)"""

    def test_tag_re(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
        from quantonly_summary import TAG_RE
        for name, cond, mode, smoke in (
                ("quantonly_tok-all2_vmmelong_6k_pool_reasonmin128_c86fd3a", "tok-all2", "_reasonmin128", None),
                ("quantonly_tok-all2-v4l14to27_vmmeshort_6k_pool_reasonmin128_1a2b3c4", "tok-all2-v4l14to27",
                 "_reasonmin128", None),
                ("quantonly_tok-all2-sys0fp16_vmmelong_6k_pool_reasonmin128_smoke_1a2b3c4", "tok-all2-sys0fp16",
                 "_reasonmin128", "_smoke"),
                ("quantonly_tok-all4_vmmelong_6k_pool_reason_9f490d7", "tok-all4", "_reason", None),
                ("quantonly_tok-all4_vmmelong_6k_pool_9f490d7", "tok-all4", None, None)):
            m = TAG_RE.match(name)
            self.assertIsNotNone(m, name)
            self.assertEqual((m.group("cond"), m.group("mode"), m.group("smoke")), (cond, mode, smoke))


if __name__ == "__main__":
    unittest.main()
