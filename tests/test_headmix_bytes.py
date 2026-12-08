"""
Same memory = same stored bytes for head-wise mixed precision: a mixed run's KV cap is the FP16 cap of the uniform runs
(system + block_size frames in FP16), every stored tensor (codes, scales, zeros, OSCAR key means, KIVI key group ids,
positions, FP16 system / recent part) is counted, the results record bytes, kept tokens per head, avg_kv_bits and
the byte-weighted effective bits, and scripts/calibration/headmix_check_bytes.py fails when a run exceeds the cap

    python -m pytest tests/test_headmix_bytes.py -v

CPU only: the tiny random Qwen2.5-VL of tests/test_quant_kv.py (2 layers, 2 KV heads, head_dim 64).
"""

import copy
import json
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

from vkv.quant_kv import HeadMixKVCache, QuantKVLayer, effective_kv_bits  # noqa: E402
from test_headmix import TEST_TMP, write_rotation_dir  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

CHECK = os.path.join(ROOT, "scripts", "calibration", "headmix_check_bytes.py")
# QuantKVLayer tensors that are not KV storage: the layer's OSCAR rotations (model constants, also uncounted in the
# uniform OSCAR runs), selection bookkeeping of the last compression, and in a mixed layer the group's KV head ids
# (constant head map, 8 B per head; bounded below)
NOT_KV = {"_rot", "last_score_parts", "core_mask", "last_core", "head_ids"}
BLOCK, COMPRESS = 8, 6


def layer_tensor_bytes(layer: QuantKVLayer) -> tuple:
    """(bytes of every tensor attribute of the layer outside NOT_KV, names of the tensor attributes)"""
    total, names = 0, set()
    for name, value in vars(layer).items():
        parts = value if isinstance(value, (tuple, list)) else (value,)
        tensors = [t for t in parts if isinstance(t, torch.Tensor)]
        if not tensors:
            continue
        names.add(name)
        if name not in NOT_KV:
            total += sum(t.numel() * t.element_size() for t in tensors)
    return total, names


class TestSameBytes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval
        cls.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        cls.rot = write_rotation_dir(os.path.join(cls.tmp.name, "rot"), 2, 64)
        cls.inputs, cls.sys_len, cls.T, cls.frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        cls.elem = torch.finfo(cls.model.dtype).bits // 8
        cls.shape = {"num_layers": 2, "num_kv_heads": 2, "head_dim": 64, "fp_bytes": cls.elem}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": BLOCK, "compress_frame_num": COMPRESS, "compression_method": "infinipot-v",
              "adaptive_pooling": True, "kivi_residual": 24, **kw}
        if kv_bits == "mixed" or kw.get("kv_quantizer") == "kivi":
            kw["kivi_group_size"] = 64
        if kv_bits == 2 or kv_bits == "mixed":
            kw["oscar_rotation_dir"] = self.rot
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def _prefill(self, ev):
        return ev._block_wise_prefill_quant(self.inputs, self.inputs["input_ids"], self.sys_len, self.T,
                                            self.frames)[0]

    def fp16_cap(self, frames):
        return (self.sys_len + frames * self.T) * 2 * 2 * 2 * 64 * self.elem

    def test_cap_is_the_fp16_cap_of_the_uniform_runs(self):
        logs = {}
        for name, kv_bits, kw in (("int4", 4, {"kv_quantizer": "kivi"}), ("int2", 2, {"kv_quantizer": "oscar"}),
                                  ("mixed", "mixed", {"head_bits": [[4, 2], [2, 4]]}),
                                  ("mixed_mostly2", "mixed", {"head_bits": [[2, 2], [2, 4]]})):
            ev = self._evaluator(kv_bits, **kw)
            cache = self._prefill(ev)
            logs[name] = ev.last_block_log
            self.assertEqual(cache.fp16_token_bytes, 2 * 2 * 2 * 64 * self.elem)
            for e in ev.last_block_log:
                self.assertEqual(e["budget_pre"], self.fp16_cap(BLOCK))
                self.assertEqual(e["budget_post"], self.fp16_cap(COMPRESS))
                self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
                if e["compressed"]:
                    self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
            self.assertGreater(sum(e["compressed"] for e in ev.last_block_log), 1)
        # The mixed caches fill the same cap as the uniform ones (not a cap scaled by avg bits)
        for name in ("mixed", "mixed_mostly2"):
            self.assertGreater(max(e["bytes_after_insert"] for e in logs[name]), 0.9 * self.fp16_cap(BLOCK))

    def test_every_stored_tensor_counted(self):
        ev = self._evaluator("mixed", head_bits=[[4, 2], [2, 4]])
        cache = self._prefill(ev)
        self.assertIsInstance(cache, HeadMixKVCache)
        total = 0
        for l in range(2):
            for bits, _, layer in cache.head_groups(l):
                counted, names = layer_tensor_bytes(layer)
                self.assertEqual(counted, layer.nbytes())
                self.assertLessEqual(names - NOT_KV, {"fp_k", "fp_v", "k_codes", "k_scale", "k_zero", "v_codes",
                                                      "v_scale", "v_zero", "pos", "k_mean", "k_std", "k_groups"})
                # FP16 part, codes and statistics present (and so counted); OSCAR: key means; KIVI: key group ids
                for name in ("fp_k", "fp_v", "k_codes", "k_scale", "k_zero", "v_codes", "v_scale", "v_zero", "pos"):
                    self.assertIsNotNone(getattr(layer, name), name)
                self.assertIsNotNone(layer.k_mean if bits == 2 else layer.k_groups)
                total += counted
        self.assertEqual(total, cache.nbytes())
        # The uncounted head maps of the mixed layers do not grow with tokens: per KV head, int64 head_ids (1) and
        # device index copies for append (KV + query ids, 1 + 1) and attention (1 + n_rep), i.e. per mixed layer
        # H x 8 B x (4 + n_rep); Qwen2-VL-7B: 28 x 4 x 8 x 11 B = 9.6 KiB at most, next to ~300 MiB of KV
        from vkv.quant_kv import MixedKVLayer
        maps = 0
        for layer in cache.layers:
            if isinstance(layer, MixedKVLayer):
                maps += sum(heads.numel() * 8 for _, heads, _ in layer.groups)
                maps += sum(t.numel() * t.element_size() for idx in layer._index.values() for pair in idx
                            for t in pair)
        self.assertGreater(maps, 0)
        self.assertEqual(maps, len(cache.layers) * 2 * 8 * (4 + 2))  # 2 mixed layers, 2 KV heads, n_rep 2
        st = cache.stats()
        self.assertEqual(st["kv_bytes"], total)
        self.assertEqual(st["kv_bytes_4bit"] + st["kv_bytes_2bit"], total)

    def test_effective_bits(self):
        self.assertEqual(effective_kv_bits(2 * 64 * 2 * 10, 10, 64), 16.0)
        self.assertIsNone(effective_kv_bits(0, 0, 64))
        stats = {}
        for name, bits in (("all4", [[4, 4], [4, 4]]), ("mixed", [[4, 2], [2, 4]]), ("all2", [[2, 2], [2, 2]])):
            cache = self._prefill(self._evaluator("mixed", head_bits=bits))
            st = stats[name] = cache.stats()
            stored = sum(layer.num_fp() + layer.num_quant() for l in range(2) for _, heads, layer in
                         cache.head_groups(l) for _ in heads.tolist())
            self.assertAlmostEqual(st["effective_kv_bits"], 8 * cache.nbytes() / (2 * 64 * stored))
        # Above the code width (statistics, FP16 recent part), below FP16, ordered by bits
        self.assertTrue(2 < stats["all2"]["effective_kv_bits"] < stats["mixed"]["effective_kv_bits"]
                        < stats["all4"]["effective_kv_bits"] < 8 * self.elem)
        self.assertIsNone(stats["all4"]["effective_kv_bits_2bit"])
        self.assertAlmostEqual(stats["mixed"]["effective_kv_bits_4bit"], stats["all4"]["effective_kv_bits_4bit"],
                               delta=1.0)

    def _results(self, d, ev, name):
        """block_process -> one-row results.json (as evaluate_dataset writes) -> path"""
        from vkv.qwen_inference_ovu import save_results, summarize_results
        ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=0,
                                                                             decode=lambda ids, **kw: "A"))
        ev.MAX_GEN_TOKENS = 2
        ev.block_process(self.inputs)
        row = {"task_type": "t", "is_correct": True, "video_path": "/v/a.mp4", "question": "q", "question_id": "1",
               **ev.last_stats}
        out = os.path.join(d, name)
        save_results(summarize_results([row], "mlvu", ev.experiment_config("mlvu")), "mlvu", out)
        return os.path.join(out, "results.json")

    def _check(self, *args):
        return subprocess.run([sys.executable, CHECK, *args, "--num_layers", "2", "--num_kv_heads", "2",
                               "--head_dim", "64", "--fp_bytes", str(self.elem)], capture_output=True, text=True)

    def test_results_and_check_script(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            mixed = self._results(d, self._evaluator("mixed", head_bits=[[4, 2], [2, 4]]), "mixed")
            int4 = self._results(d, self._evaluator(4, kv_quantizer="kivi"), "int4")
            with open(mixed) as f:
                res = json.load(f)
            row, eff = res["results"][0], res["efficiency"]["overall"]
            self.assertEqual(row["kv_budget_before_compress"], self.fp16_cap(BLOCK))
            self.assertEqual(res["experiment_config"]["avg_kv_bits"], 3.0)
            self.assertEqual(len(row["retained_vision_tokens_per_kv_head"]), 2)
            self.assertTrue(eff["kv_budget_ok_all"])
            self.assertLessEqual(eff["max_kv_bytes_over_budget"], 1.0)
            self.assertEqual(eff["retained_vision_tokens_per_kv_head"],
                             [[float(x) for x in r] for r in row["retained_vision_tokens_per_kv_head"]])
            for key in ("effective_kv_bits", "kv_bytes_4bit", "kv_bytes_2bit", "kv_budget_before_compress"):
                self.assertIn(key, eff)
            # Uniform runs: efficiency summary unchanged (no mixed-only keys)
            with open(int4) as f:
                eff4 = json.load(f)["efficiency"]["overall"]
            for key in ("effective_kv_bits", "kv_budget_ok_all", "max_kv_bytes_over_budget",
                        "retained_vision_tokens_per_kv_head"):
                self.assertNotIn(key, eff4)

            res_ok = self._check(mixed, "--baseline", int4)
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
            out = json.loads(res_ok.stdout)
            self.assertEqual((out["checked"], out["compared_with_baseline"], out["violations_total"]), (1, 1, 0))
            self.assertAlmostEqual(out["mean_effective_kv_bits"], row["effective_kv_bits"])

            for change, message in (({"max_kv_bytes_before_compress": self.fp16_cap(BLOCK) + 1}, "> cap"),
                                    ({"kv_bytes": self.fp16_cap(BLOCK) + 1}, "> cap"),
                                    ({"kv_budget_before_compress": self.fp16_cap(BLOCK) + 2}, "!= FP16 cap"),
                                    ({"kv_budget_ok": False}, "kv_budget_ok"),
                                    ({"kv_bytes_2bit": row["kv_bytes_2bit"] + 1}, "kv_bytes_4bit")):
                with self.subTest(change=change):
                    bad = copy.deepcopy(res)
                    bad["results"][0].update(change)
                    path = os.path.join(d, "bad.json")
                    with open(path, "w") as f:
                        json.dump(bad, f)
                    r = self._check(path)
                    self.assertEqual(r.returncode, 1)
                    self.assertIn(message, r.stdout)
            # A baseline with another block size has another cap
            with open(int4) as f:
                base = json.load(f)
            base["experiment_config"]["block_size"] = BLOCK + 1
            base["results"][0].pop("kv_budget_before_compress")  # like an FP16 run: cap from the formula
            path = os.path.join(d, "base.json")
            with open(path, "w") as f:
                json.dump(base, f)
            r = self._check(mixed, "--baseline", path)
            self.assertEqual(r.returncode, 1)
            self.assertIn("baseline cap", r.stdout)
            # Nothing to check (an FP16 run) is a failure, not a pass
            r = self._check(path)
            self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
