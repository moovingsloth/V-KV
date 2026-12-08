"""
Layer-wise mixed precision (--kv_bits mixed --layer_bits / --high_bit_layers, docs/layermix.md): parsing and
validation of layer-bit specs, the configs/layermix/*.json files, the per-layer mapping inside HeadMixKVCache (each
layer's storage has its own bit width: 4-bit layers KIVI g64, 2-bit layers OSCAR, the default used by the layermix
runs), equality with the uniform runs for all-4 (KIVI) / all-2 (OSCAR), the recorded config / accuracy.json fields,
--durations, the CLI, the submit script, and the optional --mixed_2bit_quantizer kivi (not used by layermix runs).

    python -m pytest tests/test_layermix.py -v

CPU only, with the tiny random Qwen2.5-VL of tests/test_quant_kv.py (2 layers, 2 KV heads, head_dim 64).
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.quant_kv import (HEADMIX_QUANTIZER, MIXED_KIVI_QUANTIZER, HeadMixKVCache, QuantizedKVCache,  # noqa: E402
                      layer_bits_from_high_layers,
                      layer_bits_spec_to_tensor, layer_bits_to_head_bits, load_layer_bits, parse_layer_list,
                      validate_layer_bits)
from test_headmix import TEST_TMP, _assert_same_layer, write_rotation_dir  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

CONFIG_DIR = os.path.join(ROOT, "configs", "layermix")
RED = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 22, 24]
BLUE = [0, 12, 13, 15, 16, 17, 18, 19, 20, 21, 23, 25, 26, 27]
RAND = [0, 1, 4, 5, 8, 10, 12, 13, 16, 19, 21, 22, 23, 27]
# 2026-11-19 random 4-layer 2-bit control: sorted(default_rng(0).choice(28, 4, replace=False))
RAND4LO = [7, 13, 16, 21]
# 2026-11-18 front / back conditions: the 4-bit layers of front2 (layers 0-13 at 2 bits) and back2 (layers 14-27)
FRONT2_HIGH = list(range(14, 28))
BACK2_HIGH = list(range(14))
MIXED_CONDS = ("red4_blue2", "blue4_red2", "rand4_seed0", "front2", "back2")


class TestLayerBitsSpec(unittest.TestCase):
    def test_parse_and_validate(self):
        self.assertEqual(parse_layer_list("3, 1,2"), [1, 2, 3])
        self.assertEqual(parse_layer_list([2, 0]), [0, 2])
        for bad in ("1,1", "1,a"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_layer_list(bad)
        self.assertEqual(validate_layer_bits([4, 2, 4], 3).tolist(), [4, 2, 4])
        for bad, msg in (([4, 2], "shape"), ([4, 3, 2], "4 or 2"), ([4.5, 2, 2], "integers"),
                         ([[4, 2, 2]], "shape")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, msg):
                validate_layer_bits(bad, 3)
        self.assertEqual(layer_bits_from_high_layers("0,2", 4).tolist(), [4, 2, 4, 2])
        self.assertEqual(layer_bits_from_high_layers([1], 3, high_bits=2, low_bits=4).tolist(), [4, 2, 4])
        with self.assertRaisesRegex(ValueError, "out of range"):
            layer_bits_from_high_layers([5], 4)

    def test_spec_forms(self):
        self.assertEqual(layer_bits_spec_to_tensor([2, 4], 2).tolist(), [2, 4])
        self.assertEqual(layer_bits_spec_to_tensor({"layer_bits": [2, 4]}, 2).tolist(), [2, 4])
        self.assertEqual(layer_bits_spec_to_tensor({"high_bit_layers": "1"}, 2).tolist(), [2, 4])
        self.assertEqual(layer_bits_spec_to_tensor({"layer_bits": [2, 4], "high_bit_layers": [1]}, 2).tolist(), [2, 4])
        with self.assertRaisesRegex(ValueError, "disagree"):
            layer_bits_spec_to_tensor({"layer_bits": [2, 4], "high_bit_layers": [0]}, 2)
        with self.assertRaisesRegex(ValueError, "needs a 'layer_bits'"):
            layer_bits_spec_to_tensor({"bits": [2, 4]}, 2)
        hb = layer_bits_to_head_bits(torch.tensor([4, 2, 4]), 4)
        self.assertEqual(hb.shape, (3, 4))
        self.assertEqual(hb.tolist(), [[4] * 4, [2] * 4, [4] * 4])

    def test_config_files(self):
        """configs/layermix: the 캡스톤 연구 lists of 2026-11-17, 14 layers at 4 bits, mean 3 bits, red/blue split"""
        expect = {"red4_blue2": RED, "blue4_red2": BLUE, "rand4_seed0": RAND}
        self.assertEqual(sorted(RED + BLUE), list(range(28)))
        for name, high in expect.items():
            with self.subTest(name=name):
                bits = load_layer_bits(os.path.join(CONFIG_DIR, f"{name}.json"), 28)
                self.assertEqual([i for i in range(28) if bits[i] == 4], high)
                self.assertEqual(int((bits == 4).sum()), 14)
                self.assertEqual(float(bits.double().mean()), 3.0)
        import numpy as np
        self.assertEqual(sorted(np.random.default_rng(0).choice(28, 14, replace=False).tolist()), RAND)
        with self.assertRaises(ValueError):
            load_layer_bits(os.path.join(CONFIG_DIR, "red4_blue2.json"), 27)


    def test_four_layer_low_configs(self):
        """long4lo / short4lo / first4lo / last4lo / rand4lo_seed0 (2026-11-18/19): 4 layers 2-bit, 24 layers 4-bit"""
        import numpy as np
        rand4lo = sorted(np.random.default_rng(0).choice(28, 4, replace=False).tolist())
        self.assertEqual(rand4lo, RAND4LO)
        expect = {"long4lo": [4, 5, 6, 7], "short4lo": [15, 16, 18, 27], "first4lo": [0, 1, 2, 3],
                  "last4lo": [24, 25, 26, 27], "rand4lo_seed0": RAND4LO}
        for name, low in expect.items():
            with self.subTest(name=name):
                with open(os.path.join(CONFIG_DIR, f"{name}.json")) as f:
                    raw = json.load(f)
                bits = load_layer_bits(os.path.join(CONFIG_DIR, f"{name}.json"), 28)
                self.assertEqual([i for i in range(28) if bits[i] == 2], low)
                self.assertEqual(raw["low_bit_layers"], low)
                self.assertEqual(int((bits == 4).sum()), 24)
                self.assertAlmostEqual(float(bits.double().mean()), 26 / 7)
                self.assertEqual(raw["avg_bits"], 3.7143)

    def test_front_back_configs(self):
        """front2 / back2: first / last 14 layers at 2 bits, 14 layers at 4 bits, mean 3 bits like the 11/17 conditions"""
        for name, high in (("front2", FRONT2_HIGH), ("back2", BACK2_HIGH)):
            with self.subTest(name=name):
                with open(os.path.join(CONFIG_DIR, f"{name}.json")) as f:
                    raw = json.load(f)
                bits = load_layer_bits(os.path.join(CONFIG_DIR, f"{name}.json"), 28)
                self.assertEqual([i for i in range(28) if bits[i] == 4], high)
                self.assertEqual(raw["high_bit_layers"], high)
                self.assertEqual(raw["avg_bits"], 3.0)
                self.assertEqual(int((bits == 2).sum()), 14)
        front = load_layer_bits(os.path.join(CONFIG_DIR, "front2.json"), 28).tolist()
        back = load_layer_bits(os.path.join(CONFIG_DIR, "back2.json"), 28).tolist()
        self.assertEqual(front, [2] * 14 + [4] * 14)
        self.assertEqual(back, [4] * 14 + [2] * 14)

    def test_same_budget_as_1117_conditions(self):
        """Every mixed condition has the same multiset of layer bits (14 x 4, 14 x 2); each layer's storage depends only
        on its own bit width (all its KV heads share it), so the nominal KV bytes per kept token are identical"""
        from vkv.quant_kv import kivi_token_bytes, quant_token_bytes
        per_bit = {4: kivi_token_bytes(128, 4, 64), 2: quant_token_bytes(128, 2)}
        totals = {}
        for name in MIXED_CONDS:
            bits = load_layer_bits(os.path.join(CONFIG_DIR, f"{name}.json"), 28).tolist()
            self.assertEqual(sorted(bits), [2] * 14 + [4] * 14, name)
            totals[name] = sum(per_bit[b] for b in bits)
        self.assertEqual(len(set(totals.values())), 1, totals)


class TestLayerMixCache(unittest.TestCase):
    def test_per_layer_storage(self):
        """Every layer's storage has its layer's bit width, KIVI for both, no OSCAR rotations needed"""
        layer_bits = torch.tensor([4, 2, 2, 4])
        cache = HeadMixKVCache(4, 2, 64, layer_bits_to_head_bits(layer_bits, 2), sys_len=3, two_bit_quantizer="kivi",
                               kivi_group_size=64)
        for li, b in enumerate(layer_bits.tolist()):
            layer = cache.layers[li]
            self.assertEqual((layer.cache.bits, layer.cache.quantizer), (b, "kivi"))
            self.assertEqual([g[0] for g in cache.head_groups(li)], [b])
        self.assertEqual(sorted(cache.group_caches), [(2, 2), (4, 2)])
        with self.assertRaisesRegex(ValueError, "oscar_rot_k"):
            HeadMixKVCache(2, 2, 64, [[4, 4], [2, 2]], sys_len=3)  # default 2-bit format stays OSCAR
        with self.assertRaisesRegex(ValueError, "mixed_2bit_quantizer"):
            HeadMixKVCache(2, 2, 64, [[4, 4], [2, 2]], sys_len=3, two_bit_quantizer="minmax")


class TestLayerMixEndToEnd(unittest.TestCase):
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
        if kw.get("kv_quantizer") == "oscar" or (kv_bits == "mixed" and kw.get("mixed_2bit_quantizer") != "kivi"):
            kw.setdefault("oscar_rotation_dir", self.rot)
        if kw.get("kv_quantizer") not in ("kivi", None) or kv_bits == 16:
            kw.pop("kivi_group_size")
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def _prefill_and_logits(self, ev, inputs, sys_len, T, frames):
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ids = inputs["input_ids"][:, -4:]
        pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            logits = self.model(ids, past_key_values=cache, position_ids=pos).logits
        return cache, logits

    def test_uniform_layer_bits_match_uniform_runs(self):
        """all-4 layer_bits == --kv_bits 4 --kv_quantizer kivi g64 (baseline 117397); all-2 (default OSCAR) ==
        --kv_bits 2 --kv_quantizer oscar (baseline 117433); and the optional all-2 KIVI == --kv_bits 2 kivi: same
        cache tensors and logits"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        for bits, quantizer, two in ((4, "kivi", "oscar"), (2, "oscar", "oscar"), (2, "kivi", "kivi")):
            with self.subTest(bits=bits, quantizer=quantizer):
                ev_mix = self._evaluator("mixed", layer_bits=[bits, bits], mixed_2bit_quantizer=two)
                ev_ref = self._evaluator(bits, kv_quantizer=quantizer)
                cache_mix, logits_mix = self._prefill_and_logits(ev_mix, inputs, sys_len, T, frames)
                cache_ref, logits_ref = self._prefill_and_logits(ev_ref, inputs, sys_len, T, frames)
                self.assertTrue(torch.equal(logits_mix, logits_ref))
                self.assertEqual(cache_mix.nbytes(), cache_ref.nbytes())
                for a, b in zip(cache_mix.layers, cache_ref.layers):
                    self.assertGreater(b.num_quant(), 0)
                    _assert_same_layer(self, a, b)

    def test_mapping_applied_per_layer(self):
        """Layermix runs (default 2-bit format): [4, 2] stores layer 0 as 4-bit KIVI g64 and layer 1 as 2-bit OSCAR,
        which keeps more tokens in the same bytes; swapping the list swaps the layers"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        caches = {}
        fmt = {4: "kivi", 2: "oscar"}
        for lb in ([4, 2], [2, 4]):
            ev = self._evaluator("mixed", layer_bits=lb)
            cache, logits = self._prefill_and_logits(ev, inputs, sys_len, T, frames)
            self.assertIsInstance(cache, HeadMixKVCache)
            self.assertTrue(bool(torch.isfinite(logits).all()))
            self.assertEqual(ev.head_bits.tolist(), [[lb[0]] * 2, [lb[1]] * 2])
            for li, b in enumerate(lb):
                layer_cache = cache.layers[li].cache
                self.assertEqual((layer_cache.bits, layer_cache.quantizer), (b, fmt[b]))
                if b == 4:
                    self.assertEqual(layer_cache.group_size, 64)
            for e in ev.last_block_log:
                self.assertLessEqual(e["bytes_after_insert"], e["budget_pre"])
                if e["compressed"]:
                    self.assertLessEqual(e["bytes_after_compress"], e["target_bytes"])
            vis = torch.tensor(cache.stats()["retained_vision_tokens_per_kv_head"])
            two, four = lb.index(2), lb.index(4)
            self.assertGreater(vis[two].min().item(), vis[four].max().item())  # INT2 layer keeps more tokens
            caches[tuple(lb)] = vis
        # The INT2 layer keeps the same count in both orders (same per-layer byte share, same format)
        self.assertEqual(caches[(4, 2)][1].tolist(), caches[(2, 4)][0].tolist())

    def test_config_and_metrics(self):
        """layer_bits file: config, accuracy.json fields; efficiency (latency, peak memory, throughput) recorded"""
        import hashlib
        import types

        from vkv.qwen_inference_ovu import save_results, summarize_results
        inputs, _, _, _ = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "lb.json")
            with open(path, "w") as f:
                json.dump({"layer_bits": [2, 4], "high_bit_layers": [1], "note": "x"}, f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ev = self._evaluator("mixed", layer_bits=path)
            self.assertIn("[layermix] layer_bits=[2, 4] high_bit_layers=[1] two_bit_quantizer=oscar", out.getvalue())
            ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
                eos_token_id=0, decode=lambda ids, **kw: "A"))
            ev.MAX_GEN_TOKENS = 2
            ev.block_process(inputs)
            st = ev.last_stats
            self.assertEqual((st["kv_bits"], st["kv_quantizer"]), ("mixed", HEADMIX_QUANTIZER))
            self.assertTrue(st["kv_budget_ok"])
            self.assertEqual((st["n_heads_4bit"], st["n_heads_2bit"], st["avg_kv_bits"]), (2, 2, 3.0))
            # latency / throughput per question; peak GPU memory is added per question on CUDA only
            # (peak_mem_allocated_gib in process_sample), not on this CPU test
            for key in ("prefill_time", "decode_time", "decode_tok_per_s", "kv_bytes"):
                self.assertIn(key, st)
            config = ev.experiment_config("videomme")
            self.assertEqual(config["kv_quantizer"], HEADMIX_QUANTIZER)
            self.assertEqual(config["mixed_2bit_quantizer"], "oscar")
            self.assertEqual((config["kivi_group_size"], config["oscar_rotation_dir"]), (64, self.rot))
            self.assertEqual(config["layer_bits"], [2, 4])
            self.assertEqual(config["high_bit_layers"], [1])
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual((config["layer_bits_path"], config["layer_bits_sha256"]), (os.path.abspath(path), sha))
            ev.duration_filter = ["long"]
            config = ev.experiment_config("videomme")
            row = {"task_type": "t", "is_correct": True, "duration": "long", **st}
            save_results(summarize_results([row], "videomme", dict(config)), "videomme", d)
            with open(os.path.join(d, "accuracy.json")) as f:
                acc = json.load(f)
            self.assertEqual(acc["durations"], ["long"])
            self.assertEqual(acc["long"], 1.0)
            self.assertNotIn("short", acc)
            self.assertNotIn("medium", acc)
            self.assertEqual(acc["high_bit_layers"], [1])
            self.assertEqual(acc["mixed_2bit_quantizer"], "oscar")
            with open(os.path.join(d, "results.json")) as f:
                res = json.load(f)
            self.assertEqual(res["efficiency"]["long"]["num_samples"], 1)
            self.assertIn("decode_tok_per_s_total", res["efficiency"]["long"])

    def test_head_bits_configs_unchanged(self):
        """head-wise runs (default OSCAR 2-bit) record no layermix keys"""
        config = self._evaluator(4, kv_quantizer="kivi").experiment_config("mlvu")
        for key in ("layer_bits", "mixed_2bit_quantizer", "durations", "high_bit_layers"):
            self.assertNotIn(key, config)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "oscar_rotation_dir"):
            self._evaluator("mixed", layer_bits=[4, 2], oscar_rotation_dir=None)  # 2-bit default is OSCAR
        self._evaluator("mixed", layer_bits=[4, 4], oscar_rotation_dir=None)  # all 4-bit: no rotations needed
        with self.assertRaisesRegex(ValueError, "exclusive"):
            self._evaluator("mixed", layer_bits=[4, 2], head_bits=[[4, 4], [2, 2]], mixed_2bit_quantizer="kivi")
        with self.assertRaisesRegex(ValueError, "layer_bits needs kv_bits mixed"):
            self._evaluator(4, kv_quantizer="kivi", layer_bits=[4, 4])
        with self.assertRaisesRegex(ValueError, "mixed_2bit_quantizer needs kv_bits mixed"):
            self._evaluator(4, kv_quantizer="kivi", mixed_2bit_quantizer="kivi")
        with self.assertRaisesRegex(ValueError, "shape"):
            self._evaluator("mixed", layer_bits=[4, 2, 2], mixed_2bit_quantizer="kivi")
        with self.assertRaisesRegex(ValueError, "set by kv_bits mixed"):
            self._evaluator(4, kv_quantizer=MIXED_KIVI_QUANTIZER)

    def test_cli(self):
        from vkv.qwen_inference_ovu import build_parser, resolve_kv_args
        parser = build_parser()

        def parse(*extra, dataset="videomme"):
            return resolve_kv_args(parser, parser.parse_args(["--dataset", dataset, *extra]))

        args = parse("--kv_bits", "mixed", "--high_bit_layers", "5,1", "--mixed_2bit_quantizer", "kivi",
                     "--durations", "long,short")
        self.assertEqual(args.layer_bits, {"high_bit_layers": [1, 5], "high_bits": 4, "low_bits": 2})
        self.assertEqual((args.kv_quantizer, args.durations), (MIXED_KIVI_QUANTIZER, ["short", "long"]))
        args = parse("--kv_bits", "mixed", "--layer_bits", "x.json", "--mixed_2bit_quantizer", "kivi")
        self.assertEqual((args.layer_bits, args.kv_quantizer), ("x.json", MIXED_KIVI_QUANTIZER))
        for bad in (["--kv_bits", "mixed", "--layer_bits", "x.json", "--head_bits", "y.json"],
                    ["--kv_bits", "4", "--layer_bits", "x.json"],
                    ["--kv_bits", "4", "--mixed_2bit_quantizer", "kivi"],
                    ["--kv_bits", "mixed", "--high_bit_layers", "1,1"],
                    ["--kv_bits", "mixed", "--layer_bits", "x.json", "--kv_quantizer", "kivi"],
                    ["--durations", "longest"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(*bad)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse("--durations", "long", dataset="mlvu")


class TestUniformKiviTwoBitStorage(unittest.TestCase):
    def test_kivi_two_bit_cache_exists(self):
        """QuantizedKVCache supports 2-bit KIVI (the 2-bit layers' format)"""
        cache = QuantizedKVCache(1, 2, 64, 2, 3, quantizer="kivi", kivi_group_size=64)
        self.assertEqual((cache.bits, cache.quantizer), (2, "kivi"))


class TestLayerMixScripts(unittest.TestCase):
    def test_shard_table_covers_split(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
        from layermix_shards import shard_table
        data = [{"video": f"v{v}", "duration": d, "question_id": f"{v}-{q}"}
                for v, d in enumerate(["long"] * 10 + ["short"] * 6) for q in range(3)]
        rows = shard_table(data, [("long", 4), ("short", 2)])
        self.assertEqual([r["questions"] for r in rows if r["split"] == "long"], [9, 9, 6, 6])
        self.assertEqual(sum(r["questions"] for r in rows if r["split"] == "short"), 18)
        self.assertEqual(rows[0]["first_question_id"], "0-0")

    def test_submit_script_uses_oscar_for_2bit(self):
        """scripts/eval/submit_layermix_eval.sh: mixed and all2 conditions store 2-bit layers in OSCAR, never KIVI 2-bit"""
        with open(os.path.join(ROOT, "scripts", "eval", "submit_layermix_eval.sh")) as f:
            text = f.read()
        self.assertNotIn("--mixed_2bit_quantizer", text.split("set -euo pipefail", 1)[1])
        self.assertNotIn("--kv_bits 2 --kv_quantizer kivi", text)
        self.assertIn('all2) echo "--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR"', text)
        self.assertIn("--kv_bits mixed --layer_bits $WT/configs/layermix/$1.json --kivi_group_size 64 "
                      "--oscar_rotation_dir $ROT_DIR", text)
        # jobs of another commit (held d7dcf11 jobs) are not taken as "already queued"
        # (67eab54: sampled repeats append -s<seed>; empty for greedy runs)
        self.assertIn('name="lmix-${EXPECTED_SHA}-${cond}-${sname}-${i}of${n}${seed_name}"', text)

    def test_submit_script_smoke_mode(self):
        """SMOKE=1: shard 0 of the first split, --max_samples, separate _smoke tag / -smoke job name"""
        with open(os.path.join(ROOT, "scripts", "eval", "submit_layermix_eval.sh")) as f:
            text = f.read()
        self.assertIn('smoke_args=(--max_samples "$SMOKE_SAMPLES")', text)
        self.assertIn('((smoke)) && tag="${tag}_smoke"', text)
        self.assertIn('((smoke)) && name="lmix-${EXPECTED_SHA}-${cond}-${sname}-smoke"', text)
        self.assertIn('((smoke)) && idx=0', text)
        self.assertIn('${smoke_args[@]+"${smoke_args[@]}"}', text)

    def test_submit_script_mlvu(self):
        """DATASET=mlvu (2026-11-19): whole MLVU set, no --durations, MLVU_SHARDS shards, _mlvu_ tag / -mlvu- job name,
        no calibration-video exclusion (2,174 questions); the default stays Video-MME with --durations"""
        with open(os.path.join(ROOT, "scripts", "eval", "submit_layermix_eval.sh")) as f:
            text = f.read()
        body = text.split("set -euo pipefail", 1)[1]
        self.assertIn('DATASET="${DATASET:-videomme}"', body)
        self.assertIn('MLVU_SHARDS="${MLVU_SHARDS:-8}"', body)
        self.assertIn("mlvu) SPLITS=all ;;", body)
        self.assertIn('split_args() { [[ "$DATASET" == mlvu ]] || echo "--durations $1"; }', body)
        self.assertIn('split_tag() { if [[ "$DATASET" == mlvu ]]; then echo mlvu; else echo "vmme$1"; fi; }', body)
        self.assertIn('DATASET="$DATASET" METHOD=infinipot-v', body)
        self.assertNotIn("DATASET=videomme METHOD", body)
        self.assertNotIn("--exclude_calibration_videos", body)

    @unittest.skipUnless(os.path.isdir("/data/dlehddnjs245"), "seraph only (OSCAR rotations, git worktree)")
    def test_submit_script_mlvu_dry_run(self):
        """DRY_RUN=1 DATASET=mlvu on a clean checkout: MLVU_SHARDS jobs per condition, --dataset mlvu commands
        without --durations; skipped when the checkout has modified tracked files (the script refuses them)"""
        import subprocess
        if subprocess.run(["git", "status", "--porcelain", "-uno"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip():
            self.skipTest("modified tracked files")
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True).stdout.strip()
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as out:
            env = dict(os.environ, WT=ROOT, EXPECTED_SHA=sha, DRY_RUN="1", DATASET="mlvu", MLVU_SHARDS="3",
                       CONDS="long4lo long16lo", OUTPUT_DIR=out)
            r = subprocess.run(["bash", "scripts/eval/submit_layermix_eval.sh"], cwd=ROOT, env=env, capture_output=True,
                               text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        cmds = [line for line in r.stdout.splitlines() if line.startswith("(lmix-")]
        self.assertEqual(len(cmds), 6)
        for c in cmds:
            self.assertIn("DATASET=mlvu", c)
            self.assertIn("TOTAL_SHARDS=3", c)
            self.assertNotIn("--durations", c)
        self.assertTrue(any(f"layermix_long4lo_mlvu_6k_pool_{sha}" in c for c in cmds))
        self.assertTrue(any(f"headmatch_long16lo_mlvu_6k_pool_{sha}" in c and "--head_bits" in c for c in cmds))
        self.assertTrue(any(c.startswith(f"(lmix-{sha}-long4lo-mlvu-2of3)") for c in cmds))

    def test_summary_rows(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
        from layermix_summary import rows_of
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "results.json")
            rs = [{"duration": "long", "is_correct": i % 2 == 0, "inference_time": 2.0, "prefill_time": 1.5,
                   "peak_mem_allocated_gib": 10.0 + i, "peak_mem_reserved_gib": 12.0, "decode_timed_tokens": 4,
                   "decode_time_s": 0.5} for i in range(4)] + [{"duration": "short", "is_correct": True}]
            with open(path, "w") as f:
                json.dump({"results": rs, "experiment_config": {"kv_quantizer": "kivi-mixed",
                                                                "high_bit_layers": [1]}}, f)
            (row,) = rows_of(path, "c", ["long"])
            self.assertEqual((row["n"], row["accuracy"], row["latency_s"], row["peak_alloc_gib"]), (4, 0.5, 2.0, 13.0))
            self.assertEqual((row["decode_tok_per_s"], row["questions_per_gpu_hour"]), (8.0, 1800.0))


if __name__ == "__main__":
    unittest.main()
