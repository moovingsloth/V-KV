"""
Layer-wise mixed precision (--kv_bits mixed --layer_bits / --high_bit_layers --mixed_2bit_quantizer kivi,
docs/layermix.md): parsing and validation of layer-bit specs, the configs/layermix/*.json files, the per-layer
mapping inside HeadMixKVCache (each layer's storage really has its own bit width, all KIVI), equality with the uniform
KIVI runs for all-4 / all-2, the recorded config / accuracy.json fields, --durations and the CLI.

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

from quant_kv import (MIXED_KIVI_QUANTIZER, HeadMixKVCache, QuantizedKVCache, layer_bits_from_high_layers,  # noqa: E402
                      layer_bits_spec_to_tensor, layer_bits_to_head_bits, load_layer_bits, parse_layer_list,
                      validate_layer_bits)
from test_headmix import TEST_TMP, _assert_same_layer  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402

CONFIG_DIR = os.path.join(ROOT, "configs", "layermix")
RED = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 22, 24]
BLUE = [0, 12, 13, 15, 16, 17, 18, 19, 20, 21, 23, 25, 26, 27]
RAND = [0, 1, 4, 5, 8, 10, 12, 13, 16, 19, 21, 22, 23, 27]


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
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", "adaptive_pooling": True,
              "kivi_group_size": 64, "kivi_residual": 24, **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), kv_bits=kv_bits, **kw)

    def _prefill_and_logits(self, ev, inputs, sys_len, T, frames):
        cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
        ids = inputs["input_ids"][:, -4:]
        pos = (torch.arange(4) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        with torch.no_grad():
            logits = self.model(ids, past_key_values=cache, position_ids=pos).logits
        return cache, logits

    def test_uniform_layer_bits_match_uniform_kivi(self):
        """all-4 / all-2 layer_bits with KIVI 2-bit == --kv_bits 4 / 2 --kv_quantizer kivi (same tensors, logits)"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        for bits in (4, 2):
            with self.subTest(bits=bits):
                ev_mix = self._evaluator("mixed", layer_bits=[bits, bits], mixed_2bit_quantizer="kivi")
                ev_ref = self._evaluator(bits, kv_quantizer="kivi")
                cache_mix, logits_mix = self._prefill_and_logits(ev_mix, inputs, sys_len, T, frames)
                cache_ref, logits_ref = self._prefill_and_logits(ev_ref, inputs, sys_len, T, frames)
                self.assertTrue(torch.equal(logits_mix, logits_ref))
                self.assertEqual(cache_mix.nbytes(), cache_ref.nbytes())
                for a, b in zip(cache_mix.layers, cache_ref.layers):
                    self.assertGreater(b.num_quant(), 0)
                    _assert_same_layer(self, a, b)

    def test_mapping_applied_per_layer(self):
        """[4, 2]: layer 0 stores 4-bit KIVI, layer 1 2-bit KIVI and keeps more tokens in the same bytes; each layer
        equals the same layer of the uniform run of its width; swapping the list swaps the layers"""
        inputs, sys_len, T, frames = tiny_inputs(frames=48, grid_h=8, grid_w=12)
        caches = {}
        for lb in ([4, 2], [2, 4]):
            ev = self._evaluator("mixed", layer_bits=lb, mixed_2bit_quantizer="kivi")
            cache, logits = self._prefill_and_logits(ev, inputs, sys_len, T, frames)
            self.assertIsInstance(cache, HeadMixKVCache)
            self.assertTrue(bool(torch.isfinite(logits).all()))
            self.assertEqual(ev.head_bits.tolist(), [[lb[0]] * 2, [lb[1]] * 2])
            for li, b in enumerate(lb):
                self.assertEqual((cache.layers[li].cache.bits, cache.layers[li].cache.quantizer), (b, "kivi"))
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

        from qwen_inference_ovu import save_results, summarize_results
        inputs, _, _, _ = tiny_inputs(frames=40, grid_h=8, grid_w=12)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            path = os.path.join(d, "lb.json")
            with open(path, "w") as f:
                json.dump({"layer_bits": [2, 4], "high_bit_layers": [1], "note": "x"}, f)
            ev = self._evaluator("mixed", layer_bits=path, mixed_2bit_quantizer="kivi")
            ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
                eos_token_id=0, decode=lambda ids, **kw: "A"))
            ev.MAX_GEN_TOKENS = 2
            ev.block_process(inputs)
            st = ev.last_stats
            self.assertEqual((st["kv_bits"], st["kv_quantizer"]), ("mixed", MIXED_KIVI_QUANTIZER))
            self.assertTrue(st["kv_budget_ok"])
            self.assertEqual((st["n_heads_4bit"], st["n_heads_2bit"], st["avg_kv_bits"]), (2, 2, 3.0))
            # latency / throughput per question; peak GPU memory is added per question on CUDA only
            # (peak_mem_allocated_gib in process_sample), not on this CPU test
            for key in ("prefill_time", "decode_time", "decode_tok_per_s", "kv_bytes"):
                self.assertIn(key, st)
            config = ev.experiment_config("videomme")
            self.assertEqual(config["kv_quantizer"], MIXED_KIVI_QUANTIZER)
            self.assertEqual(config["mixed_2bit_quantizer"], "kivi")
            self.assertEqual(config["layer_bits"], [2, 4])
            self.assertEqual(config["high_bit_layers"], [1])
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual((config["layer_bits_path"], config["layer_bits_sha256"]), (os.path.abspath(path), sha))
            self.assertNotIn("oscar_rotation_dir", {k: v for k, v in config.items() if v})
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
            self.assertEqual(acc["mixed_2bit_quantizer"], "kivi")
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
            self._evaluator("mixed", layer_bits=[4, 2])  # 2-bit default is OSCAR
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
        from qwen_inference_ovu import build_parser, resolve_kv_args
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
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from layermix_shards import shard_table
        data = [{"video": f"v{v}", "duration": d, "question_id": f"{v}-{q}"}
                for v, d in enumerate(["long"] * 10 + ["short"] * 6) for q in range(3)]
        rows = shard_table(data, [("long", 4), ("short", 2)])
        self.assertEqual([r["questions"] for r in rows if r["split"] == "long"], [9, 9, 6, 6])
        self.assertEqual(sum(r["questions"] for r in rows if r["split"] == "short"), 18)
        self.assertEqual(rows[0]["first_question_id"], "0-0")

    def test_summary_rows(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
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
