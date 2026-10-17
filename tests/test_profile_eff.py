"""
Tests for the --profile_eff instrumentation (profile_eff.py) and the --profile_videos_per_duration subset

Runs on CPU (memory and CUDA-kernel parts are skipped there).
"""

import contextlib
import json
import os
import sys
import tempfile
import types
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant_kv  # noqa: E402
from quant_kv import KV_BYTE_GROUPS, QuantizedKVCache, _attention_math  # noqa: E402
from test_quant_kv import _fill, tiny_inputs, tiny_qwen25vl  # noqa: E402


class TestSubset(unittest.TestCase):
    def test_first_videos_per_duration(self):
        from qwen_inference_ovu import select_videos_per_duration, shard_by_video
        data = []
        for duration, ids in (("short", ["003", "001", "002"]), ("medium", ["302", "301"]), ("long", ["601"])):
            for vid in ids:
                for q in range(3):
                    data.append({"video": f"/v/{duration}{vid}.mp4", "video_name": f"yt{vid}", "video_id": vid,
                                 "duration": duration, "questions": f"q{q}"})
        sel = select_videos_per_duration(data, 2)
        self.assertEqual(sorted({(d["duration"], d["video_id"]) for d in sel}),
                         [("long", "601"), ("medium", "301"), ("medium", "302"), ("short", "001"), ("short", "002")])
        self.assertEqual(len(sel), 5 * 3)  # every question of a kept video
        self.assertEqual(sel, [d for d in data if d in sel])  # dataset order kept
        # Without video_id (other datasets) the video name orders the videos
        no_id = [{k: v for k, v in d.items() if k != "video_id"} for d in data]
        self.assertEqual({d["video_name"] for d in select_videos_per_duration(no_id, 1)}, {"yt001", "yt301", "yt601"})
        # Applied before sharding: shards split the kept videos
        shards = [shard_by_video(sel, 2, i) for i in range(2)]
        self.assertEqual(sum(len(s) for s in shards), len(sel))


class TestKVBreakdown(unittest.TestCase):
    def test_breakdown_sums_to_nbytes(self):
        for bits in (4, 2):
            cache = QuantizedKVCache(num_layers=2, num_kv_heads=2, head_dim=128, bits=bits, sys_len=3,
                                     use_flash=False)
            _fill(cache, 3 + 6 * 10)
            per_layer = cache.layers[0].nbytes_breakdown()
            self.assertEqual(per_layer["codes"], 0)  # nothing quantized yet
            self.assertEqual(sum(per_layer.values()), cache.layers[0].nbytes())
            cache.compress(cache.nbytes() // 2, token_per_frame=10, recent_frames=1)
            _fill(cache, 20, seed=1)
            cache.compress(cache.nbytes() // 2, token_per_frame=10, recent_frames=1)
            for layer in cache.layers:
                b = layer.nbytes_breakdown()
                self.assertEqual(tuple(b), KV_BYTE_GROUPS)
                self.assertEqual(sum(b.values()), layer.nbytes())
                self.assertTrue(all(b[g] > 0 for g in KV_BYTE_GROUPS), b)
                n, H = layer.num_quant(), cache.num_kv_heads
                self.assertEqual(b["codes"], 2 * H * n * 128 * bits // 8)
                self.assertEqual(b["pos"], H * n * 4)
            self.assertEqual(sum(cache.nbytes_breakdown().values()), cache.nbytes())


class _RecordingProfiler:
    """Stand-in for EffProfiler in quant_kv.PROFILER: records the profiled regions, measures nothing"""

    def __init__(self):
        self.regions = []

    def region_begin(self, name, timed):
        self.regions.append(name)
        return name

    def region_end(self, region):
        pass

    def attend_scope(self, layer):
        return contextlib.nullcontext()


def _random_rotations(num_layers, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(num_layers, head_dim, head_dim, generator=g, dtype=torch.float64))
    return q.float()


class TestOscarAndFakeQuantRegions(unittest.TestCase):
    """OSCAR caches and FakeQuantEviction under the profiling hooks: same results, regions and byte groups"""

    def tearDown(self):
        quant_kv.PROFILER = None

    def _oscar_run(self, profiler):
        quant_kv.PROFILER = profiler
        cache = QuantizedKVCache(num_layers=2, num_kv_heads=2, head_dim=64, bits=2, sys_len=3, use_flash=False,
                                 quantizer="oscar", oscar_rot_k=_random_rotations(2, 64),
                                 oscar_rot_v=_random_rotations(2, 64, 1), k_tile=16)
        _fill(cache, 3 + 6 * 10)
        cache.compress(cache.nbytes() // 2, token_per_frame=10, recent_frames=1)
        _fill(cache, 20, seed=1)
        cache.compress(cache.nbytes() // 2, token_per_frame=10, recent_frames=1)
        g = torch.Generator().manual_seed(2)
        out = cache.layers[0].attend(torch.randn(1, 4, 5, 64, generator=g), 0.125)
        quant_kv.PROFILER = None
        return cache, out

    def test_oscar_cache(self):
        reference, ref_out = self._oscar_run(None)
        profiler = _RecordingProfiler()
        cache, out = self._oscar_run(profiler)
        self.assertTrue(torch.equal(out, ref_out))
        for layer, ref in zip(cache.layers, reference.layers):
            for t, r in zip(layer._tensors(), ref._tensors()):
                self.assertTrue((t is None and r is None) or torch.equal(t, r))
        self.assertEqual(set(profiler.regions), {"score", "quantize", "gather", "dequant"})
        # Key centering: one fixing of the key mean per layer, then one quantization per layer and compression
        self.assertEqual(profiler.regions.count("quantize"), 2 + 2 * 2)
        for layer in cache.layers:
            b = layer.nbytes_breakdown()
            self.assertEqual(sum(b.values()), layer.nbytes())
            self.assertEqual(b["stats"], layer.k_mean.numel() * layer.k_mean.element_size())  # k_mean, no k_std
            n, H = layer.num_quant(), cache.num_kv_heads
            self.assertEqual(b["codes"], 2 * H * n * 64 * 2 // 8)
            self.assertEqual(b["scale_zero"], 4 * H * n * 4)  # K and V scale + zero, one fp32 group per row
        self.assertEqual(sum(cache.nbytes_breakdown().values()), cache.nbytes())

    def _fake_quant_run(self, quantizer, profiler):
        from kvcache_utils import process_kv_cache
        sys_len, T, H, D = 3, 6, 2, 64
        g = torch.Generator().manual_seed(11)
        n = sys_len + 8 * T
        layer = types.SimpleNamespace(keys=torch.randn(1, H, n, D, generator=g),
                                      values=torch.randn(1, H, n, D, generator=g))
        past = types.SimpleNamespace(layers=[layer], get_seq_length=lambda: layer.keys.shape[2])
        model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[0])),
                                      config=types.SimpleNamespace())
        kw = {}
        if quantizer == "oscar":
            kw = dict(oscar_rot_k=_random_rotations(1, D), oscar_rot_v=_random_rotations(1, D, 1))
        codec = QuantizedKVCache(1, H, D, 2, sys_len=sys_len, use_flash=False, fp_elem_bytes=4, quantizer=quantizer,
                                 **kw)
        fq = quant_kv.FakeQuantEviction(codec, recent_frames=2)
        quant_kv.PROFILER = profiler
        past, kept = process_kv_cache(past, model, sys_len, 0, T, 6, method="infinipot-v", tar_ratio=0.5,
                                      query_ratio=0.25)
        fq.apply(past, kept, 8 * T, T)
        quant_kv.PROFILER = None
        return layer, fq

    def test_fake_quant_under_quantize(self):
        for quantizer in ("minmax", "oscar"):
            ref, ref_fq = self._fake_quant_run(quantizer, None)
            profiler = _RecordingProfiler()
            layer, fq = self._fake_quant_run(quantizer, profiler)
            self.assertTrue(torch.equal(layer.keys, ref.keys))
            self.assertTrue(torch.equal(layer.values, ref.values))
            self.assertTrue(torch.equal(fq.done[0], ref_fq.done[0]))
            self.assertTrue(fq.done[0].any())
            # process_kv_cache: score + gather; FakeQuantEviction: quantize (its roundtrip dequant included)
            self.assertEqual(profiler.regions, ["score", "gather", "quantize"])


def _counted(fn):
    """(fn(), FLOPs FlopCounterMode counts in it)"""
    counter = FlopCounterMode(display=False)
    with counter:
        out = fn()
    return out, counter.get_total_flops()


class TestFlopsQChunk(unittest.TestCase):
    """
    --profile_flops_q_chunk: the math attention of the FLOP count splits its queries without changing the output or
    the counted FLOPs, on the FP16 path and the INT4 / INT2 (minmax, OSCAR) caches. More keys than queries, as with a
    cached prefix.
    """

    def tearDown(self):
        quant_kv.FORCE_MATH_ATTENTION, quant_kv.MATH_Q_CHUNK = False, None

    def test_attention_math(self):
        g = torch.Generator().manual_seed(0)
        q = torch.randn(1, 40, 4, 16, generator=g)
        k, v = torch.randn(1, 75, 2, 16, generator=g), torch.randn(1, 75, 2, 16, generator=g)
        for causal in (True, False):
            (ref, ref_lse), ref_flops = _counted(lambda: _attention_math(q, k, v, causal, 0.25))
            self.assertGreater(ref_flops, 0)
            for chunk in (1024, 7, 1):
                (out, lse), flops = _counted(lambda: _attention_math(q, k, v, causal, 0.25, chunk))
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)
                self.assertEqual(flops, ref_flops, (causal, chunk))
        # Causal masks per chunk: the last 40 of 75 positions, the first query sees keys 0..35
        out, _ = _attention_math(q[:, :1], k[:, :36], v[:, :36], False, 0.25)
        torch.testing.assert_close(_attention_math(q, k, v, True, 0.25, 7)[0][:, :1], out, atol=1e-5, rtol=1e-5)

    def test_fp16_path(self):
        from profile_eff import _math_attention
        g = torch.Generator().manual_seed(1)
        query = torch.randn(1, 4, 40, 16, generator=g)
        key, value = torch.randn(1, 2, 75, 16, generator=g), torch.randn(1, 2, 75, 16, generator=g)
        full, _ = _attention_math(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), True, 0.25)
        for chunk in (1024, 16):
            ref, ref_flops = _counted(lambda: _math_attention(query, key, value, 0.25, chunk=chunk))
            torch.testing.assert_close(ref, full, atol=1e-5, rtol=1e-5)
            for q_chunk in (1024, 7):
                out, flops = _counted(lambda: _math_attention(query, key, value, 0.25, chunk=chunk, q_chunk=q_chunk))
                torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
                self.assertEqual(flops, ref_flops, (chunk, q_chunk))

    def _int_cache(self, quantizer, bits, compress):
        kw = {}
        if quantizer == "oscar":
            kw = dict(oscar_rot_k=_random_rotations(1, 64), oscar_rot_v=_random_rotations(1, 64, 1))
        cache = QuantizedKVCache(num_layers=1, num_kv_heads=2, head_dim=64, bits=bits, sys_len=3, q_chunk=16,
                                 k_tile=8, use_flash=False, fp_elem_bytes=4, quantizer=quantizer, **kw)
        _fill(cache, 3 + 10 * 4)
        if compress:
            cache.compress(cache.nbytes() // 2, token_per_frame=4, recent_frames=2)
            self.assertGreater(cache.layers[0].num_quant(), 0)
        g = torch.Generator().manual_seed(2)
        cache.update(torch.randn(1, 2, 40, 64, generator=g), torch.randn(1, 2, 40, 64, generator=g), 0)
        return cache, torch.randn(1, 4, 40, 64, generator=g)

    def test_int_paths(self):
        for quantizer, bits in (("minmax", 4), ("minmax", 2), ("oscar", 2)):
            # Before the first compression (FP16 part only, one unchunked call) and after it (FP16 + quantized tiles)
            for compress in (False, True):
                cache, query = self._int_cache(quantizer, bits, compress)  # the layer only holds a weakref to it
                layer = cache.layers[0]
                quant_kv.FORCE_MATH_ATTENTION = True
                ref, ref_flops = _counted(lambda: layer.attend(query, 0.125))
                for chunk in (1024, 7):
                    quant_kv.MATH_Q_CHUNK = chunk
                    out, flops = _counted(lambda: layer.attend(query, 0.125))
                    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
                    self.assertEqual(flops, ref_flops, (quantizer, bits, compress, chunk))
                quant_kv.FORCE_MATH_ATTENTION, quant_kv.MATH_Q_CHUNK = False, None


class TestProfilerEndToEnd(unittest.TestCase):
    """Profile one question through each cache on CPU with the tiny random model"""

    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, kv_bits):
        tokenizer = types.SimpleNamespace(eos_token_id=-1, decode=lambda ids, **kw: " ".join(map(str, ids.tolist())))
        ev = self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=types.SimpleNamespace(tokenizer=tokenizer),
                       kv_bits=kv_bits, block_size=8, compress_frame_num=6, compression_method="infinipot-v")
        ev.MAX_GEN_TOKENS = 3
        return ev

    def _run(self, kv_bits, out_dir=None, flops_q_chunk=1024):
        inputs, sys_len, T, frames = tiny_inputs(frames=24)
        ev = self._evaluator(kv_bits)
        if out_dir is None:
            return ev.block_process(inputs), None
        prof = ev.enable_profiling(out_dir, torch_videos=1, flops_samples=1, meta={"setting": f"kv{kv_bits}",
                                                                                   "kv_bits": kv_bits},
                                   flops_q_chunk=flops_q_chunk)
        try:
            prof.begin_sample({"video": "/v/x.mp4"})
            response = ev.block_process(inputs)
            result = {"video_name": "x", "question": "q", "is_correct": True, **ev.last_stats}
            prof.end_sample(result)
            prof.write_summary()
        finally:
            prof.close()
        self.assertIsNone(quant_kv.PROFILER)
        self.assertFalse(quant_kv.FORCE_MATH_ATTENTION)
        self.assertIsNone(quant_kv.MATH_Q_CHUNK)
        return response, result

    def test_flops_q_chunk(self):
        """Same FLOPs with 3-query math-attention chunks; the chunk and the git state go into every record"""
        for kv_bits in (16, 4):
            flops, metas = {}, {}
            for chunk in (1024, 3):
                with tempfile.TemporaryDirectory() as out:
                    _, result = self._run(kv_bits, out, flops_q_chunk=chunk)
                    with open(os.path.join(out, "profile_eff.jsonl")) as fh:
                        record = json.loads(fh.readline())
                    with open(os.path.join(out, "profile_eff_summary.json")) as fh:
                        summary = json.load(fh)
                flops[chunk] = result["profile"]["flops"]
                for meta in (record, summary["meta"]):
                    self.assertEqual(meta["profile_flops_q_chunk"], chunk)
                    self.assertRegex(meta["git_commit"], r"^[0-9a-f]{40}$")
                    self.assertIsInstance(meta["git_dirty"], bool)
            for kind in ("block", "decode"):
                self.assertGreater(flops[3][kind]["q_len"], 3 if kind == "block" else 0)
                self.assertEqual(flops[3][kind]["measured"], flops[1024][kind]["measured"], (kv_bits, kind))
                self.assertEqual(flops[3][kind]["measured_by_op"], flops[1024][kind]["measured_by_op"])

    def test_profile_record(self):
        for kv_bits in (16, 4):
            with tempfile.TemporaryDirectory() as out:
                reference, _ = self._run(kv_bits)
                response, result = self._run(kv_bits, out)
                # On CPU attention already runs on the math path, so profiling must not change anything
                self.assertEqual(response, reference)
                p = result["profile"]
                self.assertEqual(set(p["phases"]), {"vision", "lm_block", "compress", "decode"})
                self.assertGreater(p["num_compressions"], 0)
                self.assertGreater(p["time_s"]["score"], 0)
                self.assertGreater(p["time_s"]["gather"], 0)
                if kv_bits == 4:
                    self.assertGreater(p["time_s"]["quantize"], 0)
                    self.assertEqual(set(p["kv_breakdown_bytes"]), set(KV_BYTE_GROUPS))
                    self.assertEqual(sum(p["kv_breakdown_bytes"].values()), result["kv_bytes"])
                else:
                    self.assertEqual(sum(p["kv_breakdown_bytes"].values()), result["kv_bytes"])
                for kind in ("block", "decode"):
                    f = p["flops"][kind]
                    # Linear layers dominate the tiny model; the math attention is a full rectangle at most
                    self.assertGreater(f["measured"], f["analytic_linear"])
                    self.assertLessEqual(f["measured"], f["analytic"] * 1.01)
                self.assertEqual(p["flops"]["decode"]["q_len"], 1)
                self.assertTrue(p["perturbed"])
                self.assertTrue(os.path.exists(p["torch_profile"]["table"]))
                with open(os.path.join(out, "profile_eff.jsonl")) as fh:
                    lines = [json.loads(line) for line in fh]
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0]["setting"], f"kv{kv_bits}")
                with open(os.path.join(out, "profile_eff_summary.json")) as fh:
                    summary = json.load(fh)["settings"][f"kv{kv_bits}"]
                self.assertEqual(summary["n"], 1)
                self.assertEqual(summary["block_flops_n"], 1)
                self.assertEqual(summary["compression_count"], p["num_compressions"])
                self.assertEqual(summary["block_count"], p["phases"]["lm_block"]["count"])
                self.assertEqual(summary["tokens_per_head"], p["tokens_per_head"])
                self.assertEqual(summary["flops_basis"], "analytic_full_rectangle")

    def test_flops_all_blocks(self):
        """A FLOPs sample counts every prefill LM block: the block entry sums per_block, analytic per block"""
        lm = self.model.model.language_model
        text_config = getattr(self.model.config, "text_config", self.model.config)
        linear = sum(m.weight.numel() for m in lm.layers.modules() if isinstance(m, torch.nn.Linear))
        heads, layers = text_config.num_attention_heads, text_config.num_hidden_layers
        head_dim = text_config.hidden_size // heads
        for kv_bits in (16, 4):
            with tempfile.TemporaryDirectory() as out:
                _, result = self._run(kv_bits, out)
                with open(os.path.join(out, "profile_eff_summary.json")) as fh:
                    summary = json.load(fh)["settings"][f"kv{kv_bits}"]
            p = result["profile"]
            f, blocks = p["flops"]["block"], p["flops"]["block"]["per_block"]
            self.assertGreater(len(blocks), 1)
            self.assertEqual(f["num_blocks"], len(blocks))
            self.assertEqual(f["num_blocks"], p["phases"]["lm_block"]["count"])
            for key in ("measured", "analytic", "q_len"):
                self.assertEqual(f[key], sum(b[key] for b in blocks), (kv_bits, key))
            self.assertEqual(f["k_len"], blocks[-1]["k_len"])
            self.assertEqual(blocks[0]["k_len"], blocks[0]["q_len"])  # empty cache before the first block
            self.assertEqual(sum(f["measured_by_op"].values()), f["measured"])
            self.assertEqual(f["analytic_linear"] + f["analytic_attention"], f["analytic"])
            self.assertEqual(f["analytic"], sum(2 * linear * b["q_len"]
                                                + 4 * b["q_len"] * b["k_len"] * head_dim * heads * layers
                                                for b in blocks))
            self.assertEqual(p["flops"]["decode"]["q_len"], 1)
            self.assertEqual(p["tokens_per_head"], result["retained_tokens_per_head"])
            self.assertEqual(summary["block_flops_num_blocks"], f["num_blocks"])
            self.assertEqual(summary["block_flops_analytic"], f["analytic"])
            self.assertEqual(summary["block_flops_measured"], f["measured"])
            self.assertEqual(summary["compression_count"], p["num_compressions"])
            self.assertEqual(summary["block_count"], p["phases"]["lm_block"]["count"])
            self.assertEqual(summary["tokens_per_head"], p["tokens_per_head"])
            self.assertEqual(summary["flops_basis"], "analytic_full_rectangle")

    def test_summarize_script(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        import summarize_profile_eff
        with tempfile.TemporaryDirectory() as out:
            self._run(4, out)
            text = summarize_profile_eff.markdown(summarize_profile_eff.summarize_records(
                summarize_profile_eff.load([out])))
        self.assertIn("| kv4 |", text)
        self.assertIn("## FLOPs", text)


class TestAnalyticQwen2VL7B(unittest.TestCase):
    def test_12k_short_video_fp16(self):
        """The analytic FLOPs of Qwen2-VL-7B (built on the meta device) for one 23103-token block: 515.76T"""
        from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
        from profile_eff import EffProfiler
        hidden, inter, layers, q_heads, kv_heads, head_dim = 3584, 18944, 28, 28, 4, 128
        config = Qwen2VLConfig(text_config=dict(hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                                                num_attention_heads=q_heads, num_key_value_heads=kv_heads,
                                                vocab_size=152064))
        with torch.device("meta"):
            model = Qwen2VLForConditionalGeneration(config)
        # Weights of q / k / v / o and gate / up / down (biases are not counted)
        linear = layers * (2 * hidden * q_heads * head_dim + 2 * hidden * kv_heads * head_dim + 3 * hidden * inter)
        with tempfile.TemporaryDirectory() as out:
            prof = EffProfiler(model, out, flops_samples=1)
        self.assertEqual(prof.lm_linear_params, linear)
        self.assertEqual((prof.num_layers, prof.num_heads, prof.head_dim), (layers, q_heads, head_dim))
        prof.sample = {"count_flops": True, "flops": {}}
        with prof.flops("block", True, types.SimpleNamespace(get_seq_length=lambda: 23103), 23103):
            pass
        f = prof.sample["flops"]["block"]
        self.assertEqual(round(f["analytic_linear"] / 1e12, 2), 301.51)
        self.assertEqual(round(f["analytic_attention"] / 1e12, 2), 214.25)
        self.assertEqual(round(f["analytic"] / 1e12, 2), 515.76)
        self.assertEqual(f["num_blocks"], 1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA memory statistics")
class TestProfilerMemoryCUDA(unittest.TestCase):
    def test_kernel_buckets_and_memory(self):
        from qwen_inference_ovu import OfflineVideoEval
        model = tiny_qwen25vl().cuda()
        ev = OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=model, processor=None, kv_bits=4, block_size=8,
                              compress_frame_num=6, compression_method="infinipot-v")
        ev.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(eos_token_id=-1, decode=lambda *a, **k: ""))
        ev.MAX_GEN_TOKENS = 3
        inputs, *_ = tiny_inputs(frames=24)
        inputs = {k: v.cuda() for k, v in inputs.items()}
        with tempfile.TemporaryDirectory() as out:
            prof = ev.enable_profiling(out, torch_videos=1, flops_samples=1)
            try:
                prof.begin_sample({"video": "x"})
                ev.block_process(inputs)
                result = {"video_name": "x", **ev.last_stats}
                prof.end_sample(result)
            finally:
                prof.close()
        p = result["profile"]
        self.assertGreater(p["kv_bytes"], 0)
        self.assertGreaterEqual(p["peak_bytes"], p["weights_bytes"] + p["kv_bytes"])
        self.assertIsNotNone(p["transient_bytes"])
        shares = p["torch_profile"]["shares"]
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=6)
        self.assertGreater(shares["dequant"] + shares["quantize"], 0)


if __name__ == "__main__":
    unittest.main()


class TestLegacyBlockFlops(unittest.TestCase):
    def test_legacy_single_block_records_excluded(self):
        """Single-block FLOPs records (no num_blocks) are counted apart, not averaged with whole-prefill ones"""
        from profile_eff import summarize_records

        def rec(block):
            return {"setting": "s", "is_correct": True, "profile": {
                "time_s": {}, "phases": {"lm_block": {"count": 2}}, "num_compressions": 1, "tokens_per_head": 10,
                "flops": {"block": block}}}
        legacy = {"measured": 1.0, "analytic": 1.0}
        new = {"measured": 4.0, "analytic": 5.0, "num_blocks": 2}
        row = summarize_records([rec(legacy)])["s"]
        self.assertEqual(row["block_flops_legacy_single_block_n"], 1)
        self.assertEqual(row["block_flops_n"], 0)
        self.assertIsNone(row["block_flops_analytic"])
        row = summarize_records([rec(legacy), rec(new)])["s"]
        self.assertEqual(row["block_flops_legacy_single_block_n"], 1)
        self.assertEqual(row["block_flops_n"], 1)
        self.assertEqual(row["block_flops_analytic"], 5.0)
        self.assertEqual(row["block_flops_num_blocks"], 2)
        self.assertEqual(row["block_count"], 2)

