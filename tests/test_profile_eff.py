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
import unittest.mock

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


class TestKiviAndKeptRegions(unittest.TestCase):
    """KIVI caches and KeptKVQuantizer under the profiling hooks: same results, regions and byte groups"""

    def tearDown(self):
        quant_kv.PROFILER = None

    def _kivi_run(self, profiler):
        quant_kv.PROFILER = profiler
        cache = QuantizedKVCache(num_layers=2, num_kv_heads=2, head_dim=64, bits=4, sys_len=3, use_flash=False,
                                 quantizer="kivi", kivi_residual=12, k_tile=16)
        _fill(cache, 3 + 20 * 6)
        cache.compress(cache.nbytes() // 2, token_per_frame=6, recent_frames=1)
        _fill(cache, 10 * 6, seed=1)
        cache.compress(cache.nbytes() // 2, token_per_frame=6, recent_frames=1)
        g = torch.Generator().manual_seed(2)
        out = cache.layers[0].attend(torch.randn(1, 4, 5, 64, generator=g), 0.125)
        quant_kv.PROFILER = None
        return cache, out

    def test_kivi_cache(self):
        reference, ref_out = self._kivi_run(None)
        profiler = _RecordingProfiler()
        cache, out = self._kivi_run(profiler)
        self.assertTrue(torch.equal(out, ref_out))
        for layer, ref in zip(cache.layers, reference.layers):
            for t, r in zip(layer._tensors(), ref._tensors()):
                self.assertTrue((t is None and r is None) or torch.equal(t, r))
        self.assertEqual(set(profiler.regions), {"score", "quantize", "gather", "dequant"})
        self.assertEqual(profiler.regions.count("quantize"), 2 * 2)  # one per layer and compression
        for layer in cache.layers:
            # The live key group ids (int32) are stored too: counted in "pos", so the groups add up to nbytes()
            b = layer.nbytes_breakdown()
            self.assertEqual(sum(b.values()), layer.nbytes())
            self.assertGreater(layer.k_groups.numel(), 0)
            self.assertEqual(b["pos"], cache.num_kv_heads * layer.num_quant() * 4 + layer.k_groups.numel() * 4)
        self.assertEqual(sum(cache.nbytes_breakdown().values()), cache.nbytes())

    def test_kept_kv_quantize_region(self):
        from kvcache_utils import process_kv_cache
        sys_len, T, H, D = 3, 6, 2, 64
        g = torch.Generator().manual_seed(11)
        n = sys_len + 8 * T
        keys, values = torch.randn(1, H, n, D, generator=g), torch.randn(1, H, n, D, generator=g)
        model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[0])),
                                      config=types.SimpleNamespace())
        runs = []
        for profiler in (None, _RecordingProfiler()):
            layer = types.SimpleNamespace(keys=keys.clone(), values=values.clone())
            past = types.SimpleNamespace(layers=[layer], get_seq_length=lambda layer=layer: layer.keys.shape[2])
            quant_kv.PROFILER = profiler
            process_kv_cache(past, model, sys_len, 0, T, 6, method="infinipot-v", tar_ratio=0.5, query_ratio=0.25,
                             quantizer=quant_kv.KeptKVQuantizer(1, 4))
            quant_kv.PROFILER = None
            runs.append((layer, profiler))
        (ref, _), (layer, profiler) = runs
        self.assertTrue(torch.equal(layer.keys, ref.keys))
        self.assertTrue(torch.equal(layer.values, ref.values))
        # score, gather of the kept tokens, KeptKVQuantizer.apply, concatenation with the system tokens
        self.assertEqual(profiler.regions, ["score", "gather", "quantize", "gather"])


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
                # Fused attention off: the flag is recorded, its settings are not, and no call took the fused path
                for rec in (p, lines[0]):
                    self.assertIs(rec["fused_kv_attn"], False)
                    self.assertNotIn("fused_max_q", rec)
                    self.assertNotIn("fused_startup_s", rec)
                self.assertEqual(p["fused_calls"], 0)
                self.assertEqual(p["attn_calls"]["fused"], 0)
                self.assertEqual(sum(ph["attn_calls"]["fused"] for ph in p["phases"].values()), 0)
                if kv_bits == 4:
                    self.assertGreater(p["phases"]["decode"]["attn_calls"]["dequant"], 0)
                else:  # DynamicCache: QuantKVLayer.attend never runs
                    self.assertEqual(sum(p["attn_calls"].values()), 0)
                with open(os.path.join(out, "profile_eff_summary.json")) as fh:
                    summary = json.load(fh)["settings"][f"kv{kv_bits}"]
                self.assertIs(summary["fused_kv_attn"], False)
                self.assertIsNone(summary["fused_max_q"])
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


def tiny_qwen25vl_head128():
    """tiny_qwen25vl with head_dim 128 (the fused kernel's): 2 query heads, 1 KV head"""
    from test_quant_kv import IMAGE_TOKEN, VIDEO_TOKEN, VISION_END, VISION_START, VOCAB
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=VOCAB, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                         rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]}),
        vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, window_size=112,
                           fullatt_block_indexes=[1], in_channels=3),
        vision_start_token_id=VISION_START, vision_end_token_id=VISION_END,
        video_token_id=VIDEO_TOKEN, image_token_id=IMAGE_TOKEN,
    )
    torch.manual_seed(0)
    return Qwen2_5_VLForConditionalGeneration._from_config(config, attn_implementation="sdpa").eval()


def fake_fused_kv():
    """
    Stand-in for fused_kv (its kernel needs CUDA): attend() counts its calls and returns exact attention over the
    dequantized stored tokens and the FP16 part (bottom-right causal), without going through QuantKVLayer.attend
    """
    mod = types.ModuleType("fused_kv")
    mod.calls = 0
    mod.load_extension = lambda verbose=False: None
    mod.aux_bytes = lambda layer: 0

    def attend(layer, query, scaling):
        mod.calls += 1
        k_q, v_q = layer.dequant_range(0, layer.num_quant(), query.dtype)
        k, v = torch.cat([k_q, layer.fp_k], dim=2), torch.cat([v_q, layer.fp_v], dim=2)
        out, _ = _attention_math(query.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), True, scaling)
        return out.to(query.dtype)

    mod.attend = attend
    return mod


class TestFusedProfile(unittest.TestCase):
    """
    --profile_eff with --fused on CPU (fused_kv replaced by fake_fused_kv): the timed path is the fused one, only the
    FLOP-counted forwards leave it, and the fused settings / call counts reach the record, the profile and the summary
    """

    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl_head128()
        cls.Eval = OfflineVideoEval
        cls.num_layers = len(cls.model.model.language_model.layers)

    def setUp(self):
        self.fake = fake_fused_kv()
        patch = unittest.mock.patch.dict(sys.modules, {"fused_kv": self.fake})
        patch.start()
        self.addCleanup(patch.stop)

    def _evaluator(self, fused_max_q=512):
        tokenizer = types.SimpleNamespace(eos_token_id=-1, decode=lambda ids, **kw: " ".join(map(str, ids.tolist())))
        # The extension load is followed by torch.cuda.synchronize(); nothing to wait for on CPU
        with unittest.mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None):
            ev = self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model,
                           processor=types.SimpleNamespace(tokenizer=tokenizer), kv_bits=4, block_size=8,
                           compress_frame_num=6, compression_method="infinipot-v", fused_kv_attn=True,
                           fused_max_q=fused_max_q)
        ev.MAX_GEN_TOKENS = 3
        return ev

    def _questions(self, ev, out, n):
        """n profiled questions on the same video: the first counts FLOPs and runs torch.profiler, the rest are timed"""
        inputs, *_ = tiny_inputs(frames=24)
        prof = ev.enable_profiling(out, torch_videos=1, flops_samples=1, meta={"setting": "int4_fused", "kv_bits": 4})
        responses, results = [], []
        try:
            for _ in range(n):
                prof.begin_sample({"video": "/v/x.mp4"})
                responses.append(ev.block_process(inputs))
                result = {"video_name": "x", "question": "q", "is_correct": True, **ev.last_stats}
                prof.end_sample(result)
                results.append(result)
            prof.write_summary()
        finally:
            prof.close()
        self.assertFalse(quant_kv.FORCE_MATH_ATTENTION)
        return responses, results

    def test_timed_questions_use_the_fused_path(self):
        L = self.num_layers
        reference = self._evaluator().block_process(tiny_inputs(frames=24)[0])
        reference_calls = self.fake.calls
        self.assertGreater(reference_calls, 0)
        with tempfile.TemporaryDirectory() as out:
            ev = self._evaluator()
            responses, (counted, timed) = self._questions(ev, out, 2)
            with open(os.path.join(out, "profile_eff.jsonl")) as fh:
                records = [json.loads(line) for line in fh]
            with open(os.path.join(out, "profile_eff_summary.json")) as fh:
                summary = json.load(fh)
        # Profiling a timed question changes nothing: same answer, same fused calls as without the profiler
        self.assertEqual(responses[1], reference)
        p_counted, p_timed = counted["profile"], timed["profile"]
        self.assertTrue(p_counted["perturbed"])
        self.assertFalse(p_timed["perturbed"])
        self.assertEqual(p_timed["fused_calls"], reference_calls)
        self.assertEqual(self.fake.calls, 2 * reference_calls + p_counted["fused_calls"])

        # Timed question: decode (question prefill + 2 generated tokens) only through the fused kernel; the short
        # LM blocks after the first compression (48 queries <= fused_max_q) too
        decode = p_timed["phases"]["decode"]["attn_calls"]
        self.assertEqual(decode, {"fused": 3 * L, "dequant": 0, "fp16": 0})
        self.assertEqual(p_timed["attn_calls"]["dequant"], 0)
        self.assertGreater(p_timed["phases"]["lm_block"]["attn_calls"]["fused"], 0)
        # FLOP-counted question: every LM block and decode step 1 leave the fused path (math, counted) and only those
        decode = p_counted["phases"]["decode"]["attn_calls"]
        self.assertEqual(decode, {"fused": 2 * L, "dequant": L, "fp16": 0})
        self.assertEqual(p_counted["phases"]["lm_block"]["attn_calls"]["fused"], 0)
        self.assertEqual(p_counted["flops"]["decode"]["q_len"], 1)
        f = p_counted["flops"]["decode"]
        self.assertGreater(f["measured"], f["analytic_linear"])  # the INT attention matmuls are counted
        self.assertEqual(sum(ph["attn_calls"]["fused"] for ph in p_timed["phases"].values()), p_timed["fused_calls"])

        # Fused settings in result["profile"], every profile_eff.jsonl line and the summary
        for rec in (p_counted, p_timed, *records, summary, summary["meta"], summary["settings"]["int4_fused"]):
            self.assertIs(rec["fused_kv_attn"], True)
            self.assertEqual(rec["fused_max_q"], 512)
            self.assertIsInstance(rec["fused_startup_s"], float)
            self.assertEqual(rec["fused_startup_s"], ev.fused_startup_time)
        for rec, result in zip(records, (counted, timed)):
            self.assertEqual(rec["profile"]["fused_calls"], result["profile"]["fused_calls"])
        row = summary["settings"]["int4_fused"]
        self.assertEqual(row["fused_calls"], (p_counted["fused_calls"] + p_timed["fused_calls"]) / 2)
        self.assertEqual(row["timed_n"], 1)
        self.assertEqual(row["decode_fused_calls"], 3 * L)
        self.assertEqual(row["decode_dequant_calls"], 0)

    def test_fused_max_q(self):
        """LM blocks longer than fused_max_q keep the dequantize path; the decode stays fused"""
        L = self.num_layers
        with tempfile.TemporaryDirectory() as out:
            _, (_, timed) = self._questions(self._evaluator(fused_max_q=16), out, 2)
            _, (_, timed_512) = self._questions(self._evaluator(), out, 2)
        p, blocks_512 = timed["profile"], timed_512["profile"]["phases"]["lm_block"]["attn_calls"]
        self.assertEqual(p["fused_max_q"], 16)
        # Full 48-query blocks leave the fused path (a short final block may still fit in 16 queries)
        blocks = p["phases"]["lm_block"]["attn_calls"]
        self.assertGreater(blocks["dequant"], 0)
        self.assertEqual(blocks_512["dequant"], 0)
        self.assertEqual(blocks["fused"] + blocks["dequant"], blocks_512["fused"])
        self.assertEqual(p["phases"]["decode"]["attn_calls"], {"fused": 3 * L, "dequant": 0, "fp16": 0})

    def test_summarize_script(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        import summarize_profile_eff
        summarize_records = summarize_profile_eff.summarize_records
        with tempfile.TemporaryDirectory() as out:
            self._questions(self._evaluator(), out, 2)
            records = summarize_profile_eff.load([out])
        text = summarize_profile_eff.markdown(summarize_records(records))
        self.assertIn("## Fused INT KV attention", text)
        self.assertRegex(text, r"\| int4_fused \| 4 \| on \|")  # memory table: kv bits, fused
        self.assertRegex(text, r"\| int4_fused \| on \| 512 \|")
        # A setting whose records differ is flagged
        records.append({**records[0], "fused_kv_attn": False})
        self.assertEqual(summarize_records(records)["int4_fused"]["fused_kv_attn"], "mixed")


class TestProfileSbatchFused(unittest.TestCase):
    """scripts/profile_eff.sbatch sets up the fused kernel's toolchain exactly as eval_ovu_slurm.sbatch"""

    @staticmethod
    def _read(name):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", name)) as f:
            return f.read()

    @staticmethod
    def _fused_block(text):
        start = text.index("for arg in \"$@\"; do")
        return text[start:text.index("\ndone\n", start) + len("\ndone\n")]

    def test_sources_fused_env_with_fused_args(self):
        prof, ev = self._read("profile_eff.sbatch"), self._read("eval_ovu_slurm.sbatch")
        block = self._fused_block(prof)
        self.assertEqual(block, self._fused_block(ev))
        self.assertIn('"$arg" == --fused || "$arg" == --fused_kv_attn', block)
        self.assertIn("source scripts/fused_env.sh", block)
        self.assertIn('FUSED_EXT_DIR="${FUSED_EXT_DIR:-/data/dlehddnjs245/cache/kivi-build/ext-$(basename "$PWD")}"',
                      block)
        self.assertIn("/data/dlehddnjs245/*) ;;", block)
        # After env.sh and the PYTHON_BIN override (exported, which fused_env.sh keeps), before the run
        self.assertLess(prof.index("source env.sh"), prof.index(block))
        self.assertIn('export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"', prof)
        self.assertLess(prof.index("export PYTHON_BIN="), prof.index(block))
        self.assertLess(prof.index(block), prof.index("qwen_inference_ovu.py \\"))

    def test_fused_block_runs(self):
        """The block, run with stand-in env scripts: fused_env.sh is sourced only with --fused / --fused_kv_attn"""
        import subprocess
        block = self._fused_block(self._read("profile_eff.sbatch"))
        tmp_root = os.environ.get("TMPDIR")
        with tempfile.TemporaryDirectory(dir=tmp_root) as d:
            os.makedirs(os.path.join(d, "scripts"))
            with open(os.path.join(d, "scripts", "fused_env.sh"), "w") as f:
                f.write('echo "SOURCED $FUSED_EXT_DIR"\nCUDA_HOME=stub\n')
            for args, sourced in ((["--kv_bits", "4"], False), (["--kv_bits", "4", "--fused"], True),
                                  (["--fused_kv_attn"], True), (["--fused_max_q", "64"], False)):
                env = {k: v for k, v in os.environ.items() if k != "FUSED_EXT_DIR"}
                out = subprocess.run(["bash", "-c", "set -euo pipefail\n" + block, "sbatch", *args], cwd=d,
                                     env=env, capture_output=True, text=True, check=False)
                self.assertEqual(out.returncode, 0, out.stderr)
                expected = f"SOURCED /data/dlehddnjs245/cache/kivi-build/ext-{os.path.basename(d)}"
                self.assertEqual(expected in out.stdout, sourced, (args, out.stdout))
            env = {**os.environ, "FUSED_EXT_DIR": "/elsewhere/ext"}
            out = subprocess.run(["bash", "-c", "set -euo pipefail\n" + block, "sbatch", "--fused"], cwd=d, env=env,
                                 capture_output=True, text=True, check=False)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("must be under /data/dlehddnjs245", out.stderr)
            self.assertNotIn("SOURCED", out.stdout)


if __name__ == "__main__":
    unittest.main()
