"""
Tests for the --profile_eff instrumentation (profile_eff.py) and the --profile_videos_per_duration subset

Runs on CPU (memory and CUDA-kernel parts are skipped there).
"""

import json
import os
import sys
import tempfile
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant_kv  # noqa: E402
from quant_kv import KV_BYTE_GROUPS, QuantizedKVCache  # noqa: E402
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

    def _run(self, kv_bits, out_dir=None):
        inputs, sys_len, T, frames = tiny_inputs(frames=24)
        ev = self._evaluator(kv_bits)
        if out_dir is None:
            return ev.block_process(inputs), None
        prof = ev.enable_profiling(out_dir, torch_videos=1, flops_samples=1, meta={"setting": f"kv{kv_bits}",
                                                                                   "kv_bits": kv_bits})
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
        return response, result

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

    def test_summarize_script(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
        import summarize_profile_eff
        with tempfile.TemporaryDirectory() as out:
            self._run(4, out)
            text = summarize_profile_eff.markdown(summarize_profile_eff.summarize_records(
                summarize_profile_eff.load([out])))
        self.assertIn("| kv4 |", text)
        self.assertIn("## FLOPs", text)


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
