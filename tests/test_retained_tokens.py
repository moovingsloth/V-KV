"""
Tests for --dump_retained_tokens, the results.json provenance and scripts/analysis/retained_token_summary.py

    python -m unittest tests/test_retained_tokens.py -v

- vision_token_grid: (frame, row, col) from the M-RoPE ids of get_rope_index match the token order.
- FP16 path: the tracked positions are those of the cached tokens (layer-0 keys equal those of a full prefill at the
  same positions) and tracking leaves the cache unchanged.
- INT4 / INT2 path: FP16 + quantized positions are disjoint, in the vision range and add up to the cache's counts.
- The npz holds every key and the summary script reads it; gini / entropy on known inputs.
CPU only.
"""

import csv
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "analysis"))

from vkv.qwen_inference_ovu import retained_dump_layers, vision_token_grid, filter_by_question_list  # noqa: E402
from retained_token_summary import gini, normalized_entropy, summarize_run  # noqa: E402
from test_quant_kv import tiny_inputs, tiny_qwen25vl  # noqa: E402


class TestHelpers(unittest.TestCase):
    def test_layers(self):
        self.assertEqual(retained_dump_layers(28), [0, 14, 27])
        self.assertEqual(retained_dump_layers(2), [0, 1])

    def test_gini_entropy(self):
        self.assertAlmostEqual(gini([3, 3, 3]), 0.0)
        self.assertAlmostEqual(gini([0, 0, 0, 4]), 0.75)
        self.assertEqual(gini([0, 0]), 0.0)
        self.assertAlmostEqual(normalized_entropy([1, 1, 1, 1]), 1.0)
        self.assertAlmostEqual(normalized_entropy([5, 0, 0, 0]), 0.0)
        self.assertTrue(np.isnan(normalized_entropy([0, 0])))

    def test_question_list(self):
        data = [{"question_id": "001-1"}, {"question_id": "001-2"}]
        kept, missing = filter_by_question_list(data, ["001-2", "999-1"])
        self.assertEqual(kept, [data[1]])
        self.assertEqual(missing, ["999-1"])


class TestRetainedTokens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.Eval = OfflineVideoEval

    def _evaluator(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=object(), **kw)

    def _fp16_prefill(self, ev, inputs, sys_len, T, frames):
        from transformers import DynamicCache
        return ev._block_wise_prefill(inputs, inputs["input_ids"], DynamicCache(), sys_len, 5, T, frames * T, frames)

    def test_vision_token_grid(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=6, grid_h=4, grid_w=6)
        pos, _ = self.model.model.get_rope_index(inputs["input_ids"], video_grid_thw=inputs["video_grid_thw"])
        frame, row, col = vision_token_grid(pos[:, 0, sys_len:sys_len + frames * T], T)
        v = torch.arange(frames * T)
        self.assertTrue(torch.equal(frame, v // T))
        self.assertTrue(torch.equal(row, (v % T) // 3))
        self.assertTrue(torch.equal(col, v % 3))
        with self.assertRaises(RuntimeError):
            vision_token_grid(pos[:, 0, sys_len:sys_len + frames * T].flip(1), T)

    def test_fp16_positions(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=30)
        ev = self._evaluator(dump_retained_tokens=True)
        past, pos_full = self._fp16_prefill(ev, inputs, sys_len, T, frames)
        snapshot = ev.retained_snapshot
        self.assertEqual(sorted(snapshot), [0, 1])
        # Tracking does not change the cache
        ref, _ = self._fp16_prefill(self._evaluator(), inputs, sys_len, T, frames)
        for a, b in zip(past.layers, ref.layers):
            self.assertTrue(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values))
        # Layer-0 keys depend on the token and its position only: they equal a full prefill's at the tracked positions
        full, _ = self._fp16_prefill(self._evaluator(compression_method="none", block_size=frames,
                                                     compress_frame_num=0), inputs, sys_len, T, frames)
        pos, quant = snapshot[0]
        self.assertIsNone(quant)
        self.assertEqual(pos.shape, (2, past.layers[0].keys.shape[2] - sys_len))
        self.assertLess(pos.shape[1], frames * T)  # tokens were evicted
        for h in range(pos.shape[0]):
            torch.testing.assert_close(past.layers[0].keys[0, h, sys_len:], full.layers[0].keys[0, h, pos[h]],
                                       rtol=1e-4, atol=1e-4)
        # Heads keep different tokens
        self.assertFalse(torch.equal(pos[0], pos[1]))

        out = ev._retained_tokens(snapshot, pos_full, sys_len, T, frames)
        self.assertEqual((out["grid_h"], out["grid_w"]), (2, 3))
        for h in range(2):
            v = pos[h] - sys_len
            np.testing.assert_array_equal(out[f"L0_H{h}_fp_frame"], (v // T).numpy())
            np.testing.assert_array_equal(out[f"L0_H{h}_fp_row"], ((v % T) // 3).numpy())
            np.testing.assert_array_equal(out[f"L0_H{h}_fp_col"], (v % 3).numpy())
            self.assertEqual(len(out[f"L1_H{h}_quant_frame"]), 0)

    def test_int_positions(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=40)
        for bits, kw in ((4, {"kv_quantizer": "kivi", "kivi_residual": 6, "kivi_group_size": 8}), (2, {"kv_quantizer": "minmax"})):
            ev = self._evaluator(kv_bits=bits, dump_retained_tokens=True, **kw)
            cache, pos_full = ev._block_wise_prefill_quant(inputs, inputs["input_ids"], sys_len, T, frames)
            snapshot = ev.quant_retained_snapshot(cache)
            out = ev._retained_tokens(snapshot, pos_full, sys_len, T, frames)
            for l in (0, 1):
                layer = cache.layers[l]
                for h in range(cache.num_kv_heads):
                    k = f"L{l}_H{h}"
                    self.assertEqual(len(out[f"{k}_fp_frame"]), layer.num_fp() - sys_len)
                    self.assertEqual(len(out[f"{k}_quant_frame"]), layer.num_quant())
                    tok = [np.concatenate([out[f"{k}_fp_{n}"], out[f"{k}_quant_{n}"]]).astype(int)
                           for n in ("frame", "row", "col")]
                    flat = tok[0] * T + tok[1] * 3 + tok[2]
                    self.assertEqual(len(np.unique(flat)), len(flat))  # FP16 and INT tokens are disjoint
                    self.assertTrue((tok[0] >= 0).all() and (tok[0] < frames).all())
                    self.assertTrue((tok[1] < 2).all() and (tok[2] < 3).all())
                    np.testing.assert_array_equal(np.sort(flat[len(out[f"{k}_fp_frame"]):]),
                                                  np.sort(layer.pos[0, h].long().numpy() - sys_len))
            self.assertGreater(cache.layers[0].num_quant(), 0)

    def test_dump_and_summary(self):
        inputs, sys_len, T, frames = tiny_inputs(frames=30)
        ev = self._evaluator(dump_retained_tokens=True)
        _, pos_full = self._fp16_prefill(ev, inputs, sys_len, T, frames)
        ev.last_retained = ev._retained_tokens(ev.retained_snapshot, pos_full, sys_len, T, frames)
        with tempfile.TemporaryDirectory() as run_dir:
            item = {"question_id": "001-2", "video_name": "vid", "questions": "q", "duration": "short"}
            result = {"is_correct": True, "frame_count": frames, "token_per_frame": T, "duration": "short"}
            ev._dump_retained(run_dir, item, result)
            with np.load(os.path.join(run_dir, "retained_tokens", "001-2.npz")) as f:
                d = dict(f)
            self.assertEqual(str(d["question_id"]), "001-2")
            self.assertTrue(bool(d["correct"]))
            self.assertEqual(d["L1_H0_fp_frame"].dtype, np.int16)
            with open(summarize_run(run_dir, per_head=False)) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["layer"] for r in rows], ["0", "1"])
            n = sum(len(d[f"L0_H{h}_fp_frame"]) for h in range(2)) / 2
            self.assertAlmostEqual(float(rows[0]["retained_count"]), n)
            self.assertAlmostEqual(float(rows[0]["frame_kept_mean"]), n / frames)
            self.assertLessEqual(float(rows[0]["temporal_coverage"]), 1.0)
            with open(summarize_run(run_dir, per_head=True)) as f:
                self.assertEqual(len(list(csv.DictReader(f))), 4)

    def test_retained_path(self):
        a = {"question_id": None, "video_name": "v", "video": "/x/v.mp4", "questions": "q", "choices": ["A", "B"]}
        b = dict(a, choices=["A", "C"])  # MLVU repeats question text with other candidates
        self.assertNotEqual(self.Eval.retained_path("o", a), self.Eval.retained_path("o", b))
        self.assertEqual(self.Eval.retained_path("o", dict(a, question_id="001-1")),
                         os.path.join("o", "retained_tokens", "001-1.npz"))

    def test_resume_needs_dumps(self):
        import json
        ev = self._evaluator(dump_retained_tokens=True)
        with tempfile.TemporaryDirectory() as out:
            run = ev.output_path(out, "tag")
            os.makedirs(run)
            row = {"question_id": "001-1", "video_name": "v", "video_path": "/x/v.mp4", "question": "q",
                   "choices": None, "block_processing": True, "task_type": "t", "is_correct": True,
                   "duration": "short"}
            with open(os.path.join(run, "partial.jsonl"), "w") as f:
                f.write(json.dumps(row) + "\n")
            with self.assertRaises(SystemExit):
                ev.evaluate_dataset([], "videomme", out, "tag")
            os.makedirs(os.path.join(run, "retained_tokens"))
            open(os.path.join(run, "retained_tokens", "001-1.npz"), "w").close()
            final = ev.evaluate_dataset([], "videomme", out, "tag", provenance={"git_commit": "x"})
            self.assertEqual(final["provenance"], {"git_commit": "x"})

    def test_invalid(self):
        with self.assertRaises(NotImplementedError):
            self._evaluator(dump_retained_tokens=True, kept_kv_bits=4)
        with self.assertRaises(NotImplementedError):
            self._evaluator(dump_retained_tokens=True, fake_quant_bits=4)


if __name__ == "__main__":
    unittest.main()
