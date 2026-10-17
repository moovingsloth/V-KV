"""CPU efficiency records through tiny-model inference and the evaluator's JSON writers.

    python -m unittest tests.test_efficiency -v
"""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from transformers.feature_extraction_utils import BatchFeature

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_inference_ovu as ovu
from test_kept_kv_real import TEST_TMP, write_rotations
from test_quant_kv import tiny_inputs, tiny_qwen25vl


class TestEfficiency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_qwen25vl()
        cls.rotations = tempfile.TemporaryDirectory(dir=TEST_TMP)
        write_rotations(cls.rotations.name, len(cls.model.model.language_model.layers), 64)

    @classmethod
    def tearDownClass(cls):
        cls.rotations.cleanup()

    def _evaluator(self, **kw):
        options = dict(block_size=8, compress_frame_num=6, compression_method="infinipot-v",
                       kivi_residual=48, kivi_group_size=64)
        options.update(kw)
        if options.get("kv_quantizer") != "kivi":
            options.pop("kivi_group_size")
        if options.get("kv_quantizer") == "oscar":
            options["oscar_rotation_dir"] = self.rotations.name
        processor = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(eos_token_id=-1, decode=lambda *args, **kwargs: "A"),
            batch_decode=lambda *args, **kwargs: ["A"],
        )
        ev = ovu.OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=processor, **options)
        ev.MAX_GEN_TOKENS = 2
        return ev

    def _evaluate(self, ev, root, count=1):
        inputs, _, _, _ = tiny_inputs(frames=10, grid_h=8, grid_w=12)
        dataset = [dict(video="tiny.mp4", video_name="tiny", questions="Which choice?", question_id=str(i),
                        answer="A", choices=["A. yes", "B. no"], task_type="tiny", duration="short")
                   for i in range(count)]
        with mock.patch.object(ev, "prepare_video_input", side_effect=lambda *args: inputs.copy()), \
                mock.patch.object(ev, "_print_summary"), mock.patch.object(torch.cuda, "empty_cache"):
            result = ev.evaluate_dataset(dataset, "videomme", root, "efficiency")
        return result, ev.output_path(root, "efficiency")

    def test_question_records_and_saved_aggregates_all_paths(self):
        required = {"kv_bytes", "max_kv_bytes_before_compress", "max_kv_bytes_after_compress", "kv_mb", "kv_mb_peak",
                    "peak_mem_allocated_gib", "peak_mem_reserved_gib", "inference_time", "prefill_time", "decode_time",
                    "retained_vision_tokens_per_head", "decode_tokens", "decode_tok_per_s", "git_commit"}
        modes = [{}, {"kv_bits": 4, "kv_quantizer": "kivi"}, {"kv_bits": 2, "kv_quantizer": "oscar"},
                 {"kept_kv_bits": 4, "kv_quantizer": "kivi"}, {"kept_kv_bits": 2, "kv_quantizer": "oscar"}]
        fp16_tokens = None
        for mode in modes:
            with self.subTest(**mode), tempfile.TemporaryDirectory(dir=TEST_TMP) as root, \
                    mock.patch.object(torch.cuda, "is_available", return_value=False):
                ev = self._evaluator(**mode)
                final, path = self._evaluate(ev, root)
                row = final["results"][0]
                self.assertTrue(required <= row.keys(), required - row.keys())
                self.assertEqual(row["git_commit"], final["experiment_config"]["git_commit"])
                self.assertEqual(row["decode_tokens"], 2)
                self.assertGreater(row["kv_bytes"], 0)
                self.assertGreaterEqual(row["max_kv_bytes_before_compress"], row["kv_bytes"])
                self.assertEqual(row["kv_mb"], row["kv_bytes"] / 2**20)
                self.assertEqual(row["kv_mb_peak"], row["max_kv_bytes_before_compress"] / 2**20)
                self.assertEqual(row["decode_tok_per_s"], 2 / row["decode_time"])
                self.assertEqual((row["peak_mem_allocated_gib"], row["peak_mem_reserved_gib"]), (0.0, 0.0))
                if not mode:
                    fp16_tokens = row["retained_vision_tokens_per_head"]
                elif "kept_kv_bits" in mode:
                    self.assertEqual(row["retained_vision_tokens_per_head"], fp16_tokens)
                with open(os.path.join(path, "partial.jsonl")) as f:
                    self.assertEqual(json.loads(f.readline()), row)
                with open(os.path.join(path, "results.json")) as f:
                    self.assertEqual(json.load(f)["results"][0], row)
                with open(os.path.join(path, "efficiency.json")) as f:
                    summary = json.load(f)["overall"]
                self.assertEqual(summary["inference_time"], row["inference_time"])
                self.assertEqual(summary["decode_tokens"], 2)
                self.assertEqual(summary["decode_tok_per_s"], row["decode_tok_per_s"])
                self.assertEqual(summary["decode_tok_per_s_total"], row["decode_tok_per_s"])
                self.assertEqual(summary["kv_bytes"], row["kv_bytes"])
                self.assertEqual(summary["max_kv_bytes_before_compress"], row["max_kv_bytes_before_compress"])
                self.assertEqual(summary["git_commit"], row["git_commit"])

    def test_peak_fields_reset_for_each_question(self):
        # Exercise CUDA accounting on CPU with inference stubbed; the real inference paths are tested above.
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as root, \
                mock.patch.object(torch.cuda, "is_available", return_value=False):
            ev = self._evaluator()
            with mock.patch.object(ev, "block_process", return_value="A"), mock.patch.object(ev, "_sync"), \
                    mock.patch.object(torch.cuda, "is_available", return_value=True), \
                    mock.patch.object(torch.cuda, "reset_peak_memory_stats") as reset, \
                    mock.patch.object(torch.cuda, "max_memory_allocated", side_effect=[4 * ovu.GIB, 2 * ovu.GIB]), \
                    mock.patch.object(torch.cuda, "max_memory_reserved", side_effect=[6 * ovu.GIB, 3 * ovu.GIB]):
                final, _ = self._evaluate(ev, root, count=2)
            self.assertEqual(reset.call_count, 2)
            self.assertEqual([r["peak_mem_allocated_gib"] for r in final["results"]], [4, 2])
            self.assertEqual([r["peak_mem_reserved_gib"] for r in final["results"]], [6, 3])
            self.assertEqual(final["efficiency"]["overall"]["peak_mem_allocated_gib"], 4)

    def test_no_compression_has_insert_peak_and_null_after_peak(self):
        inputs, _, _, _ = tiny_inputs(frames=2, grid_h=8, grid_w=12)
        for mode in ({}, {"kept_kv_bits": 4, "kv_quantizer": "kivi"},
                     {"kept_kv_bits": 2, "kv_quantizer": "oscar"}):
            with self.subTest(**mode), mock.patch.object(torch.cuda, "is_available", return_value=False):
                ev = self._evaluator(**mode)
                ev.block_process(inputs)
                self.assertIsNone(ev.last_stats["max_kv_bytes_after_compress"])
                self.assertGreaterEqual(ev.last_stats["max_kv_bytes_before_compress"], ev.last_stats["kv_bytes"])

    def test_generation_counts_eos_and_excludes_question(self):
        ev = self._evaluator()
        inputs, _, _, _ = tiny_inputs(frames=2, grid_h=8, grid_w=12)
        ev.processor.tokenizer.eos_token_id = 7
        logits = torch.zeros(1, 1, 256)
        logits[..., 7] = 1
        with mock.patch.object(self.model, "forward", return_value=(logits, object())) as forward:
            ev._generation_stage(inputs, object(), torch.zeros(3, 1, 1, dtype=torch.long))
        self.assertEqual(ev.last_decode_tokens, 1)
        self.assertEqual(forward.call_count, 1)

    def test_standard_generation_observes_prompt_cache_and_removes_hook(self):
        # Keep model.generate's token sequence fixed while executing its real initial multimodal forward.
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            ev = self._evaluator(block_size=0, compress_frame_num=0)
            inputs, _, T, frames = tiny_inputs(frames=2, grid_h=8, grid_w=12)
            inputs = BatchFeature(inputs)
            hooks_before = len(self.model._forward_hooks)

            def generate(**kwargs):
                kwargs.pop("max_new_tokens")
                self.model(**kwargs, use_cache=True)
                return torch.cat([kwargs["input_ids"], torch.tensor([[7, 8]])], dim=-1)

            with mock.patch.object(self.model, "generate", side_effect=generate):
                self.assertEqual(ev.generate(inputs), "A")
            self.assertEqual(len(self.model._forward_hooks), hooks_before)
            self.assertEqual(ev.last_stats["decode_tokens"], 2)
            self.assertEqual(ev.last_stats["retained_vision_tokens_per_head"], frames * T)
            self.assertGreater(ev.last_stats["kv_bytes"], 0)
            self.assertEqual(ev.last_stats["kv_bytes"], ev.last_stats["max_kv_bytes_before_compress"])

            with mock.patch.object(self.model, "generate", side_effect=RuntimeError("generation failed")):
                with self.assertRaisesRegex(RuntimeError, "generation failed"):
                    ev.generate(inputs)
            self.assertEqual(len(self.model._forward_hooks), hooks_before)

    def test_aggregate_rates_and_legacy_missing_fields(self):
        rows = [{"inference_time": 3, "decode_tokens": 2, "decode_time": 1, "decode_tok_per_s": 2},
                {"inference_time": 5, "decode_tokens": 12, "decode_time": 3, "decode_tok_per_s": 4},
                {"inference_time": 1}, {"decode_time": None}]
        summary = ovu._efficiency_summary(rows)
        self.assertEqual(summary["inference_time"], 3)
        self.assertEqual(summary["decode_tokens"], 7)
        self.assertEqual(summary["decode_tok_per_s"], 3)
        self.assertEqual(summary["decode_tok_per_s_total"], 14 / 4)
        self.assertEqual(ovu._efficiency_summary([]), {"num_samples": 0})
        self.assertNotIn("decode_tok_per_s_total", ovu._efficiency_summary([{"decode_tokens": 0, "decode_time": 0}]))


if __name__ == "__main__":
    unittest.main()
