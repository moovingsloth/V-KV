"""CPU tests of --question_ids and --decode_bench_tokens. Run on the cluster with its torch environment.

    python -m unittest tests.test_decode_bench -v

- Both off (default or explicit 0 / None): answers, caches, last_stats, experiment_config and the saved partial.jsonl /
  results.json / accuracy.json / efficiency.json are identical to 4a33a21 for FP16, kept KIVI, kept OSCAR and INT4.
- --decode_bench_tokens 3: decode_bench_* fields per question and in efficiency.json, answer and every other field
  unchanged, N steps on the answer's cache (DynamicCache / KeptKVCache / QuantizedKVCache) even when EOS is produced.
- --question_ids: parse / filter, CLI default, main() filters after --video_list, warns, exits when nothing matches.
scripts/submit_dev_queue.sh QUESTION_IDS: tests/test_dev_queue.py.

ref_qwen_inference_ovu_4a33a21.py is a verbatim frozen copy; do not update it.
"""

import contextlib
import io
import itertools
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_inference_ovu as ovu
import ref_qwen_inference_ovu_4a33a21 as frozen
import test_kept_kv_real as fixtures
import test_kept_overlap as overlap_tests
from quant_kv import KeptKVCache, QuantizedKVCache
from test_quant_kv import tiny_inputs

# Helpers of TestKeptOverlap (not bound to a module-level class name, so unittest does not collect it again here)
HELPERS = vars(overlap_tests.TestKeptOverlap)
BENCH_KEYS = set(ovu.DECODE_BENCH_KEYS)
MODES = {
    "fp16": ({}, DynamicCache),
    "kept_kivi": (overlap_tests.TestKeptOverlap.KIVI, KeptKVCache),
    "kept_oscar": (overlap_tests.TestKeptOverlap.OSCAR, KeptKVCache),
    "int4_kivi": (dict(kv_bits=4, kv_quantizer="kivi", kivi_group_size=16, kivi_residual=12), QuantizedKVCache),
}
OFF = ({}, dict(decode_bench_tokens=0, question_ids=None))


def no_bench_keys(mapping):
    return not any(key.startswith("decode_bench") for key in mapping)


class TestDecodeBench(unittest.TestCase):
    setUpClass = HELPERS["setUpClass"]
    tearDownClass = HELPERS["tearDownClass"]
    evaluator = HELPERS["evaluator"]
    run_question = HELPERS["run_question"]
    evaluate = HELPERS["evaluate"]
    assert_tensors_equal = HELPERS["assert_tensors_equal"]

    def test_off_identical_to_4a33a21(self):
        inputs, _, _, _ = tiny_inputs(frames=14, grid_h=8, grid_w=12)
        for (mode, (options, _)), off in itertools.product(MODES.items(), OFF):
            with self.subTest(mode=mode, **off), mock.patch.object(torch.cuda, "is_available", return_value=False):
                ev = self.evaluator(ovu, **options, **off)
                ref = self.evaluator(frozen, **options)
                with mock.patch.object(ovu.OfflineVideoEval, "_decode_bench",
                                       side_effect=AssertionError("off ran the decode benchmark")):
                    actual = self.run_question(ev, inputs)
                expected = self.run_question(ref, inputs)
                self.assertEqual(actual[0], expected[0])
                for a, b in zip(actual[1:], expected[1:]):
                    self.assert_tensors_equal(a, b)
                self.assertEqual(overlap_tests.stable_stats(ev.last_stats), overlap_tests.stable_stats(ref.last_stats))
                self.assertEqual(list(ev.last_stats), list(ref.last_stats))
                self.assertTrue(no_bench_keys(ev.last_stats))
                self.assertIsNone(ev._decode_bench_state)  # off keeps no reference to the cache
                config = ev.experiment_config("videomme")
                self.assertEqual(config, ref.experiment_config("videomme"))
                self.assertNotIn("decode_bench_tokens", config)
                self.assertNotIn("question_ids", config)

    def test_off_saved_outputs_equal_frozen(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        # Deterministic wall clocks; complete saved records and JSON files compared byte for byte
        for (mode, (options, _)), off in itertools.product(MODES.items(), OFF):
            with self.subTest(mode=mode, **off), tempfile.TemporaryDirectory(dir=fixtures.TEST_TMP) as root, \
                    mock.patch.object(torch.cuda, "is_available", return_value=False), \
                    mock.patch("time.time") as wall_clock, mock.patch("time.perf_counter") as compress_clock, \
                    mock.patch.object(ovu.OfflineVideoEval, "_decode_bench",
                                      side_effect=AssertionError("off ran the decode benchmark")):
                makers = (lambda: self.evaluator(ovu, **options, **off), lambda: self.evaluator(frozen, **options))
                for index, make in enumerate(makers):
                    wall_clock.side_effect = itertools.count(100, .001).__next__
                    compress_clock.side_effect = itertools.count(100, .001).__next__
                    self.evaluate(make(), os.path.join(root, str(index)), inputs)
                left = self.evaluator().output_path(os.path.join(root, "0"), "overlap")
                right = self.evaluator().output_path(os.path.join(root, "1"), "overlap")
                for filename in ("partial.jsonl", "results.json", "accuracy.json", "efficiency.json"):
                    with open(os.path.join(left, filename)) as a, open(os.path.join(right, filename)) as b:
                        text = a.read()
                        self.assertEqual(text, b.read(), filename)
                        self.assertNotIn("decode_bench", text)
                        self.assertNotIn("question_ids", text)

    def test_bench_fields_and_unchanged_answer(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        ignored = overlap_tests.TIMING | BENCH_KEYS
        for mode, (options, cache_type) in MODES.items():
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=fixtures.TEST_TMP) as root, \
                    mock.patch.object(torch.cuda, "is_available", return_value=False):
                off_final, _ = self.evaluate(self.evaluator(**options), os.path.join(root, "off"), inputs)
                ev = self.evaluator(**options, decode_bench_tokens=3)
                bench = ev._decode_bench
                benched = []

                def spy():
                    benched.append(ev._decode_bench_state[0])
                    return bench()

                with mock.patch.object(ev, "_decode_bench", side_effect=spy):
                    final, path = self.evaluate(ev, os.path.join(root, "on"), inputs)
                self.assertEqual(len(benched), 2)  # once per question, on that question's own cache
                self.assertTrue(all(type(cache) is cache_type for cache in benched))
                self.assertIsNot(benched[0], benched[1])
                self.assertIsNone(ev._decode_bench_state)  # the cache is released after the benchmark
                self.assertTrue(BENCH_KEYS <= ev.last_stats.keys())
                for off_row, row in zip(off_final["results"], final["results"]):
                    self.assertEqual(row.keys() - off_row.keys(), BENCH_KEYS)
                    self.assertTrue(no_bench_keys(off_row))
                    self.assertEqual(row["model_response"], off_row["model_response"])
                    self.assertEqual({k: v for k, v in row.items() if k not in ignored},
                                     {k: v for k, v in off_row.items() if k not in ignored})
                    self.assertEqual(row["decode_bench_tokens"], 3)
                    self.assertGreater(row["decode_bench_time_s"], 0)
                    self.assertAlmostEqual(row["decode_bench_tok_per_s"], 3 / row["decode_bench_time_s"])
                    self.assertGreater(row["decode_bench_step_ms_first"], 0)
                    self.assertLessEqual(row["decode_bench_step_ms_p50"], row["decode_bench_step_ms_p90"])
                for bucket, summary in final["efficiency"].items():
                    added = summary.keys() - off_final["efficiency"][bucket].keys()
                    self.assertEqual(added, BENCH_KEYS | {"decode_bench_tok_per_s_total"} if summary["num_samples"]
                                     else set(), bucket)
                    self.assertTrue(no_bench_keys(off_final["efficiency"][bucket]))
                overall = final["efficiency"]["overall"]
                self.assertEqual(overall["decode_bench_tokens"], 3)
                self.assertAlmostEqual(overall["decode_bench_tok_per_s_total"],
                                       6 / sum(r["decode_bench_time_s"] for r in final["results"]))
                config = final["experiment_config"]
                self.assertEqual(config.pop("decode_bench_tokens"), 3)
                self.assertEqual({k: v for k, v in config.items() if k != "weights_mem_gib"},
                                 {k: v for k, v in off_final["experiment_config"].items() if k != "weights_mem_gib"})

    def test_bench_runs_n_steps_through_eos_on_the_answer_cache(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        eos = 0
        for mode, (options, cache_type) in MODES.items():
            with self.subTest(mode=mode), mock.patch.object(torch.cuda, "is_available", return_value=False):
                ev = self.evaluator(**options, decode_bench_tokens=3)
                ev.processor.tokenizer.eos_token_id = eos
                forward = ev.model.forward
                calls = []

                def always_eos(*args, **kwargs):
                    out = forward(*args, **kwargs)
                    out.logits[..., eos] = out.logits.max() + 1
                    calls.append((args[0].clone(), kwargs["position_ids"].clone()))
                    return out

                with mock.patch.object(ev.model, "forward", side_effect=always_eos):
                    ev.block_process(inputs)
                    self.assertEqual(ev.last_decode_tokens, 1)  # the answer stops at its EOS
                    cache = ev._decode_bench_state[0]
                    self.assertIs(type(cache), cache_type)
                    length = cache.get_seq_length()
                    stats = ev._decode_bench()
                self.assertEqual(stats["decode_bench_tokens"], 3)
                self.assertEqual(set(stats), BENCH_KEYS)
                self.assertEqual(len(calls), 4)  # answer forward + 3 benchmark steps despite EOS every step
                # Vision end + 4 question tokens (tiny_inputs), then one token per step
                self.assertEqual([ids.shape[-1] for ids, _ in calls], [5, 1, 1, 1])
                # Continues the answer: its last token (EOS) first, then consecutive positions on the same cache
                self.assertTrue(all(ids.item() == eos for ids, _ in calls[1:]))
                last = [int(pos[0, 0, -1]) for _, pos in calls]
                self.assertEqual(last[1:], [last[0] + 1, last[0] + 2, last[0] + 3])
                self.assertEqual(cache.get_seq_length(), length + 3)
                self.assertIsNone(ev._decode_bench_state)

    def test_stats_and_validation(self):
        stats = ovu.decode_bench_stats([0.5, 0.001, 0.002, 0.003, 0.004])
        self.assertEqual(stats["decode_bench_tokens"], 5)
        self.assertAlmostEqual(stats["decode_bench_time_s"], 0.51)
        self.assertAlmostEqual(stats["decode_bench_tok_per_s"], 5 / 0.51)
        self.assertAlmostEqual(stats["decode_bench_step_ms_first"], 500)
        # Steady state: the steps after the first
        self.assertAlmostEqual(stats["decode_bench_step_ms_mean"], 2.5)
        self.assertAlmostEqual(stats["decode_bench_step_ms_p50"], 2.5)
        self.assertAlmostEqual(stats["decode_bench_step_ms_p90"], 3.7)
        one = ovu.decode_bench_stats([0.002])
        self.assertEqual(one["decode_bench_tokens"], 1)
        for key in ("decode_bench_step_ms_mean", "decode_bench_step_ms_p50", "decode_bench_step_ms_p90",
                    "decode_bench_step_ms_first"):
            self.assertAlmostEqual(one[key], 2.0)
        self.assertEqual(ovu.build_parser().parse_args(["--dataset", "videomme"]).decode_bench_tokens, 0)
        self.assertEqual(ovu.build_parser().parse_args(["--dataset", "videomme", "--decode_bench_tokens", "64"])
                         .decode_bench_tokens, 64)
        with self.assertRaises(ValueError):
            self.evaluator(decode_bench_tokens=-1)
        with self.assertRaises(ValueError):  # standard model.generate() path: no cache to continue
            self.evaluator(decode_bench_tokens=4, block_size=-1)
        self.assertEqual(self.evaluator(decode_bench_tokens=4, block_size=-1, kv_budget=96).decode_bench_tokens, 4)
        self.assertEqual(self.evaluator(question_ids=["592-1", "605-1"]).experiment_config("videomme")["question_ids"],
                         ["592-1", "605-1"])


class TestQuestionIds(unittest.TestCase):
    DATA = [dict(video=f"/v/{video}.mp4", video_name=video, question_id=qid)
            for video, qid in (("a", "592-1"), ("a", "592-2"), ("b", "605-1"), ("c", 7), ("c", None))]

    def test_parse_and_filter(self):
        self.assertEqual(ovu.parse_question_ids(" 605-1,592-1,, 605-1 ,7"), ["605-1", "592-1", "7"])
        self.assertEqual(ovu.parse_question_ids(","), [])
        kept, missing = ovu.filter_by_question_ids(self.DATA, ["605-1", "592-1", "zz", "7"])
        self.assertEqual([item["question_id"] for item in kept], ["592-1", "605-1", 7])  # dataset order
        self.assertEqual(missing, ["zz"])
        self.assertEqual(ovu.filter_by_question_ids(self.DATA, ["None"]), ([], ["None"]))
        self.assertIsNone(ovu.build_parser().parse_args(["--dataset", "videomme"]).question_ids)
        self.assertEqual(ovu.build_parser().parse_args(["--dataset", "videomme", "--question_ids", "592-1,605-1"])
                         .question_ids, "592-1,605-1")

    def _main(self, *argv):
        created, evaluated = [], []
        data = self.DATA

        class Dataset:
            def __init__(self):
                self.data = list(data)

            def __len__(self):
                return len(self.data)

        class Eval(ovu.OfflineVideoEval):
            def __init__(self, **kwargs):
                created.append(kwargs)
                self.weights_mem_gib = 0.0

            def load_dataset(self, dataset_name, data_path):
                return Dataset()

            def evaluate_dataset(self, dataset, **kwargs):
                evaluated.append([(item["video_name"], item["question_id"]) for item in dataset.data])
                return {"efficiency": {"overall": {}}, "accuracy_statistics": {
                    "overall_accuracy": 0, "total_questions": 0, "total_correct": 0}}

        out = io.StringIO()
        with mock.patch.object(ovu, "OfflineVideoEval", Eval), \
                mock.patch.object(sys, "argv", ["qwen_inference_ovu.py", "--dataset", "videomme", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                ovu.main()
            except SystemExit as error:
                return created, evaluated, out.getvalue(), error
        return created, evaluated, out.getvalue(), None

    def test_main_filters_after_video_list_before_sharding(self):
        created, evaluated, out, error = self._main()
        self.assertIsNone(created[0]["question_ids"])
        self.assertEqual(len(evaluated[0]), 5)
        self.assertNotIn("Question ids", out)

        created, evaluated, out, error = self._main("--question_ids", "605-1,592-1,999-9")
        self.assertIsNone(error)
        self.assertEqual(created[0]["question_ids"], ["605-1", "592-1", "999-9"])
        self.assertEqual(evaluated, [[("a", "592-1"), ("b", "605-1")]])
        self.assertIn("Warning: --question_ids without a sample: 999-9", out)

        with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=fixtures.TEST_TMP, delete=False) as f:
            f.write("a\n")
        try:
            _, evaluated, out, error = self._main("--video_list", f.name, "--question_ids", "592-1,605-1")
            self.assertIsNone(error)
            self.assertEqual(evaluated, [[("a", "592-1")]])
            self.assertIn("Warning: --question_ids without a sample (after --video_list): 605-1", out)
            _, evaluated, _, error = self._main("--video_list", f.name, "--question_ids", "605-1")
            self.assertEqual(evaluated, [])
            self.assertIn("--question_ids 605-1 matches no sample", str(error.code))
        finally:
            os.unlink(f.name)

        # Sharding applies to the filtered samples: the shard of video b has 605-1 only
        _, evaluated, _, _ = self._main("--question_ids", "592-1,605-1", "--num_shards", "2", "--shard_index", "1")
        self.assertEqual(evaluated, [[("b", "605-1")]])

        created, evaluated, _, error = self._main("--question_ids", " , ")
        self.assertEqual((created, evaluated, error.code), ([], [], 2))  # parser error before loading the model


if __name__ == "__main__":
    unittest.main()
