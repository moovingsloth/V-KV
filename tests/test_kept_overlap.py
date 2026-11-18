"""CPU kept-token overlap diagnostics. Run on the cluster with its torch environment.

    python -m unittest tests.test_kept_overlap -v

ref_qwen_inference_ovu_e77b975.py is a verbatim frozen copy; do not update it.
"""

import itertools
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from transformers import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_inference_ovu as ovu
import ref_qwen_inference_ovu_e77b975 as frozen
import test_kept_kv_real as fixtures
from kept_overlap import KeptOverlapDiagnostic, jaccard_per_layer, overlap_summary
from quant_kv import KeptKVCache
from test_quant_kv import tiny_inputs, tiny_qwen25vl


DIAG_KEYS = {
    "kept_overlap_jaccard_rounds", "kept_overlap_jaccard_final", "kept_overlap_rounds",
    "kept_overlap_jaccard_final_per_layer", "kept_overlap_ref_time_s", "kept_overlap_ref_kv_bytes",
    "kept_overlap_retained_vision_tokens_per_head_ref", "kept_overlap_prefill_time_excl_ref_s",
}
TIMING = {"prefill_time", "decode_time", "compress_time_s", "compress_overhead_pct", "compress_time",
          "decode_tok_per_s", "inference_time"}


def stable_stats(stats):
    return {key: value for key, value in stats.items() if key not in TIMING and not key.startswith("kept_overlap_")}


def cache_tensors(cache):
    """Snapshot every storage tensor, including quantizer metadata and ragged heads."""
    tensors = {}

    def add_layer(layer, prefix):
        for name, value in vars(layer).items():
            if isinstance(value, torch.Tensor):
                tensors[prefix + name] = value.clone()
        for head, sublayer in enumerate(getattr(layer, "head_layers", None) or []):
            add_layer(sublayer, f"{prefix}head{head}.")

    for index, layer in enumerate(cache.layers):
        add_layer(layer, f"layer{index}.")
    return tensors


class TestKeptOverlap(unittest.TestCase):
    KIVI = dict(kept_kv_bits=4, kv_quantizer="kivi", kivi_group_size=16, kivi_residual=12)
    OSCAR = dict(kept_kv_bits=2, kv_quantizer="oscar")

    @classmethod
    def setUpClass(cls):
        cls.model = tiny_qwen25vl()
        cls.rotations = tempfile.TemporaryDirectory(dir=fixtures.TEST_TMP)
        fixtures.write_rotations(cls.rotations.name, len(cls.model.model.language_model.layers), 64)

    @classmethod
    def tearDownClass(cls):
        cls.rotations.cleanup()

    def evaluator(self, module=ovu, **options):
        kw = dict(block_size=8, compress_frame_num=6, compression_method="infinipot-v")
        kw.update(options)
        if kw.get("kv_quantizer") == "oscar":
            kw["oscar_rotation_dir"] = self.rotations.name
        processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
            eos_token_id=-1, decode=lambda ids, **kwargs: str(ids.tolist())))
        ev = module.OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=processor, **kw)
        ev.MAX_GEN_TOKENS = 2
        return ev

    def run_question(self, ev, inputs):
        before, after = [], []
        generate = ev._generation_stage

        def capture(inputs, cache, positions):
            before.append(cache_tensors(cache))
            answer = generate(inputs, cache, positions)
            after.append(cache_tensors(cache))
            return answer

        with mock.patch.object(ev, "_generation_stage", side_effect=capture):
            answer = ev.block_process(inputs)
        return answer, before[0], after[0]

    def assert_tensors_equal(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(a)
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_off_identical_to_e77b975(self):
        inputs, _, _, _ = tiny_inputs(frames=14, grid_h=8, grid_w=12)
        int_path = dict(kv_bits=4, kv_quantizer="kivi", kivi_group_size=16, kivi_residual=12)
        for options in ({}, self.KIVI, self.OSCAR, int_path):
            with self.subTest(**options), mock.patch.object(torch.cuda, "is_available", return_value=False):
                ev, ref = (self.evaluator(module, **options) for module in (ovu, frozen))
                with mock.patch.object(ovu, "KeptOverlapDiagnostic", side_effect=AssertionError("off created reference")):
                    actual = self.run_question(ev, inputs)
                expected = self.run_question(ref, inputs)
                self.assertEqual(actual[0], expected[0])
                for a, b in zip(actual[1:], expected[1:]):
                    self.assert_tensors_equal(a, b)
                self.assertEqual(stable_stats(ev.last_stats), stable_stats(ref.last_stats))
                self.assertEqual(ev.last_stats.keys(), ref.last_stats.keys())
                self.assertFalse(any(k.startswith("kept_overlap_") for k in ev.last_stats))
                self.assertEqual(ev.experiment_config("videomme"), ref.experiment_config("videomme"))
                self.assertNotIn("kept_overlap_diag", ev.experiment_config("videomme"))
                # An explicit False must also retain the exact default config.
                self.assertEqual(self.evaluator(**options, kept_overlap_diag=False).experiment_config("videomme"),
                                 ref.experiment_config("videomme"))

    def test_on_preserves_main_cache_selections_answers_and_stats(self):
        inputs, _, T, _ = tiny_inputs(frames=15, grid_h=8, grid_w=12)
        for options in (self.KIVI, self.OSCAR):
            selections = []
            original_compress = KeptKVCache.compress_fp16

            def record(cache, *args, **kwargs):
                indices = original_compress(cache, *args, **kwargs)
                selections.append([idx.clone() for idx in indices] if indices is not None else None)
                return indices

            with self.subTest(**options), mock.patch.object(torch.cuda, "is_available", return_value=False), \
                    mock.patch.object(KeptKVCache, "compress_fp16", record):
                off, on = (self.evaluator(**options, kept_overlap_diag=flag) for flag in (False, True))
                a = self.run_question(off, inputs)
                off_selections = selections[:]
                selections.clear()
                diagnostics = []

                def new_diag(*args):
                    diag = KeptOverlapDiagnostic(*args)
                    diagnostics.append(diag)
                    return diag

                with mock.patch.object(ovu, "KeptOverlapDiagnostic", side_effect=new_diag), \
                        mock.patch.object(on, "_visual_encoding_block", wraps=on._visual_encoding_block) as visual:
                    b = self.run_question(on, inputs)
                self.assertEqual(visual.call_count, 5)  # 8, 2, 2, 2, 1 frames; vision encoded only once
                self.assertEqual(a[0], b[0])
                for left, right in zip(a[1:], b[1:]):
                    self.assert_tensors_equal(left, right)
                self.assertEqual(len(off_selections), len(selections))
                for left, right in zip(off_selections, selections):
                    for ix, iy in zip(left, right):
                        self.assertTrue(torch.equal(ix, iy))
                self.assertEqual(stable_stats(off.last_stats), stable_stats(on.last_stats))
                self.assertEqual(on.last_stats.keys() - off.last_stats.keys(), DIAG_KEYS)
                st = on.last_stats
                self.assertGreater(st["kept_overlap_rounds"], 1)
                self.assertEqual(st["kept_overlap_rounds"], len(st["kept_overlap_jaccard_rounds"]))
                self.assertEqual(st["kept_overlap_jaccard_rounds"][0], 1.0)
                self.assertTrue(all(0 <= x <= 1 for x in st["kept_overlap_jaccard_rounds"]))
                self.assertAlmostEqual(st["kept_overlap_jaccard_final"],
                                       sum(st["kept_overlap_jaccard_final_per_layer"]) / 2)
                # Dynamic target in the last compression: 8 - 1 remaining = 7 frames.
                self.assertEqual(st["kept_overlap_retained_vision_tokens_per_head_ref"], 7 * T)
                self.assertEqual(st["kept_overlap_ref_kv_bytes"], 2 * 2 * 2 * (6 + 7*T) * 64 * 4)
                self.assertGreater(st["kept_overlap_ref_time_s"], 0)
                self.assertEqual(st["kept_overlap_prefill_time_excl_ref_s"],
                                 st["prefill_time"] - st["kept_overlap_ref_time_s"])
                self.assertTrue(on.experiment_config("videomme")["kept_overlap_diag"])
                self.assertEqual({k: v for k, v in on.experiment_config("videomme").items()
                                  if k != "kept_overlap_diag"}, off.experiment_config("videomme"))
                # The shadow cache is the exact cache of a standalone true FP16 run, including later blocks.
                standalone = self.run_question(self.evaluator(), inputs)
                self.assert_tensors_equal(cache_tensors(diagnostics[0].cache), standalone[1])

    def evaluate(self, ev, root, inputs):
        dataset = [dict(video="tiny.mp4", video_name="tiny", questions="Which choice?", question_id=str(i),
                        choices=["A. yes", "B. no"], answer="A", task_type="tiny", duration="short")
                   for i in range(2)]
        with mock.patch.object(ev, "prepare_video_input", side_effect=lambda *args: inputs.copy()), \
                mock.patch.object(ev, "_print_summary"), mock.patch.object(torch.cuda, "empty_cache"):
            final = ev.evaluate_dataset(dataset, "videomme", root, "overlap")
        return final, ev.output_path(root, "overlap")

    def test_partial_sidecar_and_resume(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        with tempfile.TemporaryDirectory(dir=fixtures.TEST_TMP) as root, \
                mock.patch.object(torch.cuda, "is_available", return_value=False):
            ev = self.evaluator(**self.KIVI, kept_overlap_diag=True)
            final, path = self.evaluate(ev, root, inputs)
            with open(os.path.join(path, "partial.jsonl")) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(rows, final["results"])
            for row in rows:
                self.assertTrue(DIAG_KEYS <= row.keys())
                self.assertTrue(set(ovu.EFFICIENCY_KEYS) - {"kv_bytes_if_quantized"} <= row.keys())
            with open(os.path.join(path, "results.json")) as f:
                self.assertEqual(json.load(f), final)
            with open(os.path.join(path, "kept_overlap.json")) as f:
                sidecar = json.load(f)
            self.assertEqual(sidecar, overlap_summary(rows))
            self.assertEqual((sidecar["n_questions"], sidecar["n_videos"]), (2, 1))
            self.assertEqual(sidecar["n_questions_per_round"], [2, 2])
            self.assertEqual(sidecar["mean_jaccard_per_round"][0], 1.0)
            self.assertEqual(set(sidecar["per_video_mean_jaccard_final"]), {"tiny"})
            self.assertEqual(sidecar["mean_jaccard_final"], sidecar["per_video_mean_jaccard_final"]["tiny"])
            self.assertEqual(sidecar["mean_jaccard_final_per_video_mean"], sidecar["mean_jaccard_final"])
            self.assertEqual(sidecar["mean_jaccard_per_round_by_video"], sidecar["mean_jaccard_per_round"])
            self.assertEqual(rows[0]["kept_overlap_jaccard_rounds"], rows[1]["kept_overlap_jaccard_rounds"])
            self.assertIn("All questions of one video share the same prefill", sidecar["note"])
            self.assertIn("flash_attn in QuantKVLayer.attend vs HF flash_attention_2", sidecar["note"])
            self.assertIn("not quantization", sidecar["note"])
            self.assertIn("compress_overhead_pct is skewed", sidecar["note"])
            with open(os.path.join(path, "efficiency.json")) as f:
                self.assertEqual(json.load(f), final["efficiency"])
            # Rebuild sidecar from resumed rows without running either stream again.
            os.unlink(os.path.join(path, "kept_overlap.json"))
            with mock.patch.object(ev, "block_process", side_effect=AssertionError("resumed question reran")):
                resumed, _ = self.evaluate(ev, root, inputs)
            self.assertEqual(resumed, final)
            with open(os.path.join(path, "kept_overlap.json")) as f:
                self.assertEqual(json.load(f), sidecar)
            # merge_shards uses save_results too, and must rebuild the same sidecar.
            from scripts import merge_shards
            merged_path = os.path.join(root, "merged")
            for index, row in enumerate(rows):
                shard_path = os.path.join(merged_path, "shards", f"shard_{index:02d}_of_02")
                os.makedirs(shard_path)
                shard = ovu.summarize_results([row], "videomme", final["experiment_config"])
                with open(os.path.join(shard_path, "results.json"), "w") as f:
                    json.dump(shard, f)
            with mock.patch.object(sys, "argv", ["merge_shards.py", merged_path]):
                merge_shards.main()
            with open(os.path.join(merged_path, "kept_overlap.json")) as f:
                self.assertEqual(json.load(f), sidecar)

    def test_reference_work_outside_compress_timer(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            ev = self.evaluator(**self.KIVI, kept_overlap_diag=True)
            active = False
            select = ovu.process_kv_cache
            timed = ev._timed_compress
            reference_calls = []

            def timer(fn, *args, **kwargs):
                nonlocal active
                active = True
                try:
                    return timed(fn, *args, **kwargs)
                finally:
                    active = False

            def selection(past_key_values, **kwargs):
                if isinstance(past_key_values, DynamicCache):
                    self.assertFalse(active, "reference selection entered main compression timer")
                    self.assertIsNone(kwargs["quantizer"])
                    reference_calls.append(True)
                else:
                    self.assertTrue(active, "main selection escaped compression timer")
                return select(past_key_values, **kwargs)

            with mock.patch.object(ev, "_timed_compress", side_effect=timer), \
                    mock.patch.object(ovu, "process_kv_cache", side_effect=selection):
                self.run_question(ev, inputs)
            self.assertEqual(len(reference_calls), ev.last_stats["kept_overlap_rounds"])

    def test_off_saved_outputs_equal_frozen(self):
        inputs, _, _, _ = tiny_inputs(frames=11, grid_h=8, grid_w=12)
        # Make only wall-clock fields deterministic, then compare complete saved records and JSON files.
        for options in ({}, self.KIVI, self.OSCAR, dict(kv_bits=4, kv_quantizer="kivi", kivi_residual=12)):
            with self.subTest(**options), tempfile.TemporaryDirectory(dir=fixtures.TEST_TMP) as root, \
                    mock.patch.object(torch.cuda, "is_available", return_value=False), \
                    mock.patch("time.time") as wall_clock, mock.patch("time.perf_counter") as compress_clock:
                for index, module in enumerate((ovu, frozen)):
                    wall_clock.side_effect = itertools.count(100, .001).__next__
                    compress_clock.side_effect = itertools.count(100, .001).__next__
                    self.evaluate(self.evaluator(module, **options), os.path.join(root, str(index)), inputs)
                left = self.evaluator().output_path(os.path.join(root, "0"), "overlap")
                right = self.evaluator().output_path(os.path.join(root, "1"), "overlap")
                for filename in ("partial.jsonl", "results.json", "accuracy.json", "efficiency.json"):
                    with open(os.path.join(left, filename)) as a, open(os.path.join(right, filename)) as b:
                        self.assertEqual(a.read(), b.read(), filename)
                self.assertFalse(os.path.exists(os.path.join(left, "kept_overlap.json")))

    def test_no_compression_and_per_question_reset(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            ev = self.evaluator(**self.KIVI, kept_overlap_diag=True)
            self.run_question(ev, tiny_inputs(frames=11, grid_h=8, grid_w=12)[0])
            for _ in range(2):
                self.run_question(ev, tiny_inputs(frames=2, grid_h=8, grid_w=12)[0])
                self.assertEqual(ev.last_stats["kept_overlap_rounds"], 0)
                self.assertEqual(ev.last_stats["kept_overlap_jaccard_rounds"], [])
                self.assertEqual(ev.last_stats["kept_overlap_jaccard_final_per_layer"], [])
                self.assertEqual(ev.last_stats["kept_overlap_prefill_time_excl_ref_s"],
                                 ev.last_stats["prefill_time"] - ev.last_stats["kept_overlap_ref_time_s"])
                for key in ("kept_overlap_jaccard_final", "kept_overlap_ref_kv_bytes",
                            "kept_overlap_retained_vision_tokens_per_head_ref"):
                    self.assertIsNone(ev.last_stats[key])

    def test_invalid_combinations_and_cli(self):
        invalid = ({}, {"kv_bits": 4}, {"kv_bits": 4, "kept_kv_bits": 4},
                   {"kept_kv_bits": 4}, {"kept_kv_bits": 4, "kept_kv_storage": "simulated"},
                   {**self.KIVI, "adaptive_pooling": True}, {**self.KIVI, "compression_method": "none"})
        for kw in invalid:
            with self.subTest(**kw), self.assertRaises(ValueError):
                self.evaluator(**kw, kept_overlap_diag=True)
        self.assertFalse(ovu.build_parser().parse_args(["--dataset", "videomme"]).kept_overlap_diag)
        args = ovu.build_parser().parse_args(["--dataset", "videomme", "--kv_bits", "16", "--kept_kv_bits", "4",
                                             "--kv_quantizer", "kivi", "--kept_overlap_diag"])
        self.assertTrue(args.kept_overlap_diag)
        # Explicit real minmax is also valid; auto minmax above is simulated and invalid.
        self.assertTrue(self.evaluator(kept_kv_bits=4, kept_kv_storage="real", kept_overlap_diag=True).kept_overlap_diag)


class TestOverlapIdentities(unittest.TestCase):
    def test_compression_schedule_mismatch_raises(self):
        indices = [torch.tensor([[0]])]
        for main, reference in ((None, indices), (indices, None)):
            with self.subTest(main=main):
                diag = KeptOverlapDiagnostic(1, 1, lambda: None)
                with self.assertRaisesRegex(RuntimeError, "compression schedule differs"):
                    diag.compress(main, lambda **kw: (diag.cache, reference), {})
        diag = KeptOverlapDiagnostic(1, 1, lambda: None)
        diag.compress(None, lambda **kw: (diag.cache, None), {})
        self.assertEqual(diag.rounds, [])

    def test_invalid_identity_contracts_raise(self):
        def diagnostic():
            diag = KeptOverlapDiagnostic(1, 1, lambda: None)
            diag.main_ids = [torch.tensor([[0, 1, 2]])]
            diag.reference_ids = [torch.tensor([[0, 1, 2]])]
            return diag

        valid = [torch.tensor([[0, 1]])]
        for main, reference, message in (([], valid, "layer count differs"),
                                         (valid, [], "layer count differs"),
                                         ([torch.tensor([[1, 0]])], valid, "sorted and unique"),
                                         (valid, [torch.tensor([[0, 0]])], "sorted and unique"),
                                         (valid, [torch.tensor([[0]])], "retained token shapes differ")):
            with self.subTest(message=message, main=main, reference=reference):
                diag = diagnostic()
                with self.assertRaisesRegex(RuntimeError, message):
                    diag.compress(main, lambda **kw: (diag.cache, reference), {})
        diag = diagnostic()
        layer = types.SimpleNamespace(head_layers=None, num_quant=lambda: 0, num_fp=lambda: 3)
        model = types.SimpleNamespace(model=lambda **kw: types.SimpleNamespace(past_key_values=kw["past_key_values"]))
        with self.assertRaisesRegex(RuntimeError, "candidate count differs"):
            diag.forward(model, torch.zeros(1, 1, 1), torch.zeros(3, 1, 1, dtype=torch.long), 3, 4,
                         types.SimpleNamespace(layers=[layer], sys_len=0))

    def test_jaccard_hand_checked(self):
        ref = [torch.tensor([[1, 2, 3], [10, 11, 12]]), torch.tensor([[1, 2], [5, 6]])]
        main = [torch.tensor([[2, 3, 4], [10, 13, 14]]), torch.tensor([[2, 1], [7, 8]])]
        mean, layers = jaccard_per_layer(ref, main)
        self.assertEqual(layers, [(2/4 + 1/5) / 2, (1 + 0) / 2])
        self.assertEqual(mean, sum(layers) / 2)
        empty = [torch.empty(2, 0, dtype=torch.long)]
        self.assertEqual(jaccard_per_layer(empty, empty), (1.0, [1.0]))
        self.assertEqual(jaccard_per_layer(empty, main[:1]), (0.0, [0.0]))

    def test_robust_ranking_all_rounds_one(self):
        # Reuse exactly the geometric-norm setup of test_every_compression_identical_when_ranking_is_robust.
        setup = fixtures.TestKeptKVCacheSelection()
        for mode in fixtures.MODES:
            with self.subTest(mode=mode[0]):
                cache = setup._cache(mode)
                diag = KeptOverlapDiagnostic(setup.L, setup.H, lambda: None)
                blocks = setup._blocks(4, robust=True)
                start = 0
                for index, (keys, values) in enumerate(blocks):
                    for layer in range(setup.L):
                        cache.update(keys[layer], values[layer], layer)

                    def forward(past_key_values, **kwargs):
                        for layer in range(setup.L):
                            past_key_values.update(keys[layer].clone(), values[layer].clone(), layer)
                        return types.SimpleNamespace(past_key_values=past_key_values)

                    n = keys.shape[3] - (setup.sys_len if index == 0 else 0)
                    diag.forward(types.SimpleNamespace(model=forward), torch.zeros(1, n, 1),
                                 torch.zeros(3, 1, n, dtype=torch.long), start, start + n, cache)
                    start += n
                    if index < len(blocks) - 1:
                        kw = setup._compress_kwargs(0.0)
                        idx = cache.compress_fp16(ovu.process_kv_cache, **kw)
                        diag.compress(idx, ovu.process_kv_cache, kw)
                self.assertEqual(diag.rounds, [1.0] * (len(blocks) - 1))
                self.assertEqual(diag.reference_count, setup.C * setup.T)
                # Independent forward storage, not a dequantized copy of the main stream.
                self.assertIsInstance(diag.cache, DynamicCache)
                self.assertNotEqual(diag.cache.layers[0].keys.data_ptr(), cache.layers[0].fp_k.data_ptr())

    def test_fp16_view_order_including_ragged_residual_and_kivi_leftovers(self):
        # Encode absolute IDs as constant value rows: lossless for KIVI and identity OSCAR, even after quantization.
        H, D, s, L = 2, 64, 3, 2
        for quantizer, bits in (("kivi", 4), ("oscar", 2)):
            with self.subTest(quantizer=quantizer):
                kw = dict(kivi_group_size=4) if quantizer == "kivi" else dict(
                    oscar_rot_k=torch.eye(D).repeat(L, 1, 1), oscar_rot_v=torch.eye(D).repeat(L, 1, 1),
                    oscar_clip_k=0, oscar_clip_v=0)
                cache = KeptKVCache(L, H, D, bits, s, quantizer=quantizer, recent_frames=2,
                                    fp_elem_bytes=4, use_flash=False, **kw)
                cache.token_per_frame = 2
                ids = torch.arange(8).expand(H, -1).clone()

                def append(start, end, first=False):
                    marker = torch.arange(start + 1, end + 1).float()
                    if first:
                        marker = torch.cat([torch.zeros(s), marker])
                    value = marker.view(1, 1, -1, 1).expand(1, H, -1, D).clone()
                    for layer in range(L):
                        cache.update(value.clone(), value.clone(), layer)

                def check():
                    view = cache.fp16_view()
                    for layer in view.layers:
                        actual = layer.values[0, :, s:, 0].round().long() - 1
                        self.assertTrue(torch.equal(actual, ids), (actual, ids))

                append(0, 8, first=True)
                check()
                cache.keep([ids] * L, recent_tokens=4)
                check()
                idx = torch.tensor([[0, 1, 4, 5, 6, 7], [0, 1, 2, 3, 6, 7]])
                cache.keep([idx] * L, recent_tokens=4)
                ids = ids.gather(-1, idx)
                self.assertIsNotNone(cache.layers[0].head_layers)
                check()
                append(8, 11)
                ids = torch.cat([ids, torch.arange(8, 11).expand(H, -1)], dim=-1)
                check()
                cache.finalize(2)
                check()
                if quantizer == "kivi":
                    # Different head boundaries; head 1 has one FP16 group leftover in addition to R=4.
                    self.assertEqual([h.num_fp() - s for h in cache.layers[0].head_layers], [7, 5])
                idx = torch.tensor([[0, 1, 4, 7, 8], [0, 2, 3, 7, 8]])
                cache.keep([idx] * L, recent_tokens=2)
                ids = ids.gather(-1, idx)
                check()
                append(11, 13)
                ids = torch.cat([ids, torch.arange(11, 13).expand(H, -1)], dim=-1)
                check()

    def test_summary_unequal_round_counts_and_no_compression(self):
        def row(video, rounds):
            return dict(video_name=video, kept_overlap_rounds=len(rounds), kept_overlap_jaccard_rounds=rounds,
                        kept_overlap_jaccard_final=rounds[-1] if rounds else None)

        summary = overlap_summary([row("a", [1, .5]), row("a", [1]), row("b", []), row("c", [1, .25, .75])])
        self.assertEqual(summary["n_questions_per_round"], [3, 2, 1])
        self.assertEqual(summary["mean_jaccard_per_round"], [1, .375, .75])
        self.assertEqual(summary["mean_jaccard_final"], .75)
        self.assertEqual(summary["min_jaccard_final"], .5)
        self.assertEqual(summary["per_video_mean_jaccard_final"], {"a": .75, "b": None, "c": .75})
        self.assertEqual(summary["mean_jaccard_final_per_video_mean"], .75)
        self.assertEqual(summary["mean_jaccard_per_round_by_video"], [1, .375, .75])
        self.assertEqual((summary["n_questions"], summary["n_videos"]), (4, 3))
        self.assertEqual(overlap_summary([])["n_questions"], 0)
        self.assertIsNone(overlap_summary([])["mean_jaccard_final_per_video_mean"])
        self.assertEqual(overlap_summary([])["mean_jaccard_per_round_by_video"], [])

    def test_summary_weights_videos_equally(self):
        def row(video, rounds):
            return dict(video_name=video, kept_overlap_rounds=len(rounds), kept_overlap_jaccard_rounds=rounds,
                        kept_overlap_jaccard_final=rounds[-1] if rounds else None)

        # Different question counts must not give video a more weight; c has no compression.
        summary = overlap_summary([row("a", [1, .5]), row("a", [1, .5]), row("b", [.25]), row("c", [])])
        self.assertEqual(summary["mean_jaccard_final"], 1.25 / 3)
        self.assertEqual(summary["mean_jaccard_final_per_video_mean"], .375)
        self.assertEqual(summary["mean_jaccard_per_round"], [.75, .5])
        self.assertEqual(summary["mean_jaccard_per_round_by_video"], [.625, .5])
        self.assertEqual(summary["n_questions_per_round"], [3, 2])
        self.assertEqual((summary["n_questions"], summary["n_videos"]), (4, 3))
        self.assertEqual(summary["per_video_mean_jaccard_final"], {"a": .5, "b": .25, "c": None})
        empty = overlap_summary([row("c", [])])
        self.assertIsNone(empty["mean_jaccard_final_per_video_mean"])
        self.assertEqual(empty["mean_jaccard_per_round_by_video"], [])


if __name__ == "__main__":
    unittest.main()
