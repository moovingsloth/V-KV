"""
--answer_mode {letter,reason} and --max_new_tokens (dataset_utils.format_question / extract_answer /
extract_reason_answer, docs/quantonly.md)

    python -m pytest tests/test_answer_mode.py -v

- letter (default): the Video-MME prompt and the extraction are the ones before the option existed.
- reason (Dongwon 11/17 18:57): the prompt asks for the letter first, then why; the FIRST standalone option letter
  is the prediction, else None. Other datasets refuse reason.
- OfflineVideoEval / CLI: defaults unchanged (letter, 300 tokens, min 0, nothing new in the config); max_new_tokens
  bounds the generation of the block path; reason is recorded in the config.
- min_new_tokens (smoke 123685: Qwen2-VL-7B answered "C" + <|im_end|>, 2 tokens): the stop tokens are masked for the
  first N steps of the block path (and model.generate through StopTokenMask), so at least N tokens are generated; the
  attention sparsity recorder holds one step per generated token; 0 changes nothing.
CPU only.
"""

import os
import sys
import tempfile
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.dataset_utils import (VIDEOMME_REASON_INSTRUCTION, extract_answer, extract_reason_answer,  # noqa: E402
                           format_question)

ITEM = {"questions": "What color is the car?", "choices": ["A. Red", "B. Blue", "C. Green", "D. White"]}
LETTER_PROMPT = ("Question: What color is the car?\nOptions:\nA. Red\nB. Blue\nC. Green\nD. White\n"
                 "Respond with only the letter (A, B, C, or D) of the correct option.")


class TestFormatQuestion(unittest.TestCase):
    def test_letter_unchanged(self):
        self.assertEqual(format_question(ITEM, "videomme"), LETTER_PROMPT)
        self.assertEqual(format_question(ITEM, "videomme", "letter"), LETTER_PROMPT)
        self.assertEqual(format_question({"prompt": "p"}, "mlvu"), "p")

    def test_reason(self):
        prompt = format_question(ITEM, "videomme", "reason")
        self.assertTrue(prompt.startswith("Question: What color is the car?\nOptions:\nA. Red\n"))
        self.assertTrue(prompt.endswith(VIDEOMME_REASON_INSTRUCTION))
        self.assertNotIn("Respond with only the letter", prompt)
        self.assertTrue(prompt.endswith("Respond with the letter (A, B, C, or D) of the correct option first, then "
                                        "explain why it is the correct answer."))
        with self.assertRaises(NotImplementedError):
            format_question({"prompt": "p"}, "mlvu", "reason")
        with self.assertRaises(ValueError):
            format_question(ITEM, "videomme", "essay")


class TestExtract(unittest.TestCase):
    def test_letter_mode_unchanged(self):
        cases = {"A": "A", "(B)": "B", "C.": "C", "D": "D", "The answer is D": "D", "Answer: B": "B",
                 "A man drives the C car": "A", "none": None, "": None}
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(extract_answer(response, "videomme"), expected)
                self.assertEqual(extract_answer(response, "videomme", "letter"), expected)

    def test_reason_mode(self):
        cases = {
            "B. The car is blue in every shot.": "B",
            "(C) Because the last frame shows green.": "C",
            "**D**\nThe car is white.": "D",
            "Answer: A. The car is red.": "A",
            "B\n\nExplanation: option A is wrong because the car is not red.": "B",
            "The answer is C, since the car is green.": "C",
            # The first standalone letter, even if the text later names another one
            "A. Red. On second thought D.": "A",
            # Letters inside words do not count
            "Blue car, Dark road": None,
            "The car is blue.": None,
            "E": None,
            "": None,
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(extract_reason_answer(response), expected)
                self.assertEqual(extract_answer(response, "videomme", "reason"), expected)
        self.assertEqual(extract_answer("E. none", "egoschema", "reason"), "E")
        with self.assertRaises(ValueError):
            extract_answer("A", "videomme", "essay")


class TestEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        from test_quant_kv import tiny_qwen25vl
        import test_force_keep as tfk
        cls.Eval, cls.model, cls.processor = OfflineVideoEval, tiny_qwen25vl(), tfk.fake_processor()

    def _make(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=self.processor, **kw)

    def test_defaults_and_config(self):
        ev = self._make()
        self.assertEqual((ev.answer_mode, ev.MAX_GEN_TOKENS, ev.min_new_tokens), ("letter", 300, 0))
        config = ev.experiment_config("videomme")
        self.assertNotIn("answer_mode", config)
        self.assertNotIn("max_new_tokens", config)
        self.assertNotIn("min_new_tokens", config)
        ev = self._make(answer_mode="reason", max_new_tokens=512)
        config = ev.experiment_config("videomme")
        self.assertEqual((config["answer_mode"], config["max_new_tokens"]), ("reason", 512))
        self.assertEqual(self.Eval.MAX_GEN_TOKENS, 300)  # the class default is untouched
        self.assertNotIn("min_new_tokens", config)
        config = self._make(answer_mode="reason", max_new_tokens=512, min_new_tokens=128).experiment_config("videomme")
        self.assertEqual((config["max_new_tokens"], config["min_new_tokens"]), (512, 128))
        for kw in ({"answer_mode": "essay"}, {"max_new_tokens": 0}, {"min_new_tokens": -1},
                   {"max_new_tokens": 5, "min_new_tokens": 6}, {"min_new_tokens": 301}):
            with self.assertRaises(ValueError):
                self._make(**kw)

    def test_max_new_tokens_bounds_generation(self):
        from test_quant_kv import tiny_inputs
        inputs = tiny_inputs(frames=12)[0]
        for n in (1, 5):
            ev = self._make(max_new_tokens=n)
            ev.block_process(dict(inputs))
            self.assertEqual(ev.last_stats["gen_tokens"], n)  # the fake tokenizer has no EOS

    def _ids(self, **kw):
        """Generated ids and stats of the tiny model on tiny_inputs; eos: the fake tokenizer's EOS id"""
        from test_quant_kv import tiny_inputs
        import test_force_keep as tfk
        processor = tfk.fake_processor()
        processor.tokenizer.eos_token_id = kw.pop("eos", -1)
        ev = self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=processor,
                       **{"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw})
        ev.block_process(dict(tiny_inputs(frames=12)[0]))
        return ev, ev.last_generated_ids.tolist(), dict(ev.last_stats)

    def test_min_new_tokens_masks_stop_tokens(self):
        _, ids, _ = self._ids(max_new_tokens=6)
        self.assertEqual(len(ids), 6)
        # The first token made EOS: the turn ends after one token (smoke 123685's "C" + <|im_end|>)
        eos = ids[0]
        _, stopped, stats = self._ids(max_new_tokens=6, eos=eos)
        self.assertEqual((stopped, stats["gen_tokens"]), ([eos], 1))
        # min_new_tokens masks it: at least that many tokens, none of the first ones a stop token
        for n_min in (3, 6):
            with self.subTest(min_new_tokens=n_min):
                ev, forced, stats = self._ids(max_new_tokens=6, min_new_tokens=n_min, eos=eos)
                stop = ev.stop_token_ids()
                self.assertIn(eos, stop)
                self.assertGreaterEqual(stats["gen_tokens"], n_min)
                self.assertTrue(all(t not in stop for t in forced[:n_min]), forced)
                if forced[-1] == eos:
                    self.assertEqual(stats["gen_tokens"], len(forced))
        self.assertEqual(self._ids(max_new_tokens=6, min_new_tokens=6, eos=eos)[2]["gen_tokens"], 6)
        # min_new_tokens 0 (default) is the old loop
        self.assertEqual(self._ids(max_new_tokens=6, min_new_tokens=0, eos=eos)[1], [eos])

    def test_min_new_tokens_sparsity_steps(self):
        # The sparsity array holds one decode step per generated token
        import vkv.quant_kv as quant_kv
        _, ids, _ = self._ids(max_new_tokens=6)
        with tempfile.TemporaryDirectory() as d:
            try:
                _, forced, stats = self._ids(max_new_tokens=6, min_new_tokens=4, eos=ids[0],
                                             attn_sparsity_dir=os.path.join(d, "sp"))
            finally:
                quant_kv.set_attn_observer(None)
        self.assertGreaterEqual(stats["gen_tokens"], 4)
        self.assertEqual(stats["attn_sparsity_steps"], stats["gen_tokens"])

    def test_stop_token_ids_and_mask(self):
        from vkv.qwen_inference_ovu import StopTokenMask, mask_tokens
        vocab = {"<|im_end|>": 151645, "<|endoftext|>": 151643, "<|im_start|>": 151644}
        tok = types.SimpleNamespace(eos_token_id=151645, unk_token_id=None,
                                    convert_tokens_to_ids=lambda t: vocab.get(t))
        ev = self._make()
        ev.processor = types.SimpleNamespace(tokenizer=tok)
        self.assertTrue({151643, 151644, 151645} <= ev.stop_token_ids())
        logits = torch.zeros(2, 5)
        masked = mask_tokens(logits, [1, 3, 99, -1])
        self.assertTrue(torch.isinf(masked[:, [1, 3]]).all() and (masked[:, [0, 2, 4]] == 0).all())
        self.assertTrue((logits == 0).all())  # a copy
        proc = StopTokenMask(prompt_len=4, min_new_tokens=2, stop_ids=[1])
        self.assertTrue(torch.isinf(proc(torch.zeros(1, 5, dtype=torch.long), logits)[:, 1]).all())  # 1 new
        self.assertTrue((proc(torch.zeros(1, 6, dtype=torch.long), logits) == 0).all())  # 2 new: no mask

    def test_cli(self):
        from vkv.qwen_inference_ovu import build_parser
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertEqual((args.answer_mode, args.max_new_tokens, args.min_new_tokens), ("letter", 300, 0))
        args = build_parser().parse_args(["--dataset", "videomme", "--answer_mode", "reason",
                                          "--max_new_tokens", "512", "--min_new_tokens", "128"])
        self.assertEqual((args.answer_mode, args.max_new_tokens, args.min_new_tokens), ("reason", 512, 128))
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--dataset", "videomme", "--answer_mode", "essay"])


if __name__ == "__main__":
    unittest.main()
