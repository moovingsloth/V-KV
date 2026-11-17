"""
--answer_mode {letter,reason} and --max_new_tokens (dataset_utils.format_question / extract_answer /
extract_reason_answer, docs/quantonly.md)

    python -m pytest tests/test_answer_mode.py -v

- letter (default): the Video-MME prompt and the extraction are the ones before the option existed.
- reason: the prompt asks for a brief explanation that ends with "Answer: X"; the LAST "Answer: X" is the prediction,
  else the last standalone option letter, else None. Other datasets refuse reason.
- OfflineVideoEval / CLI: defaults unchanged (letter, 300 tokens, nothing new in the config); max_new_tokens bounds the
  generation of the block path; reason is recorded in the config.
CPU only.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_utils import (VIDEOMME_REASON_INSTRUCTION, extract_answer, extract_reason_answer,  # noqa: E402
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
        self.assertIn('"Answer: X"', prompt)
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
            "The car is blue in every shot.\nAnswer: B": "B",
            "A first guess would be A.\nAnswer: A\nWait, the last frame shows green.\nAnswer: C": "C",
            "answer: (D)": "D",
            "**Answer:** C": "C",
            "Answer: [B]": "B",
            "Answer:A": "A",
            # No "Answer: X": the last standalone option letter
            "A man drives a car; it is option C": "C",
            "Option B is right, because of the color.": "B",
            # Nothing usable
            "The car is blue.": None,
            "Answer: E": None,
            "": None,
        }
        for response, expected in cases.items():
            with self.subTest(response=response):
                self.assertEqual(extract_reason_answer(response), expected)
                self.assertEqual(extract_answer(response, "videomme", "reason"), expected)
        self.assertEqual(extract_answer("Answer: E", "egoschema", "reason"), "E")
        with self.assertRaises(ValueError):
            extract_answer("A", "videomme", "essay")


class TestEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen_inference_ovu import OfflineVideoEval
        from test_quant_kv import tiny_qwen25vl
        import test_force_keep as tfk
        cls.Eval, cls.model, cls.processor = OfflineVideoEval, tiny_qwen25vl(), tfk.fake_processor()

    def _make(self, **kw):
        kw = {"block_size": 8, "compress_frame_num": 6, "compression_method": "infinipot-v", **kw}
        return self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=self.processor, **kw)

    def test_defaults_and_config(self):
        ev = self._make()
        self.assertEqual((ev.answer_mode, ev.MAX_GEN_TOKENS), ("letter", 300))
        config = ev.experiment_config("videomme")
        self.assertNotIn("answer_mode", config)
        self.assertNotIn("max_new_tokens", config)
        ev = self._make(answer_mode="reason", max_new_tokens=512)
        config = ev.experiment_config("videomme")
        self.assertEqual((config["answer_mode"], config["max_new_tokens"]), ("reason", 512))
        self.assertEqual(self.Eval.MAX_GEN_TOKENS, 300)  # the class default is untouched
        for kw in ({"answer_mode": "essay"}, {"max_new_tokens": 0}):
            with self.assertRaises(ValueError):
                self._make(**kw)

    def test_max_new_tokens_bounds_generation(self):
        from test_quant_kv import tiny_inputs
        inputs = tiny_inputs(frames=12)[0]
        for n in (1, 5):
            ev = self._make(max_new_tokens=n)
            ev.block_process(dict(inputs))
            self.assertEqual(ev.last_stats["gen_tokens"], n)  # the fake tokenizer has no EOS

    def test_cli(self):
        from qwen_inference_ovu import build_parser
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertEqual((args.answer_mode, args.max_new_tokens), ("letter", 300))
        args = build_parser().parse_args(["--dataset", "videomme", "--answer_mode", "reason",
                                          "--max_new_tokens", "512"])
        self.assertEqual((args.answer_mode, args.max_new_tokens), ("reason", 512))
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--dataset", "videomme", "--answer_mode", "essay"])


if __name__ == "__main__":
    unittest.main()
