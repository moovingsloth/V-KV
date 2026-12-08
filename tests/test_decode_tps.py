"""
Tests for the decode speed fields (gen_tokens, decode_time_s, decode_tok_per_s per question; decode_* in efficiency)

    python -m pytest tests/test_decode_tps.py -v

- count_generated_tokens: up to and including the first EOS (int or list), stops before padding, pad == EOS id.
- tokens_per_second: timed tokens / decode_time_s, None for no timed token or a zero / missing time; _decode_stats:
  decode_timed_tokens defaults to gen_tokens.
- Efficiency aggregation: means skip missing / null values (partial.jsonl rows from before the fields), total rate is
  sum(decode_timed_tokens) / sum(decode_time_s) over rows with both, existing keys keep their values, efficiency.json
  of a resumed run.
- FirstTokenTimer timestamps only the first new token of model.generate.
- Tiny Qwen2.5-VL on CPU: the block path and model.generate path give the same tokens as before, and the fields count
  them (EOS included; model.generate times gen_tokens - 1 of them, a one-token answer has a null rate); --max_samples.
- scripts/analysis/compare_preds.py: matching by question_id / (video_name, question), --n, exit code (non-zero for differing
  answers, missing ids, nothing compared, fewer than --n compared).
- scripts/eval/smoke_decode_tps.sh rejects unsupported checkouts before environment setup, and validates the reference
  on the cluster (the checkout path survives source env.sh).
CPU only.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.qwen_inference_ovu import (  # noqa: E402
    EFFICIENCY_KEYS, FirstTokenTimer, OfflineVideoEval, build_parser, count_generated_tokens, decode_summary,
    save_results, summarize_results, tokens_per_second,
)

DECODE_SUMMARY_KEYS = ["decode_gen_tokens_mean", "decode_time_s_mean", "decode_tok_per_s_mean",
                       "decode_tok_per_s_total"]
TEST_TMP = os.environ.get("TMPDIR") or ROOT


class TestCountGeneratedTokens(unittest.TestCase):
    def test_eos_included(self):
        self.assertEqual(count_generated_tokens([5, 6, 2], eos_token_id=2), 3)
        self.assertEqual(count_generated_tokens([2], eos_token_id=2), 1)
        self.assertEqual(count_generated_tokens([5, 2, 7, 2], eos_token_id=2), 2)  # first EOS only

    def test_no_eos(self):
        self.assertEqual(count_generated_tokens([5, 6, 7], eos_token_id=2), 3)
        self.assertEqual(count_generated_tokens([5, 6, 7]), 3)
        self.assertEqual(count_generated_tokens([], eos_token_id=2), 0)

    def test_eos_list(self):
        self.assertEqual(count_generated_tokens([5, 9, 6], eos_token_id=[2, 9]), 2)

    def test_padding(self):
        self.assertEqual(count_generated_tokens([5, 6, 2, 0, 0], eos_token_id=2, pad_token_id=0), 3)
        # Padding without an EOS (e.g. a row cut short): stop before it
        self.assertEqual(count_generated_tokens([5, 6, 0, 0], eos_token_id=2, pad_token_id=0), 2)
        self.assertEqual(count_generated_tokens([0, 0], eos_token_id=2, pad_token_id=0), 0)

    def test_pad_is_eos(self):
        # Qwen2-VL: generation_config eos [151645, 151643], pad 151643; the first one is the real EOS
        self.assertEqual(count_generated_tokens([5, 151643, 151643], eos_token_id=[151645, 151643],
                                                pad_token_id=151643), 2)

    def test_tensor(self):
        self.assertEqual(count_generated_tokens(torch.tensor([5, 6, 2, 0]), eos_token_id=2, pad_token_id=0), 3)
        self.assertEqual(count_generated_tokens(torch.tensor([[5, 6, 7]]), eos_token_id=torch.tensor(7).item()), 3)


class TestTokensPerSecond(unittest.TestCase):
    def test_rate(self):
        self.assertAlmostEqual(tokens_per_second(2, 0.1), 20.0)

    def test_null(self):
        self.assertIsNone(tokens_per_second(0, 0.5))  # no timed token (one-token model.generate answer)
        self.assertIsNone(tokens_per_second(3, 0))
        self.assertIsNone(tokens_per_second(3, 0.0))
        self.assertIsNone(tokens_per_second(3, None))
        self.assertIsNone(tokens_per_second(None, 1.0))

    def test_decode_stats(self):
        self.assertEqual(OfflineVideoEval._decode_stats(4, 0.2),
                         {"gen_tokens": 4, "decode_timed_tokens": 4, "decode_time_s": 0.2,
                          "decode_tok_per_s": 4 / 0.2})
        stats = OfflineVideoEval._decode_stats(4, 0.2, 3)
        self.assertEqual((stats["gen_tokens"], stats["decode_timed_tokens"]), (4, 3))
        self.assertAlmostEqual(stats["decode_tok_per_s"], 3 / 0.2)
        stats = OfflineVideoEval._decode_stats(1, 0.01, 0)
        self.assertEqual((stats["gen_tokens"], stats["decode_timed_tokens"], stats["decode_time_s"]), (1, 0, 0.01))
        self.assertIsNone(stats["decode_tok_per_s"])


def _row(qid, duration="short", prefill=10.0, decode=0.2, correct=True, **decode_fields):
    """A partial.jsonl row; without decode_fields like one written before the decode speed fields"""
    return {"video_name": f"v{qid}", "question": f"q{qid}", "question_id": qid, "task_type": "t",
            "is_correct": correct, "duration": duration, "prefill_time": prefill, "decode_time": decode,
            "kv_bytes": 100, **decode_fields}


def _new_row(qid, gen_tokens, decode_time_s, timed_tokens=None, **kw):
    return _row(qid, **OfflineVideoEval._decode_stats(gen_tokens, decode_time_s, timed_tokens), **kw)


class TestDecodeSummary(unittest.TestCase):
    def test_means_and_total(self):
        rows = [_new_row("1", 2, 0.1), _new_row("2", 4, 0.4), _row("3"),  # old row: no fields
                _new_row("4", 3, 0.0)]  # zero time: null rate
        s = decode_summary(rows)
        self.assertEqual(list(s), DECODE_SUMMARY_KEYS)
        self.assertAlmostEqual(s["decode_gen_tokens_mean"], 3.0)  # (2 + 4 + 3) / 3
        self.assertAlmostEqual(s["decode_time_s_mean"], 0.5 / 3)
        self.assertAlmostEqual(s["decode_tok_per_s_mean"], (20.0 + 10.0) / 2)
        self.assertAlmostEqual(s["decode_tok_per_s_total"], 9 / 0.5)

    def test_null_values_skipped(self):
        rows = [_new_row("1", 2, 0.1), _new_row("2", 5, None)]
        s = decode_summary(rows)
        self.assertAlmostEqual(s["decode_gen_tokens_mean"], 3.5)
        self.assertAlmostEqual(s["decode_time_s_mean"], 0.1)
        self.assertAlmostEqual(s["decode_tok_per_s_mean"], 20.0)
        self.assertAlmostEqual(s["decode_tok_per_s_total"], 20.0)  # rows with both only

    def test_total_counts_timed_tokens(self):
        # model.generate rows: gen_tokens 3 / 1 with 2 / 0 timed tokens
        rows = [_new_row("1", 3, 0.1, timed_tokens=2), _new_row("2", 1, 0.02, timed_tokens=0)]
        s = decode_summary(rows)
        self.assertAlmostEqual(s["decode_gen_tokens_mean"], 2.0)
        self.assertAlmostEqual(s["decode_tok_per_s_mean"], 20.0)  # the one-token row has a null rate
        self.assertAlmostEqual(s["decode_tok_per_s_total"], 2 / 0.12)
        self.assertIsNone(decode_summary(rows[1:])["decode_tok_per_s_total"])

    def test_old_rows_only(self):
        self.assertEqual(decode_summary([_row("1"), _row("2")]), dict.fromkeys(DECODE_SUMMARY_KEYS))
        self.assertEqual(decode_summary([]), dict.fromkeys(DECODE_SUMMARY_KEYS))

    def test_efficiency_keeps_existing_keys(self):
        rows = [_new_row("1", 2, 0.1, prefill=10.0, decode=0.3), _row("2", "long", prefill=20.0, decode=0.1),
                _new_row("3", 4, 0.2, duration="long", prefill=30.0, decode=0.2)]
        eff = summarize_results(rows, "videomme", {})["efficiency"]
        overall = eff["overall"]
        self.assertEqual(list(overall), ["num_samples", "prefill_time", "decode_time", "kv_bytes"]
                         + DECODE_SUMMARY_KEYS)
        self.assertEqual(overall["num_samples"], 3)
        self.assertAlmostEqual(overall["prefill_time"], 20.0)
        self.assertAlmostEqual(overall["decode_time"], 0.2)
        self.assertAlmostEqual(overall["decode_tok_per_s_total"], 6 / 0.3)
        self.assertAlmostEqual(eff["long"]["decode_gen_tokens_mean"], 4.0)
        self.assertAlmostEqual(eff["long"]["prefill_time"], 25.0)
        self.assertIsNone(eff["medium"]["decode_tok_per_s_mean"])
        for key in DECODE_SUMMARY_KEYS:
            self.assertNotIn(key, EFFICIENCY_KEYS)

    def test_resumed_partial(self):
        """efficiency.json of a run resumed from a partial.jsonl written before the fields"""
        tmp = tempfile.mkdtemp(dir=TEST_TMP)
        try:
            with open(os.path.join(tmp, "partial.jsonl"), "w") as f:
                for r in (_row("1"), _row("2", "medium")):
                    f.write(json.dumps(r) + "\n")
            with open(os.path.join(tmp, "partial.jsonl")) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            rows.append(_new_row("3", 2, 0.25))
            save_results(summarize_results(rows, "videomme", {}), "videomme", tmp)
            with open(os.path.join(tmp, "efficiency.json")) as f:
                eff = json.load(f)
            self.assertAlmostEqual(eff["overall"]["decode_gen_tokens_mean"], 2.0)
            self.assertAlmostEqual(eff["overall"]["decode_tok_per_s_mean"], 8.0)
            self.assertAlmostEqual(eff["overall"]["decode_tok_per_s_total"], 8.0)
            self.assertAlmostEqual(eff["overall"]["prefill_time"], 10.0)
            self.assertIsNone(eff["medium"]["decode_time_s_mean"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestFirstTokenTimer(unittest.TestCase):
    def test_first_new_token_only(self):
        syncs = []
        timer = FirstTokenTimer(lambda: syncs.append(1))
        timer.put(torch.tensor([[1, 2, 3]]))  # prompt
        self.assertIsNone(timer.first_token_time)
        timer.put(torch.tensor([4]))
        first = timer.first_token_time
        self.assertIsNotNone(first)
        timer.put(torch.tensor([5]))
        timer.end()
        self.assertEqual(timer.first_token_time, first)
        self.assertEqual(len(syncs), 1)


class _Tokenizer:
    """decode returns the token ids, so a test sees exactly what was generated"""

    def __init__(self, eos_token_id):
        self.eos_token_id = eos_token_id

    def decode(self, ids, **kw):
        return json.dumps([int(t) for t in ids])


class _Processor:
    def __init__(self, eos_token_id):
        self.tokenizer = _Tokenizer(eos_token_id)

    def batch_decode(self, sequences, **kw):
        return [self.tokenizer.decode(s) for s in sequences]


class TestTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        from test_quant_kv import tiny_inputs, tiny_qwen25vl
        cls.Eval = OfflineVideoEval
        cls.model = tiny_qwen25vl()
        cls.tiny_inputs = staticmethod(tiny_inputs)

    def _evaluator(self, eos_token_id, max_gen=8):
        ev = self.Eval("tiny/Qwen2.5-VL-tiny", model=self.model, processor=_Processor(eos_token_id), kv_bits=16,
                       block_size=8, compress_frame_num=0, compression_method="none")
        ev.MAX_GEN_TOKENS = max_gen
        return ev

    def _reference_tokens(self, max_gen):
        """The block path's greedy loop, as before the decode speed fields (no EOS)"""
        from transformers import DynamicCache
        ev = self._evaluator(eos_token_id=-1)
        inputs, sys_len, T, frames = self.tiny_inputs(frames=12)
        ids = inputs["input_ids"]
        mask_idx = (ids[0] == self.model.config.video_token_id).nonzero(as_tuple=True)[0]
        inst = ids[0, mask_idx[-1] + 2:].shape[-1] + 1
        pkv, pos_full = ev._block_wise_prefill(inputs, ids, DynamicCache(), sys_len, inst, T,
                                               ids.shape[1] - sys_len - inst, frames)
        cur = ids[:, mask_idx[-1] + 1:]
        pos = (torch.arange(cur.shape[1]) + pos_full[0, 0, -1] + 1).view(1, 1, -1).expand(3, 1, -1)
        out_ids = []
        with torch.no_grad():
            for _ in range(max_gen):
                out = self.model(cur, past_key_values=pkv, position_ids=pos)
                pkv = out.past_key_values
                cur = out.logits[:, -1].argmax(-1, keepdim=True)
                out_ids.append(int(cur))
                pos = pos[:, :, -1:] + 1
        return out_ids

    def test_block_path(self):
        ref = self._reference_tokens(8)
        ev = self._evaluator(eos_token_id=-1)
        inputs = self.tiny_inputs(frames=12)[0]
        self.assertEqual(json.loads(ev.block_process(inputs)), ref)
        self.assertEqual(ev.last_stats["gen_tokens"], 8)
        self.assertEqual(ev.last_stats["decode_timed_tokens"], 8)
        self.assertGreater(ev.last_stats["decode_time_s"], 0)
        self.assertAlmostEqual(ev.last_stats["decode_tok_per_s"], 8 / ev.last_stats["decode_time_s"])
        for key in ("prefill_time", "decode_time", "total_frames", "token_per_frame", "compress_time_s"):
            self.assertIn(key, ev.last_stats)

        # EOS at its first occurrence: generation stops there and the EOS counts
        eos = ref[3]
        stop = ref.index(eos)
        ev = self._evaluator(eos_token_id=eos)
        self.assertEqual(json.loads(ev.block_process(self.tiny_inputs(frames=12)[0])), ref[:stop + 1])
        self.assertEqual(ev.last_stats["gen_tokens"], stop + 1)

    def _generate(self, max_gen):
        """(reference model.generate tokens, evaluator.generate tokens, its last_stats), no EOS / padding"""
        from transformers import BatchFeature
        inputs = self.tiny_inputs(frames=4)[0]
        cfg = self.model.generation_config
        saved = (cfg.eos_token_id, cfg.pad_token_id, cfg.do_sample)
        try:
            cfg.eos_token_id, cfg.pad_token_id, cfg.do_sample = None, None, False
            with torch.no_grad():
                ref = self.model.generate(**dict(inputs), max_new_tokens=max_gen)[0, inputs["input_ids"].shape[1]:]
            ev = self._evaluator(eos_token_id=-1, max_gen=max_gen)
            ev.last_stats = {}
            out = json.loads(ev.generate(BatchFeature(dict(inputs))))
            return ref.tolist(), out, ev.last_stats
        finally:
            cfg.eos_token_id, cfg.pad_token_id, cfg.do_sample = saved

    def test_generate_path(self):
        ref, out, stats = self._generate(6)
        self.assertEqual(out, ref)
        self.assertEqual(stats["gen_tokens"], 6)
        # The window opens at the first new token: only the other 5 forwards are timed
        self.assertEqual(stats["decode_timed_tokens"], 5)
        self.assertGreater(stats["decode_time_s"], 0)
        self.assertAlmostEqual(stats["decode_tok_per_s"], 5 / stats["decode_time_s"])

    def test_generate_path_one_token(self):
        ref, out, stats = self._generate(1)
        self.assertEqual(out, ref)
        self.assertEqual((stats["gen_tokens"], stats["decode_timed_tokens"]), (1, 0))
        self.assertIsNotNone(stats["decode_time_s"])
        self.assertIsNone(stats["decode_tok_per_s"])

    def test_max_samples_arg(self):
        args = build_parser().parse_args(["--dataset", "videomme"])
        self.assertEqual(args.max_samples, 0)
        args = build_parser().parse_args(["--dataset", "videomme", "--max_samples", "20"])
        self.assertEqual(args.max_samples, 20)


class TestComparePreds(unittest.TestCase):
    SCRIPT = os.path.join(ROOT, "scripts", "analysis", "compare_preds.py")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=TEST_TMP)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, rows):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return path

    def _run(self, *args):
        return subprocess.run([sys.executable, self.SCRIPT, *args], capture_output=True, text=True)

    @staticmethod
    def _pred(qid, answer, video="v", question=None, **kw):
        return {"question_id": qid, "video_name": video, "question": question or f"q{qid}",
                "predicted_answer": answer, **kw}

    def test_same(self):
        ref = self._write("ref.jsonl", [self._pred("1", "A"), self._pred("2", "B"), self._pred("3", "C")])
        new = self._write("new.jsonl", [self._pred("1", "A", decode_tok_per_s=10.0),
                                        self._pred("2", "B", decode_tok_per_s=20.0)])
        res = self._run("--new", new, "--ref", ref, "--n", "2")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("compared: 2", res.stdout)
        self.assertIn("differing: 0", res.stdout)
        self.assertIn("decode_tok_per_s mean (new): 15", res.stdout)

    def test_differ_and_missing(self):
        ref = self._write("ref.jsonl", [self._pred("1", "A"), self._pred("2", "B"), self._pred("3", "C")])
        new = self._write("new.jsonl", [self._pred("1", "A"), self._pred("2", "D"), self._pred("9", "A")])
        res = self._run("--new", new, "--ref", ref)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("compared: 2", res.stdout)
        self.assertIn("differing: 1", res.stdout)
        self.assertIn("2", res.stdout.split("differing ids:")[1].splitlines()[0])
        self.assertIn("missing in new", res.stdout)
        self.assertIn("decode_tok_per_s mean (new): n/a", res.stdout)

    def test_fallback_key(self):
        ref = self._write("ref.jsonl", [self._pred(None, "A", video="x", question="what?")])
        new = self._write("new.jsonl", [self._pred(None, "B", video="x", question="what?")])
        res = self._run("--new", new, "--ref", ref)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("compared: 1", res.stdout)
        self.assertIn("differing: 1", res.stdout)

    def _assert_fails(self, new_rows, ref_rows, *args, reason):
        res = self._run("--new", self._write("new.jsonl", new_rows), "--ref", self._write("ref.jsonl", ref_rows),
                        *args)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("result: FAIL", res.stdout)
        self.assertIn(reason, res.stdout)
        self.assertIn("differing: 0", res.stdout)

    def test_empty(self):
        self._assert_fails([], [], reason="no question compared")
        self._assert_fails([], [], "--n", "20", reason="no question compared")

    def test_disjoint(self):
        self._assert_fails([self._pred("1", "A")], [self._pred("2", "A")], reason="no question compared")

    def test_missing_ids(self):
        rows = [self._pred("1", "A"), self._pred("2", "B")]
        self._assert_fails(rows[:1], rows, reason="1 missing in new, 0 missing in ref")
        self._assert_fails(rows, rows[:1], reason="0 missing in new, 1 missing in ref")

    def test_fewer_than_n(self):
        rows = [self._pred("1", "A"), self._pred("2", "B")]
        self._assert_fails(rows, rows, "--n", "3", reason="2 compared < --n 3")
        # A truncated new file
        self._assert_fails(rows[:1], rows + [self._pred("3", "C")], "--n", "3", reason="1 compared < --n 3")
        res = self._run("--new", self._write("new.jsonl", rows), "--ref", self._write("ref.jsonl", rows),
                        "--n", "2")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("result: OK", res.stdout)


class TestSmokeScript(unittest.TestCase):
    def test_preflight_stops_before_gpu_use(self):
        """Missing references and unsupported checkouts fail without initializing a model or cluster caches."""
        tmp = tempfile.mkdtemp(dir=TEST_TMP)
        try:
            env = dict(os.environ, PYTHON_BIN=sys.executable, REF_DIR=tmp, EXP_TAG="test_smoke_path_check")
            res = subprocess.run(["bash", os.path.join(ROOT, "scripts", "eval", "smoke_decode_tps.sh")], env=env,
                                 capture_output=True, text=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        if os.path.realpath(ROOT).startswith("/data/dlehddnjs245/"):
            self.assertNotIn("path outside", res.stderr)
            self.assertIn("reference partial.jsonl not found", res.stderr)
        else:
            self.assertIn("path outside", res.stderr)
            self.assertNotIn("Permission denied", res.stderr)


if __name__ == "__main__":
    unittest.main()
