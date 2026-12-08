"""
Tests for the resume key of qwen_inference_ovu.evaluate_dataset (partial.jsonl): MLVU repeats a question's text on a
video with other candidates (ego Q950 / Q937), so (video_path, question) alone skipped one of them on resume.

    python -m unittest tests.test_resume_key -v

- Rows with question_id are matched by id, else by candidates; same text with another id / candidates still runs.
- Legacy rows (no question_id field) each stand for the first unmatched item with their (video_path, question).
- The MLVU loader carries question_id into the data items.
CPU only, no model.
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from vkv.dataset_utils import EvalDataset  # noqa: E402
from vkv.qwen_inference_ovu import finished_keys, is_finished, item_resume_key, resume_key  # noqa: E402

Q = "Where did I kept the brown packet?"


def _item(qid, choices, video="/v/ego_45.mp4", question=Q):
    return {"video": video, "questions": question, "question_id": qid, "choices": choices}


def _row(item, legacy=False):
    row = {"video_path": item["video"], "question": item["questions"], "choices": item["choices"]}
    if not legacy:
        row["question_id"] = item["question_id"]
    return row


def _pending(data, rows):
    done, legacy = finished_keys(rows)
    return [item["question_id"] for item in data if not is_finished(item, done, legacy)]


class TestResumeKey(unittest.TestCase):
    def setUp(self):
        self.a = _item("Q937", ["table", "sofa", "bag", "floor"])
        self.b = _item("Q950", ["shelf", "car", "drawer", "box"])
        self.other = _item("Q1", ["x", "y"], video="/v/ego_73.mp4", question="What did I put in the trash can?")
        self.data = [self.a, self.b, self.other]

    def test_key_uses_question_id_then_candidates(self):
        self.assertNotEqual(item_resume_key(self.a), item_resume_key(self.b))
        self.assertEqual(resume_key("v", "q", 7, ["a"]), resume_key("v", "q", "7", ["b"]))
        self.assertNotEqual(resume_key("v", "q", None, ["a", "b"]), resume_key("v", "q", None, ["a", "c"]))
        self.assertEqual(resume_key("v", "q", None, ["a", "b"]), resume_key("v", "q", None, ("a", "b")))
        self.assertEqual(resume_key("v", "q", None, "0.a, 1.b"), ("v", "q", "choices", "0.a, 1.b"))
        self.assertEqual(resume_key("v", "q"), ("v", "q"))

    def test_same_question_other_id_still_runs(self):
        self.assertEqual(_pending(self.data, [_row(self.a)]), ["Q950", "Q1"])
        self.assertEqual(_pending(self.data, [_row(self.b)]), ["Q937", "Q1"])
        self.assertEqual(_pending(self.data, [_row(r) for r in self.data]), [])

    def test_candidates_fallback_without_id(self):
        data = [{**item, "question_id": None} for item in self.data]
        rows = [_row(data[0])]
        done, legacy = finished_keys(rows)
        self.assertEqual([is_finished(item, done, legacy) for item in data], [True, False, False])

    def test_legacy_rows_cover_first_items_in_order(self):
        # Job 112736: Q937 finished, the run was resumed with the old key and skipped Q950
        self.assertEqual(_pending(self.data, [_row(self.a, legacy=True)]), ["Q950", "Q1"])
        both = [_row(self.a, legacy=True), _row(self.b, legacy=True), _row(self.other, legacy=True)]
        self.assertEqual(_pending(self.data, both), [])

    def test_legacy_and_new_rows_mixed(self):
        # Legacy Q937, then Q950 written by the fixed code: nothing left on that video
        rows = [_row(self.a, legacy=True), _row(self.b)]
        self.assertEqual(_pending(self.data, rows), ["Q1"])

    def test_mlvu_loader_keeps_question_id(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "json"))
            entries = [{"video": "ego_45.mp4", "duration": 10, "question": Q, "candidates": c, "answer": c[0],
                        "question_id": qid, "question_type": "ego"}
                       for qid, c in [("Q937", ["table", "sofa"]), ("Q950", ["shelf", "car"])]]
            with open(os.path.join(root, "json", "3_ego.json"), "w") as f:
                json.dump(entries, f)
            data = EvalDataset(root, "mlvu").data
        self.assertEqual([d["question_id"] for d in data], ["Q937", "Q950"])
        self.assertEqual(len({item_resume_key(d) for d in data}), 2)


if __name__ == "__main__":
    unittest.main()
