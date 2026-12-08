"""Independent statistical references and fail-closed validation of paired benchmark inputs."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "paired_significance", Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "paired_significance.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class TestStatistics(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertEqual(stats.mcnemar_p(0, 0), 1.0)
        self.assertEqual(stats.mcnemar_p(5, 0), 2 / 2 ** 5)
        self.assertEqual(stats.mcnemar_p(0, 5), 2 / 2 ** 5)
        self.assertEqual(stats.mcnemar_p(30, 30), 1.0)

    def test_holm(self):
        values = stats.holm([0.01, 0.04, 0.03])
        for actual, expected in zip(values, [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(actual, expected)

    def test_cluster_interval(self):
        with patch.object(stats, "N_BOOT", 500):
            self.assertEqual(stats.cluster_bootstrap_ci([(0, 3)] * 3), (0.0, 0.0))
            self.assertEqual(stats.cluster_bootstrap_ci([(3, 3)] * 3), (100.0, 100.0))
            clusters = [(3, 3), (0, 3), (-3, 3)]
            self.assertEqual(stats.cluster_bootstrap_ci(clusters), stats.cluster_bootstrap_ci(clusters))
        for invalid in ([], [(0, 0)]):
            with self.assertRaises(ValueError):
                stats.cluster_bootstrap_ci(invalid)


class TestInputValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [
            dict(question_id=i, video_name=f"v{i // 3}", question=f"q{i}",
                 duration=("short", "medium", "long")[i // 3],
                 predicted_answer="A", ground_truth="A", is_correct=True)
            for i in range(9)
        ]
        (self.root / "accuracy.json").write_text(json.dumps(
            dict(average_acc=1.0, short=1.0, medium=1.0, long=1.0)))
        self.write_shard(0, self.rows)

    def write_shard(self, index, rows):
        path = self.root / "shards" / f"shard_{index}_of_2" / "partial.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def load(self):
        with patch.object(stats, "N_QUESTIONS", 9):
            return stats.load_run("test", str(self.root))

    def test_zero_id_and_identical_duplicate(self):
        # A text-keyed row and numeric ID 0 must remain distinct.
        self.rows[1].pop("question_id")
        self.write_shard(0, self.rows)
        self.write_shard(1, self.rows[:1])
        run = self.load()
        self.assertEqual(len(run["correct"]), 9)
        self.assertIn(("id", "0"), run["correct"])
        self.assertEqual(run["dups"], 1)

    def test_conflicting_predictions_rejected(self):
        self.write_shard(1, [dict(self.rows[0], predicted_answer="B", is_correct=False)])
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.load()

    def test_conflicting_ground_truth_rejected(self):
        self.write_shard(1, [dict(self.rows[0], ground_truth="B")])
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            self.load()

    def test_duration_coverage_rejected(self):
        self.rows[2]["duration"] = "medium"
        self.write_shard(0, self.rows)
        with self.assertRaisesRegex(ValueError, "short has 2 questions"):
            self.load()

    def test_accuracy_count_mismatch_rejected(self):
        (self.root / "accuracy.json").write_text(json.dumps(
            dict(average_acc=8 / 9, short=1.0, medium=1.0, long=1.0)))
        with self.assertRaisesRegex(ValueError, "accuracy.json implies"):
            self.load()


if __name__ == "__main__":
    unittest.main()
