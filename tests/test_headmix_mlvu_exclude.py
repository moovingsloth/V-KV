"""
Tests for --exclude_calibration_videos (MLVU 2,174 -> 2,156: the 8 OSCAR calibration videos left out) on a synthetic
MLVU-shaped dataset: the selection is oscar_calibrate.pick_videos, exactly those videos' questions go, every other
question stays in its shard and order, and the excluded videos are recorded in results.json / accuracy.json

    python -m pytest tests/test_headmix_mlvu_exclude.py -v
"""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vkv.qwen_inference_ovu import (build_parser, calibration_exclusion, calibration_items, exclude_videos,  # noqa: E402
                                save_results, shard_by_video, summarize_results, video_key)
from test_headmix import TEST_TMP  # noqa: E402

# MLVU task folders (dataset_utils names the task by the json file without its number)
TASK_DIRS = ["1_plotQA", "2_needle", "3_ego", "4_count", "5_order", "6_anomaly_reco", "7_topic_reasoning"]


def mlvu_like(root="/data/MLVU", videos_per_task=5, seed=0):
    """Samples shaped like dataset_utils._load_mlvu_format: 1-3 questions per video, tasks in a non-sorted order"""
    import random
    rng = random.Random(seed)
    data = []
    for task_dir in ["3_ego", "1_plotQA", "7_topic_reasoning", "2_needle", "6_anomaly_reco", "5_order", "4_count"]:
        task = task_dir.split("_", 1)[1]
        for v in range(videos_per_task):
            name = f"{task}_{v}.mp4"
            for q in range(rng.randint(1, 3)):
                data.append({"task_type": task, "video": os.path.join(root, "video", task_dir, name),
                             "video_name": name, "questions": f"q{q} of {name}", "question_id": f"{name}#{q}",
                             "answer": "A", "choices": ["a", "b"]})
    return data


def old_pick_videos(dataset, num_videos):
    """scripts/calibration/oscar_calibrate.py pick_videos as of 8c2a765 (the code that picked mlvu_v8_t4096's videos)"""
    by_task = {}
    for item in dataset.data:
        by_task.setdefault(item["task_type"], {}).setdefault(item["video"], item)
    queues = [list(by_task[t].values()) for t in sorted(by_task)]
    picked = []
    while len(picked) < num_videos and any(queues):
        for q in queues:
            if q and len(picked) < num_videos:
                picked.append(q.pop(0))
    return picked


class TestCalibrationExclusion(unittest.TestCase):
    def test_same_videos_as_pick_videos(self):
        from oscar_calibrate import pick_videos
        data = mlvu_like()
        dataset = types.SimpleNamespace(data=data)
        for n in (1, 7, 8, 15):
            with self.subTest(n=n):
                self.assertEqual(calibration_items(data, n), old_pick_videos(dataset, n))
                self.assertEqual(pick_videos(dataset, n), old_pick_videos(dataset, n))
        picked = calibration_items(data, 8)
        # One per task in sorted task order, the 8th wraps to the first task (anomaly_reco)
        self.assertEqual([it["task_type"] for it in picked],
                         ["anomaly_reco", "count", "ego", "needle", "order", "plotQA", "topic_reasoning",
                          "anomaly_reco"])
        self.assertEqual([it["video_name"] for it in picked][-2:], ["topic_reasoning_0.mp4", "anomaly_reco_1.mp4"])

    def test_exactly_the_calibration_questions_go(self):
        data = mlvu_like()
        keys, n_questions = calibration_exclusion(data, 8)
        calib = {video_key(it["video"]) for it in calibration_items(data, 8)}
        self.assertEqual(set(keys), calib)
        self.assertEqual(len(keys), 8)
        self.assertEqual(keys, sorted(keys))
        on_calib = [it for it in data if video_key(it["video"]) in calib]
        self.assertEqual(n_questions, len(on_calib))
        self.assertGreater(n_questions, 8)  # some calibration videos have several questions
        kept = exclude_videos(data, keys)
        self.assertEqual(len(kept), len(data) - n_questions)
        self.assertEqual(kept, [it for it in data if it not in on_calib])  # order kept
        self.assertFalse({video_key(it["video"]) for it in kept} & calib)

    def test_same_shards_and_order(self):
        """Exclusion after sharding: each shard is the baseline shard minus the calibration questions"""
        data = mlvu_like(videos_per_task=9)
        keys, n_questions = calibration_exclusion(data, 8)
        calib = set(keys)
        for num_shards in (1, 2, 4, 16):
            with self.subTest(num_shards=num_shards):
                total = 0
                for s in range(num_shards):
                    base = shard_by_video(data, num_shards, s)
                    run = exclude_videos(base, keys)
                    self.assertEqual(run, [it for it in base if video_key(it["video"]) not in calib])
                    total += len(run)
                self.assertEqual(total, len(data) - n_questions)

    def test_any_data_root(self):
        """Keys are <task dir>/<file>, so another data root (calibration machine vs eval machine) matches"""
        self.assertEqual(video_key("/old/root/MLVU/video/2_needle/needle_32.mp4"), "2_needle/needle_32.mp4")
        a, _ = calibration_exclusion(mlvu_like("/a/MLVU"), 8)
        b, _ = calibration_exclusion(mlvu_like("/b/x/MLVU"), 8)
        self.assertEqual(a, b)

    def test_checked_against_calibration_json(self):
        data = mlvu_like()
        picked = calibration_items(data, 8)
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            listed = [{"video": "/old/root/MLVU/video/" + video_key(it["video"]), "task_type": it["task_type"]}
                      for it in picked]
            with open(os.path.join(d, "calibration.json"), "w") as f:
                json.dump({"videos": listed}, f)
            keys, _ = calibration_exclusion(data, 8, d)
            self.assertEqual(len(keys), 8)
            listed[3]["video"] = "/old/root/MLVU/video/2_needle/needle_4.mp4"
            with open(os.path.join(d, "calibration.json"), "w") as f:
                json.dump({"videos": listed}, f)
            with self.assertRaisesRegex(ValueError, "calibration.json lists"):
                calibration_exclusion(data, 8, d)
        with self.assertRaisesRegex(ValueError, "only"):
            calibration_exclusion(mlvu_like(videos_per_task=1), 8)

    def test_cli_default_off(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["--dataset", "mlvu"]).exclude_calibration_videos, 0)
        self.assertEqual(parser.parse_args(["--dataset", "mlvu", "--exclude_calibration_videos", "8"])
                         .exclude_calibration_videos, 8)

    def test_in_experiment_config(self):
        from vkv.qwen_inference_ovu import OfflineVideoEval
        from test_quant_kv import tiny_qwen25vl
        ev = OfflineVideoEval("tiny/Qwen2.5-VL-tiny", model=tiny_qwen25vl(), processor=object(), kv_bits=4,
                              kv_quantizer="kivi", block_size=8, compress_frame_num=6)
        self.assertNotIn("excluded_videos", ev.experiment_config("mlvu"))
        ev.excluded = {"exclude_calibration_videos": 8, "excluded_videos": ["a/b.mp4"], "excluded_questions": 2}
        config = ev.experiment_config("mlvu")
        self.assertEqual((config["exclude_calibration_videos"], config["excluded_videos"],
                          config["excluded_questions"]), (8, ["a/b.mp4"], 2))

    def test_recorded_in_results_and_merge(self):
        data = mlvu_like()
        keys, n_questions = calibration_exclusion(data, 8)
        excluded = {"exclude_calibration_videos": 8, "excluded_videos": keys, "excluded_questions": n_questions}
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            run = os.path.join(d, "run")
            for s in range(2):
                rows = [{"task_type": it["task_type"], "is_correct": True}
                        for it in exclude_videos(shard_by_video(data, 2, s), keys)]
                config = {"dataset": "mlvu", **excluded}
                save_results(summarize_results(rows, "mlvu", config), "mlvu",
                             os.path.join(run, "shards", f"shard_{s:02d}_of_02"))
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval", "merge_shards.py"), run], check=True,
                           capture_output=True)
            with open(os.path.join(run, "accuracy.json")) as f:
                acc = json.load(f)
            self.assertEqual({k: acc[k] for k in excluded}, excluded)
            with open(os.path.join(run, "results.json")) as f:
                res = json.load(f)
            self.assertEqual(res["accuracy_statistics"]["total_questions"], len(data) - n_questions)
            self.assertEqual(res["experiment_config"]["excluded_videos"], keys)
            # Without the option accuracy.json has no such keys
            save_results(summarize_results([{"task_type": "t", "is_correct": True}], "mlvu", {}), "mlvu", d)
            with open(os.path.join(d, "accuracy.json")) as f:
                self.assertEqual(set(json.load(f)), {"t", "Acc", "git_commit", "git_dirty"})


if __name__ == "__main__":
    unittest.main()
