"""
Tests for scripts/eval/submit_headmix_eval.sh (DRY_RUN in a scratch git repo: commands, order, refusals) and the
syntax of the head-wise mixed-precision sbatch files (docs/headmix.md)

    python -m pytest tests/test_headmix_submit.py -v
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPTS_EVAL = os.path.join(ROOT, "scripts", "eval")
SCRIPTS_CAL = os.path.join(ROOT, "scripts", "calibration")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS_CAL)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_headmix import TEST_TMP  # noqa: E402


class TestSubmitScripts(unittest.TestCase):
    def test_sbatch_syntax(self):
        for path in (
            os.path.join(SCRIPTS_CAL, "headmix_sensitivity.sbatch"),
            os.path.join(SCRIPTS_CAL, "headmix_assign.sbatch"),
            os.path.join(SCRIPTS_EVAL, "submit_headmix_eval.sh"),
            os.path.join(SCRIPTS_EVAL, "submit_headmix_sensitivity.sh"),
        ):
            subprocess.run(["bash", "-n", path], check=True)
        with open(os.path.join(SCRIPTS_CAL, "headmix_sensitivity.sbatch")) as f:
            text = f.read()
        for line in ("#SBATCH --array=0-15", "#SBATCH --gpus-per-task=1", "#SBATCH -p batch_ugrad",
                     "#SBATCH -t 02:00:00", "#SBATCH -o logs/headmix-sens-%A_%a.out"):
            self.assertIn(line, text)
        self.assertIn('if [[ "$task" == 0 && "${DUMP_EVICT:-1}" != 0 ]]', text)

    def test_assign_sbatch_one_cpu(self):
        """seraph limits jobs without a GPU to 1 CPU: the assign job asks for exactly that, 4G, one BLAS thread"""
        with open(os.path.join(SCRIPTS_CAL, "headmix_assign.sbatch")) as f:
            text = f.read()
        directives = [line for line in text.splitlines() if line.startswith("#SBATCH")]
        for line in ("#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1", "#SBATCH --mem-per-cpu=4G",
                     "#SBATCH -t 00:20:00"):
            self.assertIn(line, directives)
        self.assertFalse(any("gpu" in line for line in directives))
        self.assertIn("export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1", text)

    def _fake_sbatch(self, d):
        """A bin dir with an sbatch that logs its arguments and prints a growing job id like --parsable"""
        bindir = os.path.join(d, "bin")
        os.makedirs(bindir)
        path = os.path.join(bindir, "sbatch")
        with open(path, "w") as f:
            f.write('#!/usr/bin/env bash\n'
                    'n=$(( $(wc -l < "$SBATCH_LOG" 2>/dev/null || echo 0) + 1001 ))\n'
                    'echo "$n $*" >> "$SBATCH_LOG"\n'
                    'echo "$n;seraph"\n')
        os.chmod(path, 0o755)
        return bindir

    def test_stage1_submit(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, _ = self._repo(d)
            script = os.path.join(SCRIPTS_EVAL, "submit_headmix_sensitivity.sh")
            out = os.path.join(d, "res", "sensitivity")
            env = {**os.environ, "PYTHON_BIN": "/bin/true", "WT": repo, "OUT_DIR": out}
            res = subprocess.run(["bash", script], capture_output=True, text=True, env={**env, "DRY_RUN": "1",
                                                                                       "EXPECTED_SHA": sha})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("(stage1) sbatch --parsable --export=ALL scripts/calibration/headmix_sensitivity.sbatch", res.stdout)
            self.assertFalse(os.path.exists(os.path.join(repo, "logs")))  # DRY_RUN creates nothing
            log = os.path.join(d, "sbatch.log")
            env.update(PATH=self._fake_sbatch(d) + os.pathsep + os.environ["PATH"], SBATCH_LOG=log)
            res = subprocess.run(["bash", script], capture_output=True, text=True, env={**env, "EXPECTED_SHA": sha})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("STAGE1_JOB=1001", res.stdout)
            self.assertTrue(os.path.isdir(os.path.join(repo, "logs")))  # the -o directory, before sbatch
            with open(os.path.join(d, "res", "submitted_stage1_jobs.tsv")) as f:
                self.assertTrue(f.read().startswith(f"1001\tstage1\t{sha}"))
            res = subprocess.run(["bash", script], capture_output=True, text=True,
                                 env={**env, "EXPECTED_SHA": "0000000"})
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stderr)

    def _repo(self, d):
        repo = os.path.join(d, "wt")
        os.makedirs(os.path.join(repo, "vkv"))
        os.makedirs(os.path.join(repo, "scripts", "eval"))
        os.makedirs(os.path.join(repo, "scripts", "calibration"))
        with open(os.path.join(repo, "vkv", "qwen_inference_ovu.py"), "w") as f:
            f.write('parser.add_argument("--head_bits")\nparser.add_argument("--exclude_calibration_videos")\n')
        open(os.path.join(repo, "scripts", "eval", "eval_ovu_slurm.sbatch"), "w").close()
        for name in ("headmix_assign.sbatch", "headmix_sensitivity.sbatch"):
            open(os.path.join(repo, "scripts", "calibration", name), "w").close()
        shutil.copy(os.path.join(SCRIPTS_CAL, "headmix_assign.py"),
                    os.path.join(repo, "scripts", "calibration"))  # --check_report
        git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", repo], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "x"], check=True)
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        assign = os.path.join(d, "assign")
        os.makedirs(assign)
        for cfg in ("top25", "top50", "top75", "rand25", "rand50", "rand75"):
            open(os.path.join(assign, f"headmix_{cfg}.json"), "w").close()
        return repo, sha, assign

    def _submit(self, default_mode=False, **env):
        """submit_headmix_eval.sh with env; SHARD_MODE=multi unless given or default_mode (the script's default)"""
        base = {**os.environ, "PYTHON_BIN": sys.executable}
        base.pop("SHARD_MODE", None)
        if not default_mode:
            base["SHARD_MODE"] = "multi"
        return subprocess.run(["bash", os.path.join(SCRIPTS_EVAL, "submit_headmix_eval.sh")], capture_output=True,
                              text=True, check=False, env={**base, **env})

    def _cmds(self, stdout):
        return [line for line in stdout.splitlines() if " sbatch " in line]

    def test_dry_run_waves(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top50")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 4)
            order = [(re.search(r"--head_bits \S+/headmix_(\w+)\.json", c).group(1), re.search(r"DATASET=(\S+)", c).group(1))
                     for c in cmds]
            self.assertEqual(order, [("top50", "videomme"), ("top50", "mlvu"), ("rand50", "videomme"),
                                     ("rand50", "mlvu")])
            for c in cmds:
                for part in ("MODEL=Qwen/Qwen2-VL-7B-Instruct", "METHOD=infinipot-v", "BLOCK_SIZE=46",
                             "COMPRESS_FRAMES=34", "MAX_FRAMES=768", "--array=0 --ntasks=4 --gpus-per-task=1",
                             "-t 30:00:00", "scripts/eval/eval_ovu_slurm.sbatch --kv_bits mixed --head_bits",
                             ("--kivi_group_size 64 --oscar_rotation_dir /data/dlehddnjs245/projects/InfiniPot-V/"
                              ".claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/"
                              "mlvu_v8_t4096"),
                             ("--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 "
                              "--query_ratio 0.125 --tar_ratio 0.5"), f"_6k_pool_{sha}"):
                    self.assertIn(part, c)
                self.assertNotIn("--dependency", c)  # a single wave is not chained
                # MLVU: the 2,156 questions without the calibration videos; Video-MME: all 2,700
                self.assertEqual("--exclude_calibration_videos 8" in c, "DATASET=mlvu" in c)
            self.assertIn(f"EXP_TAG=headmix_top50_videomme_6k_pool_{sha}", cmds[0])
            self.assertIn(f"EXP_TAG=headmix_top50_mlvu2156_6k_pool_{sha}", cmds[1])
            self.assertNotIn("--kv_quantizer", res.stdout)
            # The table: wave, config, dataset, GPUs, shards, nice, dependency, EXP_TAG, job
            table = res.stdout[res.stdout.index("wave "):].splitlines()
            self.assertEqual(table[0].split(), ["wave", "config", "dataset", "GPUs", "shards", "nice", "dependency",
                                                "EXP_TAG", "job"])
            self.assertEqual(table[1].split()[:8], ["top50", "top50", "videomme", "4", "0-3/4", "-", "-",
                                                    f"headmix_top50_videomme_6k_pool_{sha}"])
            self.assertEqual(sum(int(r.split()[3]) for r in table[1:]), 16)

            # WAVE=all: top50 -> top25 -> top75, each after every job of the previous wave; entropy25 has no file
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            self.assertEqual([re.search(r"headmix_(\w+)\.json", c).group(1) for c in cmds][::2],
                             ["top50", "rand50", "top25", "rand25", "top75", "rand75"])
            self.assertIn("(entropy25) wave skipped: no ", res.stdout)
            for c in cmds[:4]:
                self.assertNotIn("--dependency", c)
            wave1 = ":".join(f"<headmix_{c}_{b}_6k_pool_{sha}>" for c in ("top50", "rand50")
                             for b in ("videomme", "mlvu2156"))
            for c in cmds[4:8]:
                self.assertIn(f"--dependency=afterany:{wave1} ", c)
            self.assertIn("--dependency=afterany:<headmix_top25_videomme", cmds[8])

            # Chained on stage 1: the assignment job first, the first wave afterok on it, files not required
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=os.path.join(d, "none"), DRY_RUN="1",
                               STAGE1_JOB="4242")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            self.assertIn("--dependency=afterok:4242 scripts/calibration/headmix_assign.sbatch", cmds[0])
            self.assertIn("--dependency=afterok:<assign> scripts/eval/eval_ovu_slurm.sbatch", cmds[1])
            self.assertEqual(len(cmds), 13)
            self.assertIn("(entropy25) wave skipped: assignment is written by the chained job", res.stdout)

    def test_entropy_wave(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            # Shortfall: WAVE=entropy25 skips (exit 0), WAVE=all runs the three waves
            with open(os.path.join(assign, "entropy25_report.json"), "w") as f:
                f.write('{\n "status": "shortfall",\n "n_candidates": 18\n}\n')
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(self._cmds(res.stdout), [])
            self.assertIn("fewer candidate heads than needed", res.stdout)
            os.remove(os.path.join(assign, "entropy25_report.json"))
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            self.assertNotEqual(res.returncode, 0)  # neither file nor report: an error when asked for
            # An assignment without a successful report: refused, under WAVE=all too, before anything is submitted
            open(os.path.join(assign, "headmix_entropy25.json"), "w").close()
            for wave in ("entropy25", "all"):
                res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE=wave)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("entropy25: invalid assignment: no report", res.stderr)
                self.assertEqual(self._cmds(res.stdout), [])
            # With a verified assignment: 2 runs (its random control is the top25 wave's rand25)
            self._entropy_assignment(d, assign)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 2)
            self.assertIn(f"EXP_TAG=headmix_entropy25_mlvu2156_6k_pool_{sha}", cmds[1])
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1")
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 14)
            self.assertIn("--dependency=afterany:<headmix_top75_videomme", cmds[12])

    def _entropy_assignment(self, d, assign, *extra):
        """headmix_assign.py --rule entropy on a synthetic stage-1 table (3 videos) -> its exit code"""
        import headmix_aggregate
        import headmix_assign
        from test_headmix_assign import _fake_shards
        sens = os.path.join(d, "sens")
        if not os.path.exists(os.path.join(sens, "sensitivity_table.csv")):
            _fake_shards(sens, ["v0", "v1", "v2"])
            headmix_aggregate.main(["--sens_dir", sens])
        return headmix_assign.main(["--table", os.path.join(sens, "sensitivity_table.csv"), "--out_dir", assign,
                                    "--rule", "entropy", "--num_videos", "3", *extra])

    def test_entropy_stale_assignment(self):
        """A successful assignment, then a failed rerun: the entropy25 wave must not run the old selection"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            self.assertEqual(self._entropy_assignment(d, assign), 0)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(len(self._cmds(res.stdout)), 2)
            with open(os.path.join(assign, "headmix_entropy25.json")) as f:
                old = f.read()
            with self.assertRaises(SystemExit):  # 3 of 8 videos: error report, file moved to .stale
                self._entropy_assignment(d, assign, "--num_videos", "8")
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no " + os.path.join(assign, "headmix_entropy25.json"), res.stderr)
            # The old file restored next to the error report: refused
            with open(os.path.join(assign, "headmix_entropy25.json"), "w") as f:
                f.write(old)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="entropy25")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid assignment", res.stderr)
            self.assertIn("status error", res.stderr)
            self.assertEqual(self._cmds(res.stdout), [])

    def test_chain_with_job_ids(self):
        """Real submission path with a fake sbatch: job ids parsed, each wave waits for all jobs of the previous
        one, finished runs skipped, manifest written, at most 16 GPUs per wave"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            os.makedirs(os.path.join(d, "rot"))
            done = os.path.join(repo, "results", "ovu", "Qwen2-VL-7B-Instruct",
                                f"headmix_rand25_mlvu2156_6k_pool_{sha}")
            os.makedirs(done)
            open(os.path.join(done, "results.json"), "w").close()
            log = os.path.join(d, "sbatch.log")
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, ROT_DIR=os.path.join(d, "rot"),
                               RESULTS=os.path.join(d, "res"), SBATCH_LOG=log,
                               PATH=self._fake_sbatch(d) + os.pathsep + os.environ["PATH"])
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(log) as f:
                calls = [line.split() for line in f]
            self.assertEqual([c[0] for c in calls], [str(1001 + i) for i in range(11)])  # 12 runs - 1 finished
            deps = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
            self.assertEqual(deps[:4], [None] * 4)
            self.assertEqual(deps[4:7], ["--dependency=afterany:1001:1002:1003:1004"] * 3)
            self.assertEqual(deps[7:], ["--dependency=afterany:1005:1006:1007"] * 4)
            for c in calls:
                self.assertIn("--ntasks=4", c)
            self.assertIn("already finished, skipped", res.stdout)
            with open(os.path.join(d, "res", "submitted_eval_jobs.tsv")) as f:
                rows = [line.rstrip("\n").split("\t") for line in f]
            self.assertEqual(len(rows), 11)
            self.assertEqual((rows[0][0], rows[0][1], rows[0][4]), ("1001", f"headmix_top50_videomme_6k_pool_{sha}",
                                                                    "top50"))

    def test_refusals(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(WT=repo, EXPECTED_SHA="0000000", ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stderr)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=os.path.join(d, "none"), DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("assignment missing", res.stderr)
            # A missing rand file is not an error: it is written with --rule random (DRY_RUN: printed only)
            os.remove(os.path.join(assign, "headmix_rand75.json"))
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top75")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"scripts/calibration/headmix_assign.py --rule random --out_dir {assign} --seed 0", res.stdout)
            self.assertFalse(os.path.exists(os.path.join(assign, "headmix_rand75.json")))
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top50")
            self.assertEqual(res.returncode, 0, res.stderr)  # only the wave's own files are needed
            with open(os.path.join(repo, "vkv", "qwen_inference_ovu.py"), "a") as f:
                f.write("# dirty\n")
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stderr)
            res = self._submit(WT=repo, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("EXPECTED_SHA", res.stderr)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top33")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("WAVE must be", res.stderr)

    def test_dep(self):
        """DEP: the first submitted wave's --dependency (entropy25 behind the top75 jobs, from a second worktree with
        the original RESULTS); later waves wait for the previous one; refused with STAGE1_JOB or malformed"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, _ = self._repo(d)
            results = os.path.join(d, "orig", "results", "headmix_20261117")
            assign = os.path.join(results, "assign")
            os.makedirs(assign)
            self._entropy_assignment(d, assign)
            # cwd is not the worktree: everything must run in WT
            res = subprocess.run(["bash", os.path.join(SCRIPTS_EVAL, "submit_headmix_eval.sh")], capture_output=True,
                                 text=True, cwd=d, env={**os.environ, "PYTHON_BIN": sys.executable, "WT": repo,
                                                        "SHARD_MODE": "multi",
                                                        "RESULTS": results, "EXPECTED_SHA": sha, "DRY_RUN": "1",
                                                        "WAVE": "entropy25", "DEP": "afterany:111:222:333"})
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 2)
            for c in cmds:
                self.assertIn("--dependency=afterany:111:222:333 ", c)
                self.assertIn(f"--head_bits {assign}/headmix_entropy25.json", c)
            self.assertIn(f"WT={repo}", res.stdout)
            # WAVE=all with DEP: wave 1 waits for DEP, wave 2 for wave 1
            for cfg in ("top25", "top50", "top75", "rand25", "rand50", "rand75"):
                open(os.path.join(assign, f"headmix_{cfg}.json"), "w").close()
            res = self._submit(WT=repo, RESULTS=results, EXPECTED_SHA=sha, DRY_RUN="1", DEP="afterok:9")
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 14)
            self.assertTrue(all("--dependency=afterok:9 " in c for c in cmds[:4]))
            self.assertIn("--dependency=afterany:<headmix_top50_videomme", cmds[4])
            # Without DEP no dependency on the first wave (unchanged)
            res = self._submit(WT=repo, RESULTS=results, EXPECTED_SHA=sha, DRY_RUN="1", WAVE="top50")
            self.assertFalse(any("--dependency" in c for c in self._cmds(res.stdout)))
            res = self._submit(WT=repo, RESULTS=results, EXPECTED_SHA=sha, DRY_RUN="1", DEP="afterok:9",
                               STAGE1_JOB="5")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("either STAGE1_JOB or DEP", res.stderr)
            for bad in ("111", "afterany:", "afterany:1;rm", "singleton"):
                res = self._submit(WT=repo, RESULTS=results, EXPECTED_SHA=sha, DRY_RUN="1", DEP=bad)
                self.assertNotEqual(res.returncode, 0, bad)
                self.assertIn("DEP must look like", res.stderr)
            # Real submission path: the manifest goes to the original RESULTS
            os.makedirs(os.path.join(d, "rot"))
            log = os.path.join(d, "sbatch.log")
            res = self._submit(WT=repo, RESULTS=results, EXPECTED_SHA=sha, WAVE="entropy25", DEP="afterany:7:8",
                               ROT_DIR=os.path.join(d, "rot"), SBATCH_LOG=log,
                               PATH=self._fake_sbatch(d) + os.pathsep + os.environ["PATH"])
            self.assertEqual(res.returncode, 0, res.stderr)
            with open(log) as f:
                self.assertTrue(all("--dependency=afterany:7:8" in line.split() for line in f))
            with open(os.path.join(results, "submitted_eval_jobs.tsv")) as f:
                self.assertEqual(len(f.readlines()), 2)

    def _fake_squeue(self, d):
        """squeue stub: -r prints $SQ_COUNT lines (the job count incl. array tasks), -o prints $SQ_NAMES ("id name")"""
        bindir = os.path.join(d, "sqbin")
        os.makedirs(bindir, exist_ok=True)
        path = os.path.join(bindir, "squeue")
        with open(path, "w") as f:
            f.write('#!/usr/bin/env bash\n'
                    'echo "$*" >> "$SQ_LOG"\n'
                    'if [[ " $* " == *" -r "* ]]; then for ((i = 0; i < SQ_COUNT; i++)); do echo "job $i"; done\n'
                    'else cat "$SQ_NAMES" 2>/dev/null; fi\n')
        os.chmod(path, 0o755)
        return bindir

    def test_single_dry_run(self):
        """SHARD_MODE=single (default): 4 single-GPU array tasks per run, TOTAL_SHARDS=4, rand runs without
        dependency, top / entropy25 afterok the assign job, nice by wave, entropy25 in WAVE=all, filters"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               ASSIGN_JOB="555")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            cfgs = [re.search(r"headmix_(\w+)\.json", c).group(1) for c in cmds]
            self.assertEqual(cfgs[::2], ["rand50", "top50", "rand25", "top25", "rand75", "top75", "entropy25"])
            self.assertEqual(cfgs[1::2], cfgs[::2])
            nice = {"rand50": 0, "top50": 0, "rand25": 1000, "top25": 1000, "rand75": 2000, "top75": 2000,
                    "entropy25": 3000}
            for c, cfg in zip(cmds, cfgs):
                self.assertIn("--array=0-3 --ntasks=1 --gpus-per-task=1 -t 30:00:00", c)
                self.assertIn(" TOTAL_SHARDS=4 sbatch ", c)
                self.assertIn(f"-J ipv-6k-headmix_{cfg}_", c)
                self.assertIn(f" --nice={nice[cfg]} ", c)
                self.assertNotIn("--ntasks=4", c)
                if cfg.startswith("rand"):
                    self.assertNotIn("--dependency", c)
                else:
                    self.assertIn("--dependency=afterok:555 scripts/eval/eval_ovu_slurm.sbatch", c)
                self.assertEqual("--exclude_calibration_videos 8" in c, "DATASET=mlvu" in c)
            table = res.stdout[res.stdout.index("wave "):].splitlines()
            self.assertEqual(table[1].split()[:8], ["top50", "rand50", "videomme", "4", "0-3/4", "0", "-",
                                                    f"headmix_rand50_videomme_6k_pool_{sha}"])
            self.assertEqual(table[3].split()[6], "afterok:555")
            # No assign job: the top files must exist; with one, an empty assignment dir is fine (rand written first)
            empty = os.path.join(d, "empty")
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=empty, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("assignment missing", res.stderr)
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=empty, DRY_RUN="1",
                               ASSIGN_JOB="555")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(len(self._cmds(res.stdout)), 14)
            self.assertIn("--rule random --out_dir", res.stdout)
            # Only the rand runs: no assign job, no top file needed
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=empty, DRY_RUN="1",
                               CONFIGS="rand50,rand25,rand75")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual([re.search(r"headmix_(\w+)\.json", c).group(1) for c in self._cmds(res.stdout)],
                             ["rand50", "rand50", "rand25", "rand25", "rand75", "rand75"])
            # Filters, NICE_STEP, CHAIN
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               CONFIGS="top25,rand50", BENCHES="mlvu", NICE_STEP="10")
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 2)
            self.assertTrue(all("DATASET=mlvu" in c for c in cmds))
            self.assertIn("headmix_rand50.json", cmds[0])
            self.assertIn("--nice=10 ", cmds[1])
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               ASSIGN_JOB="555", CHAIN="1", WAVE="all")
            cmds = self._cmds(res.stdout)
            wave1 = ":".join(f"<headmix_{c}_{b}_6k_pool_{sha}>" for c in ("rand50", "top50")
                             for b in ("videomme", "mlvu2156"))
            self.assertIn(f"--dependency=afterany:{wave1} ", cmds[4])  # rand25
            self.assertIn(f"--dependency=afterok:555,afterany:{wave1} ", cmds[6])  # top25
            # Chained on stage 1: assign job first, entropy25 included and chained on it
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=empty, DRY_RUN="1",
                               STAGE1_JOB="4242")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = self._cmds(res.stdout)
            self.assertIn("--dependency=afterok:4242 scripts/calibration/headmix_assign.sbatch", cmds[0])
            self.assertEqual(len(cmds), 15)
            self.assertNotIn("--dependency", cmds[1])
            self.assertIn("--dependency=afterok:<assign> ", cmds[3])
            self.assertIn("headmix_entropy25.json", cmds[-1])
            self.assertIn("--dependency=afterok:<assign> ", cmds[-1])
            # SHARDS_SUBSET: resubmit shards 0 and 2 of one run, still of 4 shards
            res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                               SHARDS_SUBSET="0,2", CONFIGS="top50", BENCHES="mlvu")
            cmds = self._cmds(res.stdout)
            self.assertEqual(len(cmds), 1)
            self.assertIn(" TOTAL_SHARDS=4 sbatch --parsable --export=ALL --array=0,2 --ntasks=1 ", cmds[0])
            table = res.stdout[res.stdout.index("wave "):].splitlines()
            self.assertEqual(table[1].split()[3:5], ["2", "0,2/4"])
            for bad in ({"SHARDS_SUBSET": "4"}, {"SHARDS_SUBSET": "0-2"}, {"SHARDS_SUBSET": "0", "SHARD_MODE": "multi"},
                        {"CONFIGS": "top33"}, {"BENCHES": "egoschema"}, {"SHARD_MODE": "both"},
                        {"DEP": "afterok:1?afterok:2"}, {"ASSIGN_JOB": "5", "STAGE1_JOB": "6"}, {"NICE_STEP": "-1"}):
                res = self._submit(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1",
                                   **bad)
                self.assertNotEqual(res.returncode, 0, bad)

    def test_single_cap_guard(self):
        """Real path with fake sbatch / squeue: runs submitted in priority order until MAX_JOBS (array tasks
        counted), queued names skipped, the same command repeated fills the queue; the rand files are written"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, _ = self._repo(d)
            assign = os.path.join(d, "assign-new")  # nothing yet: rand written here, the rest by the assign job
            os.makedirs(os.path.join(d, "rot"))
            log, sq_names = os.path.join(d, "sbatch.log"), os.path.join(d, "names")
            path = self._fake_sbatch(d) + os.pathsep + self._fake_squeue(d) + os.pathsep + os.environ["PATH"]
            env = dict(default_mode=True, WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, ROT_DIR=os.path.join(d, "rot"),
                       RESULTS=os.path.join(d, "res"), SBATCH_LOG=log, SQ_LOG=os.path.join(d, "sq.log"),
                       SQ_NAMES=sq_names, PATH=path)

            def calls():
                if not os.path.exists(log):
                    return []
                with open(log) as f:
                    return [line.split() for line in f]

            def tag(cfg, bench):
                return f"headmix_{cfg}_{bench}_6k_pool_{sha}"

            # First submit: 16 stage-1 tasks queued; assign (17) + rand50 x2 (25) + top50 videomme (29) fit
            with open(sq_names, "w") as f:
                f.write("900_[0-15] headmix-sens\n")
            res = self._submit(STAGE1_JOB="900", SQ_COUNT="16", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            c = calls()
            self.assertEqual(len(c), 4)
            self.assertIn("--dependency=afterok:900", c[0])
            names = [x[x.index("-J") + 1] for x in c[1:]]
            self.assertEqual(names, ["ipv-6k-" + tag("rand50", "videomme"), "ipv-6k-" + tag("rand50", "mlvu2156"),
                                     "ipv-6k-" + tag("top50", "videomme")])
            self.assertNotIn("--dependency=afterok:1001", c[1])
            self.assertIn("--dependency=afterok:1001", c[3])
            self.assertIn("NOT submitted (MAX_JOBS=32 reached, 29 jobs queued): " + tag("top50", "mlvu2156"),
                          res.stdout)
            self.assertIn("ASSIGN_JOB=1001", res.stdout)
            for p in (25, 50, 75):
                self.assertTrue(os.path.exists(os.path.join(assign, f"headmix_rand{p}.json")))
            # Re-run: the same queue, nothing fits; queued runs reported as such
            with open(sq_names, "w") as f:
                f.write("900_[0-15] headmix-sens\n1001 headmix-assign\n")
                for i, x in enumerate(c[1:], 2):
                    f.write(f"100{i}_[0-3] {x[x.index('-J') + 1]}\n")
            res = self._submit(ASSIGN_JOB="1001", SQ_COUNT="29", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(len(calls()), 4)
            self.assertIn(f"({tag('rand50', 'videomme')}) already queued as job 1002_[0-3], skipped", res.stdout)
            # The same with STAGE1_JOB: the queued assign job is reused, not submitted again
            res = self._submit(STAGE1_JOB="900", SQ_COUNT="29", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(len(calls()), 4)
            self.assertIn("job 1001 (headmix-assign) is already queued, reused", res.stdout)
            # Stage 1 done (16 tasks fewer): top50 mlvu, rand25 x2 fit (32), top25 videomme does not
            res = self._submit(ASSIGN_JOB="1001", SQ_COUNT="20", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            new = calls()[4:]
            self.assertEqual([x[x.index("-J") + 1] for x in new], ["ipv-6k-" + tag("top50", "mlvu2156"),
                                                                   "ipv-6k-" + tag("rand25", "videomme"),
                                                                   "ipv-6k-" + tag("rand25", "mlvu2156")])
            self.assertIn("--dependency=afterok:1001", new[0])
            self.assertIn("--nice=1000", new[1])
            self.assertNotIn("--dependency=afterok:1001", new[1])
            self.assertIn("NOT submitted", res.stdout)
            # The assign job has ended without assign_summary.csv: refused; with it and the files, no dependency
            with open(sq_names, "w") as f:
                f.write("")
            res = self._submit(ASSIGN_JOB="1001", SQ_COUNT="0", **env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no longer queued", res.stderr)
            open(os.path.join(assign, "assign_summary.csv"), "w").close()
            res = self._submit(ASSIGN_JOB="1001", SQ_COUNT="0", **env)
            self.assertIn("assignment missing", res.stderr)  # top files are not there
            for cfg in ("top25", "top50", "top75"):
                open(os.path.join(assign, f"headmix_{cfg}.json"), "w").close()
            res = self._submit(ASSIGN_JOB="1001", SQ_COUNT="0", CONFIGS="top75", BENCHES="videomme", **env)
            self.assertEqual(res.returncode, 0, res.stderr)
            last = calls()[-1]
            self.assertFalse(any(a.startswith("--dependency") for a in last))
            self.assertIn("--nice=2000", last)
            with open(os.path.join(d, "res", "submitted_eval_jobs.tsv")) as f:
                rows = [line.rstrip("\n").split("\t") for line in f]
            self.assertEqual(len(rows), 7)
            self.assertEqual(rows[0][5], "single:0-3")

    def test_eval_sbatch_total_shards(self):
        """scripts/eval/eval_ovu_slurm.sbatch honors a pre-set TOTAL_SHARDS (shard = array task id x workers + worker);
        unset: the old array-count x workers split; the last shard merges"""
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            sub = os.path.join(d, "submit")
            os.makedirs(os.path.join(sub, "vkv"))
            os.makedirs(os.path.join(sub, "scripts", "eval"))
            os.makedirs(os.path.join(sub, "scripts", "setup"))
            for name in ("env.sh", os.path.join("vkv", "qwen_inference_ovu.py"),
                         os.path.join("scripts", "eval", "merge_shards.py")):
                open(os.path.join(sub, name), "w").close()
            with open(os.path.join(sub, "scripts", "setup", "resolve_model.sh"), "w") as f:
                f.write("export MODEL_PATH=/stub/model\n")
            with open(os.path.join(SCRIPTS_EVAL, "eval_ovu_slurm.sbatch")) as f:
                text = f.read()
            self.assertIn("export TMPDIR=/data/dlehddnjs245/tmp/slurm-", text)
            script = os.path.join(sub, "job.sbatch")
            with open(script, "w") as f:
                f.write(text.replace("/data/dlehddnjs245/tmp/slurm-", os.path.join(d, "tmp-slurm-")))
            bindir = os.path.join(d, "bin")
            os.makedirs(bindir)
            stubs = {
                # srun: run the worker command once per task with SLURM_PROCID
                "srun": 'n=1; while (($#)) && [[ "$1" != bash ]]; do [[ "$1" == --ntasks=* ]] && n=${1#--ntasks=}; '
                        'shift; done\nfor ((i = 0; i < n; i++)); do SLURM_PROCID=$i "$@" || exit 1; done\n',
                # python: the eval writes its shard's results.json, merge_shards.py marks the run merged
                "python": 'if [[ "$1" == "-m" && "$2" == "vkv.qwen_inference_ovu" ]]; then shift 2\n'
                          '  while (($#)); do case "$1" in --num_shards) n=$2 ;; --shard_index) i=$2 ;; esac; shift; done\n'
                          '  s=$(printf "shard_%02d_of_%02d" "$i" "$n"); mkdir -p "$RUN_DIR/shards/$s"\n'
                          '  echo "$s" >> "$RUN_DIR/ran"; echo {} > "$RUN_DIR/shards/$s/results.json"\n'
                          'elif [[ "$1" == scripts/eval/merge_shards.py ]]; then echo merged > "$2/merged"; fi\n',
            }
            for name, body in stubs.items():
                with open(os.path.join(bindir, name), "w") as f:
                    f.write("#!/usr/bin/env bash\n" + body)
                os.chmod(os.path.join(bindir, name), 0o755)

            def job(tag, task, count, workers, total=None, task_min=0):
                env = {k: v for k, v in os.environ.items() if k not in ("TOTAL_SHARDS", "SHARD_OFFSET")}
                env.update(SLURM_SUBMIT_DIR=sub, SLURM_JOB_ID="5", SLURM_ARRAY_TASK_ID=str(task),
                           SLURM_ARRAY_TASK_MIN=str(task_min), SLURM_ARRAY_TASK_COUNT=str(count),
                           SLURM_NTASKS=str(workers), PYTHON_BIN=os.path.join(bindir, "python"), EXP_TAG=tag,
                           MODEL="Qwen/Qwen2-VL-7B-Instruct", PATH=bindir + os.pathsep + os.environ["PATH"])
                if total is not None:
                    env["TOTAL_SHARDS"] = str(total)
                res = subprocess.run(["bash", script], capture_output=True, text=True, cwd=sub, env=env)
                run_dir = os.path.join(sub, "results", "ovu", "Qwen2-VL-7B-Instruct", tag)
                ran = []
                if os.path.exists(os.path.join(run_dir, "ran")):
                    with open(os.path.join(run_dir, "ran")) as f:
                        ran = f.read().split()
                return res, ran, os.path.exists(os.path.join(run_dir, "merged"))

            # --array=0,2 with TOTAL_SHARDS=4: task 2 runs shard 2 of 4 (not 2 of 2), no merge yet
            res, ran, merged = job("subset", 2, 2, 1, total=4)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((ran, merged), (["shard_02_of_04"], False))
            self.assertIn("shards 2..2 of 4", res.stdout)
            for task in (0, 1, 3):
                res, ran, merged = job("subset", task, 4, 1, total=4)
            self.assertEqual((sorted(ran), merged), ([f"shard_{i:02d}_of_04" for i in range(4)], True))
            # Unset: the old behaviour (array of 2 -> 2 shards; one task x 4 workers -> 4 shards, merged)
            res, ran, _ = job("old", 2, 2, 1)
            self.assertEqual(ran, ["shard_02_of_02"])  # the wrong shard a subset would get without TOTAL_SHARDS
            res, ran, merged = job("multi", 0, 1, 4)
            self.assertEqual((ran, merged), ([f"shard_{i:02d}_of_04" for i in range(4)], True))
            # A task outside TOTAL_SHARDS, or a malformed value: refused before any shard runs
            for total, task in ((4, 4), ("x", 0), (0, 0)):
                res, ran, _ = job(f"bad{total}", task, 1, 1, total=total)
                self.assertNotEqual(res.returncode, 0)
                self.assertEqual(ran, [])
                self.assertIn("TOTAL_SHARDS=", res.stderr)

    def _assign_job(self, d, sens, assign, **env):
        """scripts/calibration/headmix_assign.sbatch run as SLURM would (no sbatch): a scratch submit dir with the real
        headmix_assign.py, a headmix_aggregate.py stub that only logs its call, TMPDIR moved off /data"""
        sub = os.path.join(d, "submit")
        os.makedirs(os.path.join(sub, "scripts", "calibration"), exist_ok=True)
        open(os.path.join(sub, "env.sh"), "w").close()
        shutil.copy(os.path.join(SCRIPTS_CAL, "headmix_assign.py"), os.path.join(sub, "scripts", "calibration"))
        with open(os.path.join(sub, "scripts", "calibration", "headmix_aggregate.py"), "w") as f:
            f.write("import sys\nopen(sys.argv[0] + '.called', 'w').write(' '.join(sys.argv[1:]))\n")
        with open(os.path.join(SCRIPTS_CAL, "headmix_assign.sbatch")) as f:
            text = f.read()
        self.assertIn("export TMPDIR=/data/dlehddnjs245/tmp/slurm-", text)
        script = os.path.join(sub, "job.sbatch")
        with open(script, "w") as f:
            f.write(text.replace("/data/dlehddnjs245/tmp/slurm-", os.path.join(d, "tmp-slurm-")))
        res = subprocess.run(["bash", script], capture_output=True, text=True, cwd=sub, env={
            **os.environ, "SLURM_SUBMIT_DIR": sub, "SLURM_JOB_ID": "77", "PYTHON_BIN": sys.executable,
            "SENS_DIR": sens, "ASSIGN_DIR": assign, **env})
        return res, os.path.exists(os.path.join(sub, "scripts", "calibration", "headmix_aggregate.py.called"))

    def test_assign_entropy_only(self):
        """ENTROPY_ONLY=1: no aggregation, no top / rand files, only the entropy rule on the existing table"""
        import headmix_aggregate
        from test_headmix_assign import _fake_shards
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            sens, assign = os.path.join(d, "sens"), os.path.join(d, "assign")
            res, called = self._assign_job(d, sens, assign, ENTROPY_ONLY="1")
            self.assertNotEqual(res.returncode, 0)  # no table yet
            self.assertIn("ENTROPY_ONLY: no", res.stderr)
            self.assertFalse(called)
            _fake_shards(sens, [f"v{i}" for i in range(8)])
            headmix_aggregate.main(["--sens_dir", sens])
            os.makedirs(assign)
            with open(os.path.join(assign, "headmix_entropy25.json"), "w") as f:
                f.write("{}")  # the old chain's (filtered-rule) file
            res, called = self._assign_job(d, sens, assign, ENTROPY_ONLY="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse(called)
            self.assertEqual(sorted(os.listdir(assign)), ["entropy25_heads.csv", "entropy25_report.json",
                                                          "headmix_entropy25.json", "headmix_entropy25.json.stale"])
            import headmix_assign
            self.assertEqual(headmix_assign.check_report(os.path.join(assign, "entropy25_report.json"),
                                                         os.path.join(assign, "headmix_entropy25.json")), "")
            # Without ENTROPY_ONLY the aggregator runs first (stubbed here) and the six files are written too
            res, called = self._assign_job(d, sens, assign)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(called)
            self.assertTrue(os.path.exists(os.path.join(assign, "headmix_top25.json")))


if __name__ == "__main__":
    unittest.main()
