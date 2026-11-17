"""
Tests for scripts/submit_headmix_eval.sh (DRY_RUN in a scratch git repo: commands, order, refusals) and the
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
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, ROOT)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_headmix import TEST_TMP  # noqa: E402


class TestSubmitScripts(unittest.TestCase):
    def test_sbatch_syntax(self):
        for name in ("headmix_sensitivity.sbatch", "headmix_assign.sbatch", "submit_headmix_eval.sh",
                     "submit_headmix_sensitivity.sh"):
            subprocess.run(["bash", "-n", os.path.join(SCRIPTS, name)], check=True)
        with open(os.path.join(SCRIPTS, "headmix_sensitivity.sbatch")) as f:
            text = f.read()
        for line in ("#SBATCH --array=0-15", "#SBATCH --gpus-per-task=1", "#SBATCH -p batch_ugrad",
                     "#SBATCH -t 02:00:00", "#SBATCH -o logs/headmix-sens-%A_%a.out"):
            self.assertIn(line, text)
        self.assertIn('if [[ "$task" == 0 && "${DUMP_EVICT:-1}" != 0 ]]', text)

    def test_assign_sbatch_one_cpu(self):
        """seraph limits jobs without a GPU to 1 CPU: the assign job asks for exactly that, 4G, one BLAS thread"""
        with open(os.path.join(SCRIPTS, "headmix_assign.sbatch")) as f:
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
            script = os.path.join(SCRIPTS, "submit_headmix_sensitivity.sh")
            out = os.path.join(d, "res", "sensitivity")
            env = {**os.environ, "PYTHON_BIN": "/bin/true", "WT": repo, "OUT_DIR": out}
            res = subprocess.run(["bash", script], capture_output=True, text=True, env={**env, "DRY_RUN": "1",
                                                                                       "EXPECTED_SHA": sha})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("(stage1) sbatch --parsable --export=ALL scripts/headmix_sensitivity.sbatch", res.stdout)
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
        os.makedirs(os.path.join(repo, "scripts"))
        with open(os.path.join(repo, "qwen_inference_ovu.py"), "w") as f:
            f.write('parser.add_argument("--head_bits")\nparser.add_argument("--exclude_calibration_videos")\n')
        for name in ("eval_ovu_slurm.sbatch", "headmix_assign.sbatch", "headmix_sensitivity.sbatch"):
            open(os.path.join(repo, "scripts", name), "w").close()
        shutil.copy(os.path.join(SCRIPTS, "headmix_assign.py"), os.path.join(repo, "scripts"))  # --check_report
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

    def _submit(self, **env):
        return subprocess.run(["bash", os.path.join(SCRIPTS, "submit_headmix_eval.sh")], capture_output=True,
                              text=True, check=False, env={**os.environ, "PYTHON_BIN": sys.executable, **env})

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
                             "-t 30:00:00", "scripts/eval_ovu_slurm.sbatch --kv_bits mixed --head_bits",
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
            # The table: wave, config, dataset, GPUs, shards, EXP_TAG, job
            table = res.stdout[res.stdout.index("wave "):].splitlines()
            self.assertEqual(table[0].split(), ["wave", "config", "dataset", "GPUs", "shards", "EXP_TAG", "job"])
            self.assertEqual(table[1].split()[:6], ["top50", "top50", "videomme", "4", "4",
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
            self.assertIn("--dependency=afterok:4242 scripts/headmix_assign.sbatch", cmds[0])
            self.assertIn("--dependency=afterok:<assign> scripts/eval_ovu_slurm.sbatch", cmds[1])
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
            os.remove(os.path.join(assign, "headmix_rand75.json"))
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top75")
            self.assertIn("headmix_rand75.json", res.stderr)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1", WAVE="top50")
            self.assertEqual(res.returncode, 0, res.stderr)  # only the wave's own files are needed
            with open(os.path.join(repo, "qwen_inference_ovu.py"), "a") as f:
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
            res = subprocess.run(["bash", os.path.join(SCRIPTS, "submit_headmix_eval.sh")], capture_output=True,
                                 text=True, cwd=d, env={**os.environ, "PYTHON_BIN": sys.executable, "WT": repo,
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

    def _assign_job(self, d, sens, assign, **env):
        """scripts/headmix_assign.sbatch run as SLURM would (no sbatch): a scratch submit dir with the real
        headmix_assign.py, a headmix_aggregate.py stub that only logs its call, TMPDIR moved off /data"""
        sub = os.path.join(d, "submit")
        os.makedirs(os.path.join(sub, "scripts"), exist_ok=True)
        open(os.path.join(sub, "env.sh"), "w").close()
        shutil.copy(os.path.join(SCRIPTS, "headmix_assign.py"), os.path.join(sub, "scripts"))
        with open(os.path.join(sub, "scripts", "headmix_aggregate.py"), "w") as f:
            f.write("import sys\nopen(sys.argv[0] + '.called', 'w').write(' '.join(sys.argv[1:]))\n")
        with open(os.path.join(SCRIPTS, "headmix_assign.sbatch")) as f:
            text = f.read()
        self.assertIn("export TMPDIR=/data/dlehddnjs245/tmp/slurm-", text)
        script = os.path.join(sub, "job.sbatch")
        with open(script, "w") as f:
            f.write(text.replace("/data/dlehddnjs245/tmp/slurm-", os.path.join(d, "tmp-slurm-")))
        res = subprocess.run(["bash", script], capture_output=True, text=True, cwd=sub, env={
            **os.environ, "SLURM_SUBMIT_DIR": sub, "SLURM_JOB_ID": "77", "PYTHON_BIN": sys.executable,
            "SENS_DIR": sens, "ASSIGN_DIR": assign, **env})
        return res, os.path.exists(os.path.join(sub, "scripts", "headmix_aggregate.py.called"))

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
