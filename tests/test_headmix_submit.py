"""
Tests for scripts/submit_headmix_eval.sh (DRY_RUN in a scratch git repo: commands, order, refusals) and the
syntax of the head-wise mixed-precision sbatch files (docs/headmix.md)

    python -m pytest tests/test_headmix_submit.py -v
"""

import os
import re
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
            f.write('parser.add_argument("--head_bits")\n')
        for name in ("eval_ovu_slurm.sbatch", "headmix_assign.sbatch", "headmix_sensitivity.sbatch"):
            open(os.path.join(repo, "scripts", name), "w").close()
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
                              text=True, check=False, env={**os.environ, "PYTHON_BIN": "/bin/true", **env})

    def test_dry_run(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            cmds = [line for line in res.stdout.splitlines() if " sbatch " in line]
            self.assertEqual(len(cmds), 12)
            order = [(re.search(r"DATASET=(\S+)", c).group(1), re.search(r"--head_bits \S+/headmix_(\w+)\.json", c).group(1))
                     for c in cmds]
            self.assertEqual(order, [(b, c) for c in ("top50", "rand50", "top25", "rand25", "top75", "rand75")
                                     for b in ("videomme", "mlvu")])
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
            self.assertIn(f"EXP_TAG=headmix_top50_videomme_6k_pool_{sha}", cmds[0])
            self.assertNotIn("--kv_quantizer", res.stdout)
            # Chained on stage 1: the assignment job first, files not required
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=os.path.join(d, "none"), DRY_RUN="1",
                               STAGE1_JOB="4242")
            self.assertEqual(res.returncode, 0, res.stderr)
            first = next(line for line in res.stdout.splitlines() if " sbatch " in line)
            self.assertIn("--dependency=afterok:4242 scripts/headmix_assign.sbatch", first)

    def test_refusals(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            repo, sha, assign = self._repo(d)
            res = self._submit(WT=repo, EXPECTED_SHA="0000000", ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stderr)
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=os.path.join(d, "none"), DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("assignment missing", res.stderr)
            with open(os.path.join(repo, "qwen_inference_ovu.py"), "a") as f:
                f.write("# dirty\n")
            res = self._submit(WT=repo, EXPECTED_SHA=sha, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stderr)
            res = self._submit(WT=repo, ASSIGN_DIR=assign, DRY_RUN="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("EXPECTED_SHA", res.stderr)


if __name__ == "__main__":
    unittest.main()
