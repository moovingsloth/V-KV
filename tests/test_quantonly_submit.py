"""
scripts/eval/submit_quantonly_eval.sh and scripts/analysis/check_ref_coverage.py (docs/quantonly.md)

    python -m pytest tests/test_quantonly_submit.py -v

The script only accepts /data/dlehddnjs245 (or /home/dlehddnjs245) paths. The test runs a copy whose
/data/dlehddnjs245 is rewritten to <scratch>/data/dlehddnjs245, with WT a scratch git repo there, a fake reference
run (results.json + retained_tokens/*.npz), fake rotations and PYTHON_BIN -> this interpreter; sbatch / squeue are
fake commands on PATH. Checked: DRY_RUN prints the 24 default commands with the expected flags and creates nothing;
SPARSITY=0, ANSWER_MODE / MAX_NEW_TOKENS, tok-fp16; reference coverage and refusals; a real submission with a fake
sbatch (manifest, done / queued shards skipped, MAX_JOBS cap).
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
SCRIPTS_ANALYSIS = os.path.join(ROOT, "scripts", "analysis")
sys.path.insert(0, SCRIPTS_ANALYSIS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from check_ref_coverage import coverage, main as coverage_main  # noqa: E402
from test_headmix import TEST_TMP  # noqa: E402

SCRIPT = os.path.join(SCRIPTS_EVAL, "submit_quantonly_eval.sh")
DATA = "/data/dlehddnjs245"
REF_REL = ("projects/InfiniPot-V-wt/eqtok-shardmerge/results/ovu/Qwen2-VL-7B-Instruct/"
           "eqtok1111b_vmme_6k_pool_fp16ref_46ffb8a")
ROT_REL = ("projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/"
           "Qwen2-VL-7B-Instruct/mlvu_v8_t4096")


def write_reference(run_dir, per_split=3, splits=("long", "short", "medium"), missing=()):
    """A merged FP16 reference run: results.json with per_split questions per duration and their dumps"""
    import json
    os.makedirs(os.path.join(run_dir, "retained_tokens"), exist_ok=True)
    rows = []
    for s, split in enumerate(splits):
        for q in range(per_split):
            qid = f"{s}{q:02d}-1"
            rows.append({"question_id": qid, "duration": split})
            if qid not in missing:
                open(os.path.join(run_dir, "retained_tokens", f"{qid}.npz"), "w").close()
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"results": rows}, f)
    return rows


class TestCheckRefCoverage(unittest.TestCase):
    def test_coverage(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            write_reference(d, missing=("001-1",))
            cov = coverage(d, ["long", "short"])
            self.assertEqual(cov["long"], {"questions": 3, "missing": ["001-1"]})
            self.assertEqual(cov["short"], {"questions": 3, "missing": []})
            self.assertEqual(coverage_main([d, "--durations", "short"]), 0)
            self.assertEqual(coverage_main([d, "--durations", "long,short"]), 1)
            self.assertEqual(coverage_main([d, "--durations", "short", "--expect_per_split", "900"]), 1)
            self.assertEqual(coverage_main([d, "--durations", "short", "--expect_per_split", "3"]), 0)
            self.assertEqual(coverage_main([os.path.join(d, "nope")]), 1)

    def test_unmerged_shards(self):
        import json
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as d:
            shard = os.path.join(d, "shards", "shard_00_of_01")
            os.makedirs(shard)
            with open(os.path.join(shard, "partial.jsonl"), "w") as f:
                f.write(json.dumps({"question_id": "a-1", "duration": "long"}) + "\n")
            os.makedirs(os.path.join(shard, "retained_tokens"))
            self.assertEqual(coverage(d, ["long"])["long"], {"questions": 1, "missing": ["a-1"]})


class TestSubmitQuantonly(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP)
        d = self.tmp.name
        self.data = os.path.join(d, DATA.lstrip("/"))
        self.wt = os.path.join(self.data, "projects/InfiniPot-V-wt/quantonly")
        os.makedirs(os.path.join(self.wt, "vkv"))
        os.makedirs(os.path.join(self.wt, "scripts", "eval"))
        os.makedirs(os.path.join(self.wt, "scripts", "analysis"))
        os.makedirs(os.path.join(self.wt, "configs", "layermix"))
        with open(os.path.join(self.wt, "vkv", "qwen_inference_ovu.py"), "w") as f:
            f.write("".join(f'parser.add_argument("{flag}")\n' for flag in (
                "--layer_bits", "--durations", "--force_keep_indices_from", "--attn_sparsity_dir", "--answer_mode",
                "--min_new_tokens")))
        open(os.path.join(self.wt, "scripts", "eval", "eval_ovu_slurm.sbatch"), "w").close()
        open(os.path.join(self.wt, "configs", "layermix", "red4_blue2.json"), "w").close()
        shutil.copy(os.path.join(SCRIPTS_ANALYSIS, "check_ref_coverage.py"),
                    os.path.join(self.wt, "scripts", "analysis"))
        with open(os.path.join(self.wt, ".gitignore"), "w") as f:
            f.write("results/\nlogs/\n")
        git = ["git", "-C", self.wt, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", self.wt], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "x"], check=True)
        self.sha = subprocess.run(["git", "-C", self.wt, "rev-parse", "--short", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
        venv_bin = os.path.join(self.data, "projects/InfiniPot-V-wt/dev-queue/.venv/bin")
        os.makedirs(venv_bin)
        os.symlink(sys.executable, os.path.join(venv_bin, "python"))
        os.makedirs(os.path.join(self.data, ROT_REL))
        self.ref = os.path.join(self.data, REF_REL)
        write_reference(self.ref)
        # The script with its /data/dlehddnjs245 paths moved under the scratch directory
        with open(SCRIPT) as f:
            text = f.read()
        self.assertIn('case "$v" in /data/dlehddnjs245/*|/home/dlehddnjs245/*) ;;', text)
        self.script = os.path.join(d, "submit_quantonly_eval.sh")
        with open(self.script, "w") as f:
            f.write(text.replace(DATA, self.data))
        self.bin = os.path.join(d, "bin")
        os.makedirs(self.bin)
        self.sbatch_log = os.path.join(d, "sbatch.log")
        self.squeue_out = os.path.join(d, "squeue.txt")
        open(self.squeue_out, "w").close()
        for name, body in (("sbatch", 'n=$(( $(wc -l < "$SBATCH_LOG" 2>/dev/null || echo 0) + 1001 ))\n'
                                      'echo "$n $*" >> "$SBATCH_LOG"\necho "$n;seraph"\n'),
                           ("squeue", 'if [[ " $* " == *" -o "* ]]; then cat "$SQUEUE_OUT"; '
                                      'else wc -l < "$SQUEUE_OUT" | xargs seq 1 2>/dev/null || true; fi\n')):
            path = os.path.join(self.bin, name)
            with open(path, "w") as f:
                f.write("#!/usr/bin/env bash\n" + body)
            os.chmod(path, 0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, fake_slurm=False, **env):
        base = {k: v for k, v in os.environ.items() if k not in (
            "VIRTUAL_ENV", "PYTHON_BIN", "CONDS", "SPLITS", "SPARSITY", "ANSWER_MODE", "MAX_NEW_TOKENS", "NICE",
            "MIN_NEW_TOKENS", "OUTPUT_DIR", "REF_DIR", "WT", "DRY_RUN", "TEST_ONLY", "SHARDS_SUBSET", "MAX_JOBS",
            "SMOKE", "SMOKE_SAMPLES", "LONG_SHARDS", "SHORT_SHARDS", "TIME_LIMIT")}
        base.update(EXPECTED_SHA=self.sha, EXPECT_PER_SPLIT="3", SBATCH_LOG=self.sbatch_log,
                    SQUEUE_OUT=self.squeue_out)
        # Most tests check the letter-mode commands: "" leaves --answer_mode / --max_new_tokens out
        # (test_dry_run_reason_default runs with both unset, the real defaults)
        base.update(ANSWER_MODE="", MAX_NEW_TOKENS="", SHORT_SHARDS="2")  # 2 short shards keep the fixtures small
        for k in env.pop("unset", ()):
            base.pop(k, None)
        if fake_slurm:
            base["PATH"] = self.bin + os.pathsep + base["PATH"]
        return subprocess.run(["bash", self.script], capture_output=True, text=True, check=False,
                              env={**base, **env})

    @staticmethod
    def _cmds(stdout):
        return [line for line in stdout.splitlines() if " sbatch " in line]

    def test_syntax(self):
        subprocess.run(["bash", "-n", SCRIPT], check=True)

    def test_dry_run_default(self):
        res = self._run(DRY_RUN="1", unset=("SHORT_SHARDS",))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("long: 3 reference questions, 0 without a retained_tokens dump", res.stdout)
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 30)
        out_dir = os.path.join(self.wt, "results", "quantonly_20261117")
        expected = {
            "tok-all4": "--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 --force_keep_indices_from "
                        f"{self.ref} ",
            "tok-all2": f"--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir {self.data}/{ROT_REL} "
                        f"--force_keep_indices_from {self.ref} ",
            "tok-red4_blue2": f"--kv_bits mixed --layer_bits {self.wt}/configs/layermix/red4_blue2.json "
                              f"--kivi_group_size 64 --oscar_rotation_dir {self.data}/{ROT_REL} "
                              f"--force_keep_indices_from {self.ref} ",
        }
        seen = []
        for cmd in cmds:
            m = re.match(r"\(qo-(\w+)-(tok-[\w]+)-(long|short)-(\d)of(\d)\) env ", cmd)
            self.assertIsNotNone(m, cmd)
            sha, cond, split, i, n = m.groups()
            seen.append((cond, split, int(i), int(n)))
            self.assertEqual(sha, self.sha)
            tag = f"quantonly_{cond}_vmme{split}_6k_pool_{self.sha}"
            run_dir = f"{out_dir}/Qwen2-VL-7B-Instruct/{tag}"
            for part in ("MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=46 "
                         "COMPRESS_FRAMES=34 MAX_FRAMES=768",
                         f"EXP_TAG={tag} OUTPUT_DIR={out_dir} TOTAL_SHARDS={n}",
                         f"PYTHON_BIN={self.data}/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python",
                         f"VIRTUAL_ENV={self.data}/projects/InfiniPot-V-wt/dev-queue/.venv",
                         f"sbatch --parsable --export=ALL --array={i} --ntasks=1 --gpus-per-task=1 -t 08:00:00",
                         f"-J qo-{self.sha}-{cond}-{split}-{i}of{n} --nice=0 scripts/eval/eval_ovu_slurm.sbatch",
                         "scripts/eval/eval_ovu_slurm.sbatch " + expected[cond],
                         "--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --query_ratio 0.125 "
                         f"--tar_ratio 0.5 --durations {split} --attn_sparsity_dir "
                         f"{run_dir}/attn_sparsity/shard_{int(i):02d}"):
                self.assertIn(part, cmd)
            self.assertTrue(cmd.endswith(f"/attn_sparsity/shard_{int(i):02d}"), cmd)
            self.assertNotIn("--answer_mode", cmd)
            self.assertNotIn("--max_new_tokens", cmd)
            self.assertNotIn("--mixed_2bit_quantizer", cmd)
            self.assertNotIn(" --kv_bits 2 --kv_quantizer kivi", cmd)
        self.assertEqual(seen, [(c, s, i, n) for c in ("tok-all4", "tok-all2", "tok-red4_blue2")
                                for s, n in (("long", 6), ("short", 4)) for i in range(n)])
        # DRY_RUN creates nothing
        self.assertFalse(os.path.exists(os.path.join(self.wt, "results")))
        self.assertFalse(os.path.exists(os.path.join(self.wt, "logs")))
        self.assertFalse(os.path.exists(self.sbatch_log))

    def test_dry_run_reason_default(self):
        # Dongwon 11/17 18:57: reason mode (letter first, then why) with 512 new tokens is the default, and at least
        # 128 (smoke 123685: Qwen2-VL-7B stopped after the letter); tagged reasonmin128, apart from the letter-only runs
        res = self._run(DRY_RUN="1", CONDS="tok-red4_blue2",
                        unset=("ANSWER_MODE", "MAX_NEW_TOKENS", "SHORT_SHARDS"))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 10)
        for c in cmds:
            self.assertTrue(c.endswith("--answer_mode reason --max_new_tokens 512 --min_new_tokens 128"), c)
            self.assertIn("_6k_pool_reasonmin128_", c)
            self.assertNotIn("_6k_pool_reason_", c)
            self.assertIn("-tok-red4_blue2-reasonmin128-", c)

    def test_min_new_tokens(self):
        res = self._run(DRY_RUN="1", ANSWER_MODE="reason", MAX_NEW_TOKENS="512", MIN_NEW_TOKENS="512",
                        CONDS="tok-all4", SPLITS="short")
        self.assertEqual(res.returncode, 0, res.stderr)
        for c in self._cmds(res.stdout):
            self.assertTrue(c.endswith("--max_new_tokens 512 --min_new_tokens 512"), c)
            self.assertIn("_6k_pool_reasonmin512_", c)
        # MIN_NEW_TOKENS="" or 0: the 9f490d7 commands (no --min_new_tokens, tag _reason)
        for m in ("", "0"):
            res = self._run(DRY_RUN="1", ANSWER_MODE="reason", MAX_NEW_TOKENS="512", MIN_NEW_TOKENS=m,
                            CONDS="tok-all4", SPLITS="short")
            for c in self._cmds(res.stdout):
                self.assertNotIn("--min_new_tokens", c)
                self.assertIn("_6k_pool_reason_", c)
        # letter mode leaves it out by default
        res = self._run(DRY_RUN="1", ANSWER_MODE="letter", CONDS="tok-all4", SPLITS="short", unset=("MIN_NEW_TOKENS",))
        self.assertFalse(any("--min_new_tokens" in c for c in self._cmds(res.stdout)))
        for env in ({"MIN_NEW_TOKENS": "x"}, {"MIN_NEW_TOKENS": "600", "MAX_NEW_TOKENS": "512"}):
            res = self._run(DRY_RUN="1", SPLITS="long", **env)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("MIN_NEW_TOKENS", res.stderr)

    def test_smoke(self):
        res = self._run(DRY_RUN="1", SMOKE="1", unset=("ANSWER_MODE", "MAX_NEW_TOKENS"))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 6)  # 3 conditions x 2 splits, one shard each
        for c in cmds:
            self.assertIn("TOTAL_SHARDS=1 ", c)
            self.assertIn("--array=0 ", c)
            self.assertIn("_6k_pool_reasonmin128_smoke_", c)
            self.assertRegex(c, r"-reasonmin128-smoke-(long|short)-0of1 ")
            self.assertTrue(c.endswith("--answer_mode reason --max_new_tokens 512 --min_new_tokens 128 "
                                       "--max_samples 2"), c)
        self.assertNotEqual(self._run(DRY_RUN="1", SMOKE="2").returncode, 0)

    def test_options(self):
        res = self._run(DRY_RUN="1", SPARSITY="0", CONDS="tok-all4", SPLITS="short")
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 2, res.stderr)
        self.assertFalse(any("--attn_sparsity_dir" in c for c in cmds))
        res = self._run(DRY_RUN="1", ANSWER_MODE="reason", MAX_NEW_TOKENS="512", CONDS="tok-red4_blue2",
                        SPLITS="long", LONG_SHARDS="3", NICE="5")
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 3, res.stderr)
        for i, c in enumerate(cmds):
            self.assertTrue(c.endswith(f"/attn_sparsity/shard_{i:02d} --answer_mode reason --max_new_tokens 512 "
                                       "--min_new_tokens 128"), c)
            self.assertIn(f"EXP_TAG=quantonly_tok-red4_blue2_vmmelong_6k_pool_reasonmin128_{self.sha} ", c)
            self.assertIn(f"-J qo-{self.sha}-tok-red4_blue2-reasonmin128-long-{i}of3 --nice=5 ", c)
        res = self._run(DRY_RUN="1", ANSWER_MODE="letter", CONDS="tok-all2", SPLITS="short")
        self.assertTrue(all(c.endswith("--answer_mode letter") for c in self._cmds(res.stdout)))
        self.assertIn(f"_vmmeshort_6k_pool_{self.sha} ", self._cmds(res.stdout)[0])
        # tok-fp16: no replay, so no reference needed
        shutil.rmtree(self.ref)
        res = self._run(DRY_RUN="1", CONDS="tok-fp16", SPLITS="short")
        cmds = self._cmds(res.stdout)
        self.assertEqual(len(cmds), 2, res.stderr)
        for c in cmds:
            self.assertIn("scripts/eval/eval_ovu_slurm.sbatch --kv_bits 16 --adaptive_pooling ", c)
            self.assertNotIn("--force_keep_indices_from", c)
        self.assertNotIn("coverage", res.stdout)
        # A replay condition without the reference: DRY_RUN notes it, a submission refuses
        res = self._run(DRY_RUN="1", CONDS="tok-all4", SPLITS="short")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("coverage not checked (DRY_RUN)", res.stdout)
        res = self._run(fake_slurm=True, CONDS="tok-all4", SPLITS="short")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("reference not found", res.stderr)

    def test_refusals(self):
        # A question of SPLITS without a reference dump
        os.remove(os.path.join(self.ref, "retained_tokens", "100-1.npz"))
        res = self._run(DRY_RUN="1")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("short: 3 reference questions, 1 without a retained_tokens dump (e.g. 100-1)", res.stdout)
        self.assertIn("does not cover the questions", res.stderr)
        self.assertEqual(self._run(DRY_RUN="1", SPLITS="long").returncode, 0)
        self.assertNotEqual(self._run(DRY_RUN="1", SPLITS="long", EXPECT_PER_SPLIT="900").returncode, 0)
        for env, msg in (({"OUTPUT_DIR": "/tmp/x"}, "path outside "),
                         ({"CONDS": "all4"}, "unknown condition"),
                         ({"SPARSITY": "2"}, "SPARSITY"),
                         ({"ANSWER_MODE": "essay"}, "ANSWER_MODE"),
                         ({"MAX_NEW_TOKENS": "0"}, "MAX_NEW_TOKENS"),
                         ({"EXPECTED_SHA": "0000000"}, "refusing"),
                         ({"PYTHON_BIN": f"{self.data}/nope/python"}, "refusing")):
            with self.subTest(env=env):
                res = self._run(DRY_RUN="1", SPLITS="long", **env)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(msg, res.stderr)
        with open(os.path.join(self.wt, "vkv", "qwen_inference_ovu.py"), "a") as f:
            f.write("# modified\n")
        res = self._run(DRY_RUN="1", SPLITS="long")
        self.assertIn("refusing", res.stderr)

    def test_submission(self):
        out_dir = os.path.join(self.wt, "results", "quantonly_20261117")
        tag = f"quantonly_tok-all4_vmmeshort_6k_pool_{self.sha}"
        done = os.path.join(out_dir, "Qwen2-VL-7B-Instruct", tag, "shards", "shard_00_of_02")
        os.makedirs(done)
        open(os.path.join(done, "results.json"), "w").close()
        with open(self.squeue_out, "w") as f:
            f.write(f"777 qo-{self.sha}-tok-all2-short-0of2\n")
        res = self._run(fake_slurm=True, SPLITS="short", MAX_JOBS="4")
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(self.sbatch_log) as f:
            submitted = [line.split()[0] for line in f]
        self.assertEqual(len(submitted), 3)  # 6 shards: 1 done, 1 queued, then 1 queued job + 3 new = MAX_JOBS 4
        self.assertRegex(res.stdout, rf"qo-{self.sha}-tok-all4-short-0of2 +done")
        self.assertRegex(res.stdout, rf"qo-{self.sha}-tok-all2-short-0of2 +queued:777")
        self.assertIn(f"NOT submitted (MAX_JOBS=4 reached): qo-{self.sha}-tok-red4_blue2-short-1of2", res.stdout)
        with open(os.path.join(out_dir, f"submitted_{self.sha}.tsv")) as f:
            rows = [line.rstrip("\n").split("\t") for line in f]
        self.assertEqual([r[0] for r in rows], ["1001", "1002", "1003"])
        self.assertEqual(rows[0][1:4], [f"qo-{self.sha}-tok-all4-short-1of2", tag, self.sha])
        self.assertTrue(os.path.isdir(os.path.join(self.wt, "logs")))


if __name__ == "__main__":
    unittest.main()
