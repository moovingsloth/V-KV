"""
Tests for scripts/submit_pr4_repro.sh: sbatch is only called with BLOCK_SIZE=46 COMPRESS_FRAMES=34 and without
--block_size / --compress_frame_num arguments, and then as `sbatch [sbatch opts] <sbatch file> [eval args]` with the
arguments forwarded verbatim.

    python -m pytest tests/test_submit_pr4_repro.py -v

A stub sbatch on PATH writes its working directory and argv (NUL separated) to a file instead of submitting.
"""

import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "submit_pr4_repro.sh"
SBATCH_FILE = ROOT / "scripts" / "eval_ovu_slurm.sbatch"
LOGGED_VARS = ("MODEL", "DATASET", "EXP_TAG", "BLOCK_SIZE", "COMPRESS_FRAMES", "MAX_FRAMES", "METHOD")


@pytest.fixture
def stub(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "sbatch_argv"
    sbatch = bin_dir / "sbatch"
    sbatch.write_text('#!/usr/bin/env bash\n{ printf "%s\\0" "$PWD" "$@"; } > "$SBATCH_RECORD"\n')
    sbatch.chmod(sbatch.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir, record


def run(stub, tmp_path, args=(), **env_vars):
    bin_dir, record = stub
    env = {k: v for k, v in os.environ.items() if k not in LOGGED_VARS}
    env.update(env_vars, PATH=f"{bin_dir}{os.pathsep}{env['PATH']}", SBATCH_RECORD=str(record))
    # Run from outside the repository to check the sbatch path is resolved from the script location.
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, cwd=tmp_path, capture_output=True, text=True)


def recorded(stub):
    _, record = stub
    if not record.exists():
        return None
    cwd, *argv = record.read_text().split("\0")[:-1]
    return cwd, argv


def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK)


@pytest.mark.parametrize(
    "env_vars",
    [
        pytest.param({}, id="both-unset"),
        pytest.param({"BLOCK_SIZE": "32", "COMPRESS_FRAMES": "24"}, id="sbatch-defaults-32-24"),
        pytest.param({"BLOCK_SIZE": "46"}, id="only-block-set"),
        pytest.param({"COMPRESS_FRAMES": "34"}, id="only-compress-set"),
        pytest.param({"BLOCK_SIZE": "46", "COMPRESS_FRAMES": "24"}, id="only-block-matches"),
        pytest.param({"BLOCK_SIZE": "32", "COMPRESS_FRAMES": "34"}, id="only-compress-matches"),
        pytest.param({"BLOCK_SIZE": "", "COMPRESS_FRAMES": ""}, id="both-empty"),
        pytest.param({"BLOCK_SIZE": "046", "COMPRESS_FRAMES": "34"}, id="not-exact-string"),
    ],
)
def test_rejects_mismatch(stub, tmp_path, env_vars):
    proc = run(stub, tmp_path, ["--array=0"], **env_vars)
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "BLOCK_SIZE=46" in proc.stderr and "COMPRESS_FRAMES=34" in proc.stderr
    assert "refusing" in proc.stderr
    assert proc.stdout == ""


def test_reject_reports_unset(stub, tmp_path):
    proc = run(stub, tmp_path)
    assert "BLOCK_SIZE=<unset>" in proc.stderr and "COMPRESS_FRAMES=<unset>" in proc.stderr


def test_passes_and_forwards_args_verbatim(stub, tmp_path):
    sbatch_opts = ["--array=0", "-J", "ipv pr4 repro", "--comment", "two  spaces\tand tab"]
    eval_args = ["--kv_quantizer", "oscar", "--note", "two  spaces\tand tab", "", "*", "--"]
    proc = run(stub, tmp_path, [*sbatch_opts, "--", *eval_args], BLOCK_SIZE="46", COMPRESS_FRAMES="34",
               MODEL="Qwen/Qwen2-VL-7B-Instruct", DATASET="videomme", EXP_TAG="pr4 repro", MAX_FRAMES="768")
    assert proc.returncode == 0, proc.stderr
    cwd, argv = recorded(stub)
    assert Path(cwd).resolve() == ROOT
    n = len(sbatch_opts)
    assert argv[:n] == sbatch_opts
    assert Path(argv[n]).resolve() == SBATCH_FILE
    assert argv[n + 1:] == eval_args

    logged = {
        "MODEL": "Qwen/Qwen2-VL-7B-Instruct", "DATASET": "videomme", "EXP_TAG": "pr4 repro", "BLOCK_SIZE": "46",
        "COMPRESS_FRAMES": "34", "MAX_FRAMES": "768", "METHOD": "<unset>",
    }
    for var, value in logged.items():
        assert f"{var}={value}" in proc.stderr
    assert proc.stdout == ""


def test_without_separator_all_args_are_sbatch_opts(stub, tmp_path):
    sbatch_opts = ["--array=0", "-J", "ipv pr4 repro", "--kv_quantizer", "oscar"]
    proc = run(stub, tmp_path, sbatch_opts, BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    assert argv[:-1] == sbatch_opts
    assert Path(argv[-1]).resolve() == SBATCH_FILE


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--", "--block_size", "46"], id="eval-block-size"),
        pytest.param(["--", "--block_size=46"], id="eval-block-size-eq"),
        pytest.param(["--", "--compress_frame_num", "34"], id="eval-compress-frame-num"),
        pytest.param(["--", "--compress_frame_num=34"], id="eval-compress-frame-num-eq"),
        pytest.param(["--array=0", "--", "--note", "x", "--block_size=32"], id="eval-after-other-args"),
        pytest.param(["--block_size", "46"], id="sbatch-block-size"),
        pytest.param(["--block_size=46"], id="sbatch-block-size-eq"),
        pytest.param(["--compress_frame_num", "34"], id="sbatch-compress-frame-num"),
        pytest.param(["--compress_frame_num=34", "--"], id="sbatch-compress-frame-num-eq"),
    ],
)
def test_rejects_size_override_args(stub, tmp_path, args):
    proc = run(stub, tmp_path, args, BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "refusing" in proc.stderr
    assert next(a for a in args if a.startswith(("--block_size", "--compress_frame_num"))) in proc.stderr
    assert proc.stdout == ""


def test_passes_with_no_args(stub, tmp_path):
    proc = run(stub, tmp_path, BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    assert [Path(a).resolve() for a in argv] == [SBATCH_FILE]
    for var in ("MODEL", "DATASET", "EXP_TAG", "MAX_FRAMES", "METHOD"):
        assert f"{var}=<unset>" in proc.stderr


def test_passes_with_only_separator(stub, tmp_path):
    proc = run(stub, tmp_path, ["--"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    assert [Path(a).resolve() for a in argv] == [SBATCH_FILE]
