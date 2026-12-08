"""
Tests for scripts/eval/submit_pr4_repro.sh: sbatch is only called with BLOCK_SIZE=46 COMPRESS_FRAMES=34, without
--block_size / --compress_frame_num / --kv_budget arguments (or their argparse abbreviations among the eval args), and
without an --export that loses or changes those variables or an --export-file, and then as
`sbatch [sbatch opts] --export=ALL <sbatch file> [eval args]` with the arguments forwarded verbatim.

    python -m pytest tests/test_submit_pr4_repro.py -v

A stub sbatch on PATH writes its working directory and argv (NUL separated) to a file instead of submitting.
"""

import os
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval" / "submit_pr4_repro.sh"
SBATCH_FILE = ROOT / "scripts" / "eval" / "eval_ovu_slurm.sbatch"
LOGGED_VARS = ("MODEL", "DATASET", "EXP_TAG", "BLOCK_SIZE", "COMPRESS_FRAMES", "MAX_FRAMES", "METHOD")
FORCED_EXPORT = "--export=ALL"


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
    env = {k: v for k, v in os.environ.items() if k not in LOGGED_VARS and k != "SBATCH_EXPORT"}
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
    assert argv[n] == FORCED_EXPORT
    assert Path(argv[n + 1]).resolve() == SBATCH_FILE
    assert argv[n + 2:] == eval_args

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
    assert argv[:-2] == sbatch_opts
    assert argv[-2] == FORCED_EXPORT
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
    assert argv[0] == FORCED_EXPORT
    assert [Path(a).resolve() for a in argv[1:]] == [SBATCH_FILE]
    for var in ("MODEL", "DATASET", "EXP_TAG", "MAX_FRAMES", "METHOD"):
        assert f"{var}=<unset>" in proc.stderr


def test_passes_with_only_separator(stub, tmp_path):
    proc = run(stub, tmp_path, ["--"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    assert argv[0] == FORCED_EXPORT
    assert [Path(a).resolve() for a in argv[1:]] == [SBATCH_FILE]


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--", "--block=32"], id="eval-block-abbrev-eq"),
        pytest.param(["--", "--block_s", "32"], id="eval-block-abbrev"),
        pytest.param(["--", "--b", "32"], id="eval-block-shortest-abbrev"),
        pytest.param(["--", "--compress=24"], id="eval-compress-abbrev-eq"),
        pytest.param(["--", "--compress_frame", "24"], id="eval-compress-abbrev"),
        pytest.param(["--", "--note", "x", "--c=24"], id="eval-compress-shortest-abbrev"),
    ],
)
def test_rejects_size_override_abbreviations(stub, tmp_path, args):
    proc = run(stub, tmp_path, args, BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "refusing" in proc.stderr
    assert next(a for a in args[1:] if a.startswith(("--b", "--c"))) in proc.stderr
    assert proc.stdout == ""


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--", "--kv_budget", "6000"], id="eval-exact"),
        pytest.param(["--", "--kv_budget=6000"], id="eval-eq"),
        pytest.param(["--", "--kv_b", "6000"], id="eval-abbrev"),
        pytest.param(["--", "--kv=6000"], id="eval-abbrev-eq"),
        pytest.param(["--kv_budget", "6000"], id="sbatch-exact"),
        pytest.param(["--kv_budget=6000", "--"], id="sbatch-eq"),
        pytest.param(["--array=0", "--kv_bud=6000"], id="sbatch-abbrev-eq"),
        pytest.param(["--kv", "6000"], id="sbatch-abbrev"),
    ],
)
def test_rejects_kv_budget(stub, tmp_path, args):
    proc = run(stub, tmp_path, args, BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "refusing" in proc.stderr
    assert next(a for a in args if a.startswith("--kv")) in proc.stderr
    assert proc.stdout == ""


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--export=NONE"], id="none"),
        pytest.param(["--export", "NONE"], id="none-separate"),
        pytest.param(["--export=none"], id="none-lowercase"),
        pytest.param(["--export=ALL,NONE"], id="all-and-none"),
        pytest.param(["--export=NIL"], id="nil"),
        pytest.param(["--export="], id="empty"),
        pytest.param(["--export=BLOCK_SIZE=46,COMPRESS_FRAMES=34"], id="no-all"),
        pytest.param(["--export", "MODEL,BLOCK_SIZE,COMPRESS_FRAMES"], id="no-all-separate"),
        pytest.param(["--export=ALL,BLOCK_SIZE=32"], id="block-size-changed"),
        pytest.param(["--export", "ALL,COMPRESS_FRAMES=24"], id="compress-frames-changed-separate"),
        pytest.param(["--export=ALL,BLOCK_SIZE=46,COMPRESS_FRAMES="], id="compress-frames-emptied"),
        pytest.param(["--export=ALL", "--export=ALL,BLOCK_SIZE=32"], id="second-export"),
        pytest.param(["--array=0", "--export"], id="missing-value"),
    ],
)
def test_rejects_bad_export(stub, tmp_path, args):
    proc = run(stub, tmp_path, [*args, "--", "--note", "x"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "refusing" in proc.stderr and "--export" in proc.stderr
    assert proc.stdout == ""


@pytest.mark.parametrize(
    "sbatch_opts",
    [
        pytest.param(["--export=ALL"], id="all"),
        pytest.param(["--export", "ALL"], id="all-separate"),
        pytest.param(["--export=ALL,BLOCK_SIZE=46,COMPRESS_FRAMES=34,EXTRA=1"], id="all-with-matching-values"),
        pytest.param(["--export", "MODEL=x,ALL,BLOCK_SIZE"], id="all-not-first"),
    ],
)
def test_passes_with_good_export(stub, tmp_path, sbatch_opts):
    proc = run(stub, tmp_path, [*sbatch_opts, "--", "--note", "x"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    n = len(sbatch_opts)
    assert argv[:n] == sbatch_opts
    assert argv[n] == FORCED_EXPORT
    assert Path(argv[n + 1]).resolve() == SBATCH_FILE
    assert argv[n + 2:] == ["--note", "x"]


def test_passes_with_unrelated_flags_and_separators(stub, tmp_path):
    # Not abbreviations of --block_size / --compress_frame_num / --kv_budget, and a bare '--' among the eval args.
    sbatch_opts = ["--begin=now", "--comment", "x", "--bell", "--b", "--c=1"]
    eval_args = ["--", "--blocks=8", "--compression", "--kv_quantizer", "oscar", "--budget=1", "--=x", "-b", "--"]
    proc = run(stub, tmp_path, [*sbatch_opts, "--", *eval_args], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    n = len(sbatch_opts)
    assert argv[:n] == sbatch_opts
    assert argv[n] == FORCED_EXPORT
    assert Path(argv[n + 1]).resolve() == SBATCH_FILE
    assert argv[n + 2:] == eval_args


@pytest.mark.parametrize(
    "sbatch_opts",
    [
        pytest.param([], id="no-opts"),
        pytest.param(["--array=0", "-J", "x"], id="other-opts"),
        pytest.param(["--export=ALL,EXTRA=1", "--array=0"], id="user-export"),
        pytest.param(["--array=0", "--export", "MODEL=x,ALL"], id="user-export-last"),
    ],
)
def test_export_all_is_last_sbatch_opt(stub, tmp_path, sbatch_opts):
    proc = run(stub, tmp_path, [*sbatch_opts, "--", "--note", "x"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    script_idx = next(i for i, a in enumerate(argv) if Path(a).resolve() == SBATCH_FILE)
    assert argv[:script_idx] == [*sbatch_opts, FORCED_EXPORT]
    assert argv[script_idx + 1:] == ["--note", "x"]


@pytest.mark.parametrize("sbatch_export", ["NIL", "NONE", "BLOCK_SIZE=32,COMPRESS_FRAMES=24"])
def test_export_all_passed_despite_sbatch_export_env(stub, tmp_path, sbatch_export):
    # SBATCH_EXPORT is read by sbatch itself; the --export=ALL on the command line takes precedence over it.
    proc = run(stub, tmp_path, ["--array=0"], BLOCK_SIZE="46", COMPRESS_FRAMES="34", SBATCH_EXPORT=sbatch_export)
    assert proc.returncode == 0, proc.stderr
    _, argv = recorded(stub)
    assert argv[:-1] == ["--array=0", FORCED_EXPORT]
    assert Path(argv[-1]).resolve() == SBATCH_FILE


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["--export-file=vars.env"], id="eq"),
        pytest.param(["--export-file", "vars.env"], id="separate"),
        pytest.param(["--array=0", "--export-f=vars.env"], id="abbrev-eq"),
        pytest.param(["--export-f", "vars.env"], id="abbrev"),
        pytest.param(["--export-", "vars.env"], id="shortest-abbrev"),
        pytest.param(["--export=ALL", "--export-file=vars.env"], id="after-good-export"),
    ],
)
def test_rejects_export_file(stub, tmp_path, args):
    proc = run(stub, tmp_path, [*args, "--", "--note", "x"], BLOCK_SIZE="46", COMPRESS_FRAMES="34")
    assert proc.returncode != 0
    assert recorded(stub) is None, "sbatch must not be called"
    assert "refusing" in proc.stderr
    assert next(a for a in args if a.startswith("--export-")) in proc.stderr
    assert proc.stdout == ""
