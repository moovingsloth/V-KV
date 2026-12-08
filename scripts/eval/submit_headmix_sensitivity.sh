#!/usr/bin/env bash
# Stage 1 of head-wise mixed precision (docs/headmix.md): submits scripts/calibration/headmix_sensitivity.sbatch (SLURM array
# 0-15, 1 GPU per task, 16 GPUs) from the headmix worktree. Run on the seraph login node from anywhere:
#
#   EXPECTED_SHA=<short sha> DRY_RUN=1 bash scripts/eval/submit_headmix_sensitivity.sh    prints the sbatch command
#   EXPECTED_SHA=<short sha> TEST_ONLY=1 bash scripts/eval/submit_headmix_sensitivity.sh  sbatch --test-only
#   EXPECTED_SHA=<short sha> bash scripts/eval/submit_headmix_sensitivity.sh              submits, prints the job id
#
# The job id is what scripts/eval/submit_headmix_eval.sh takes as STAGE1_JOB. Creates logs/ in the worktree first: the
# sbatch's "-o logs/headmix-sens-%A_%a.out" is relative to the submit directory and SLURM needs the directory to
# exist when it opens the log (logs/ is gitignored, so a fresh checkout has none). Refuses unless WT is at
# EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable. Extra arguments go to the sbatch script.
set -euo pipefail
die() { echo "submit_headmix_sensitivity: $*" >&2; exit 1; }

WT="${WT:-/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix}"
EXPECTED_SHA="${EXPECTED_SHA:?set EXPECTED_SHA to the short commit to run (git rev-parse --short HEAD)}"
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
export OUT_DIR="${OUT_DIR:-$WT/results/headmix_20261117/sensitivity}"

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
[[ -f scripts/calibration/headmix_sensitivity.sbatch ]] || die "no scripts/calibration/headmix_sensitivity.sbatch in $WT"

cmd=(sbatch --parsable --export=ALL scripts/calibration/headmix_sensitivity.sbatch "$@")
echo "commit: $(git log --oneline -1)  OUT_DIR=$OUT_DIR  logs: $WT/logs/headmix-sens-<job>_<task>.out"
echo "(stage1) ${cmd[*]}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi
mkdir -p logs "$OUT_DIR"
if [[ "${TEST_ONLY:-0}" == 1 ]]; then
    sbatch --test-only --export=ALL scripts/calibration/headmix_sensitivity.sbatch "$@"
    exit 0
fi
job=$("${cmd[@]}")
job=${job%%;*}
echo "  -> job $job (STAGE1_JOB=$job)"
printf '%s\t%s\t%s\t%s\n' "$job" stage1 "$EXPECTED_SHA" "$(date -Is)" >> "$OUT_DIR/../submitted_stage1_jobs.tsv"
