#!/usr/bin/env bash
#SBATCH -J headmix-assign
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH -t 00:20:00
#SBATCH -o logs/slurm-%j.out
#
# Between stage 1 and stage 4 of head-wise mixed precision (docs/headmix.md), CPU only: merge the sensitivity
# shards (scripts/headmix_aggregate.py, fails if a (video, head) pair is missing) and write the six --head_bits
# files (scripts/headmix_assign.py). Chained by scripts/submit_headmix_eval.sh with STAGE1_JOB=<array job id>.
#   sbatch --dependency=afterok:<stage-1 job> scripts/headmix_assign.sbatch
# Environment: PYTHON_BIN, VIRTUAL_ENV, SENS_DIR, ASSIGN_DIR, METRIC (default kl_full_mean), TIEBREAK, SEED.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f scripts/headmix_assign.py ]]; then
    echo "Submit from the headmix worktree root." >&2
    exit 1
fi
source env.sh
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
RESULTS=/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117
SENS_DIR="${SENS_DIR:-$RESULTS/sensitivity}"
ASSIGN_DIR="${ASSIGN_DIR:-$RESULTS/assign}"
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

echo "Job $SLURM_JOB_ID on $(hostname): commit $(git rev-parse HEAD 2>/dev/null) SENS_DIR=$SENS_DIR ASSIGN_DIR=$ASSIGN_DIR"
"$PYTHON_BIN" scripts/headmix_aggregate.py --sens_dir "$SENS_DIR"
"$PYTHON_BIN" scripts/headmix_assign.py --table "$SENS_DIR/sensitivity_table.csv" --out_dir "$ASSIGN_DIR" \
    --metric "${METRIC:-kl_full_mean}" --tiebreak "${TIEBREAK:-attn_out_mse_mean}" --seed "${SEED:-0}"
