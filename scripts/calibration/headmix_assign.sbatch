#!/usr/bin/env bash
#SBATCH -J headmix-assign
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH -t 00:20:00
#SBATCH -o logs/slurm-%j.out
#
# Between stage 1 and stage 4 of head-wise mixed precision (docs/headmix.md), CPU only: merge the sensitivity
# shards (scripts/calibration/headmix_aggregate.py, fails if a (video, head) pair is missing) and write the six --head_bits
# files (scripts/calibration/headmix_assign.py), then the entropy-rule file headmix_entropy25.json (--rule entropy --ratio 0.25:
# all 112 heads ranked by calibration entropy, no video share filter). A headmix_entropy25.json of an earlier run is
# renamed .stale first, so only this run's result can be submitted.
# Chained by scripts/eval/submit_headmix_eval.sh with STAGE1_JOB=<array job id>.
#   sbatch --dependency=afterok:<stage-1 job> scripts/calibration/headmix_assign.sbatch
# ENTROPY_ONLY=1: skip the aggregation and the top / rand files, run only the entropy rule on
# $SENS_DIR/sensitivity_table.csv (no GPU). For a stage-1 / assign chain already submitted from an older commit:
# from a second worktree at the new commit,
#   ENTROPY_ONLY=1 sbatch --dependency=afterok:<old assign job> scripts/calibration/headmix_assign.sbatch
# (SENS_DIR / ASSIGN_DIR default to the original headmix worktree's results, see RESULTS below).
# Environment: PYTHON_BIN, VIRTUAL_ENV, SENS_DIR, ASSIGN_DIR, METRIC (default kl_full_mean), TIEBREAK, SEED,
# BASELINE_TOL (default 0.02), ENTROPY_ONLY (default 0).
# One CPU, 4G: seraph limits jobs without a GPU to 1 CPU (it rejected --cpus-per-task=2), so the BLAS / OpenMP
# pools are pinned to one thread.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f scripts/calibration/headmix_assign.py ]]; then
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID on $(hostname): commit $(git rev-parse HEAD 2>/dev/null) SENS_DIR=$SENS_DIR ASSIGN_DIR=$ASSIGN_DIR"
if [[ "${ENTROPY_ONLY:-0}" == 1 ]]; then
    [[ -f "$SENS_DIR/sensitivity_table.csv" ]] || { echo "ENTROPY_ONLY: no $SENS_DIR/sensitivity_table.csv" >&2; exit 1; }
    echo "ENTROPY_ONLY: entropy rule only on $SENS_DIR/sensitivity_table.csv"
else
    # Chained overnight: tasks may land on different GPU models, so allow GPU-level noise (default 0.02 max abs
    # probability difference; each variant is compared with its own task's baseline). Answer-letter disagreement
    # still fails.
    "$PYTHON_BIN" scripts/calibration/headmix_aggregate.py --sens_dir "$SENS_DIR" --baseline_tol "${BASELINE_TOL:-0.02}"
    "$PYTHON_BIN" scripts/calibration/headmix_assign.py --table "$SENS_DIR/sensitivity_table.csv" --out_dir "$ASSIGN_DIR" \
        --metric "${METRIC:-kl_full_mean}" --tiebreak "${TIEBREAK:-attn_out_mse_mean}" --seed "${SEED:-0}"
fi
"$PYTHON_BIN" scripts/calibration/headmix_assign.py --rule entropy --ratio 0.25 --table "$SENS_DIR/sensitivity_table.csv" \
    --out_dir "$ASSIGN_DIR"
