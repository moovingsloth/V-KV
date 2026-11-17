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
# files (scripts/headmix_assign.py), then the entropy-rule file headmix_entropy25.json (--rule entropy --ratio 0.25).
# An entropy shortfall (exit 3: fewer candidate heads than 28, entropy25_report.json says why) is not a failure of
# this job: the top / rand waves still run, scripts/submit_headmix_eval.sh skips the entropy25 wave. A
# headmix_entropy25.json of an earlier run is renamed .stale first, so only this run's result can be submitted.
# Chained by scripts/submit_headmix_eval.sh with STAGE1_JOB=<array job id>.
#   sbatch --dependency=afterok:<stage-1 job> scripts/headmix_assign.sbatch
# Environment: PYTHON_BIN, VIRTUAL_ENV, SENS_DIR, ASSIGN_DIR, METRIC (default kl_full_mean), TIEBREAK, SEED,
# ENTROPY_VIS_SHARE_RULE (all | mean, default all).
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
# Chained overnight: tasks may land on different GPU models, so allow GPU-level noise (default 0.02 max abs
# probability difference; each variant is compared with its own task's baseline). Answer-letter disagreement still fails.
"$PYTHON_BIN" scripts/headmix_aggregate.py --sens_dir "$SENS_DIR" --baseline_tol "${BASELINE_TOL:-0.02}"
"$PYTHON_BIN" scripts/headmix_assign.py --table "$SENS_DIR/sensitivity_table.csv" --out_dir "$ASSIGN_DIR" \
    --metric "${METRIC:-kl_full_mean}" --tiebreak "${TIEBREAK:-attn_out_mse_mean}" --seed "${SEED:-0}"
rc=0
"$PYTHON_BIN" scripts/headmix_assign.py --rule entropy --ratio 0.25 --table "$SENS_DIR/sensitivity_table.csv" \
    --out_dir "$ASSIGN_DIR" --vis_share_rule "${ENTROPY_VIS_SHARE_RULE:-all}" || rc=$?
if ((rc == 3)); then
    echo "entropy25: fewer candidates than needed, not padded; see $ASSIGN_DIR/entropy25_report.json"
elif ((rc != 0)); then
    exit "$rc"
fi
