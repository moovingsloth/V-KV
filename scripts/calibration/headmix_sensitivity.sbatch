#!/usr/bin/env bash
#SBATCH -J headmix-sens
#SBATCH -p batch_ugrad
#SBATCH --array=0-15
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 02:00:00
#SBATCH -o logs/headmix-sens-%A_%a.out
#
# Stage 1 of head-wise mixed precision (docs/headmix.md): scripts/calibration/headmix_sensitivity.py over the 112 KV heads of
# Qwen2-VL-7B, 16 array tasks x 7 heads, one RTX 3090 each. Every task runs its own all-4-bit baseline per video
# (deterministic), so the tasks are independent; a resubmitted task skips its finished (video, head) pairs.
# Only array task 0 writes the eviction-score dump of the baseline pass (<OUT_DIR>/evict_dump/<video>.npz);
# DUMP_EVICT=0 turns that off.
#
# Submit with scripts/eval/submit_headmix_sensitivity.sh (checks the commit, creates logs/, prints the job id). The log is
# logs/headmix-sens-<job>_<task>.out relative to the submit directory (the worktree root), like eval_ovu_slurm.sbatch;
# SLURM opens it before the script runs, so logs/ (gitignored, not in a fresh checkout) must exist at submission:
#   mkdir -p logs && sbatch --test-only scripts/calibration/headmix_sensitivity.sbatch     (validates, submits nothing)
#   mkdir -p logs && sbatch scripts/calibration/headmix_sensitivity.sbatch
# Time limit: 64 prefills per task (8 videos x (baseline + 7 variants)) x 26.33 s (mean per-question latency of the
# MLVU INT4 KIVI 6K pooling-on run 117403) = 28 min, + ~10 min model / video loading and the task-0 eviction dumps
# = ~38 min; 2 h is a 3.2x margin (docs/headmix.md).
# Environment (all optional): PYTHON_BIN, VIRTUAL_ENV, MODEL, ROT_DIR, OUT_DIR, NUM_SHARDS (= array size),
# DUMP_EVICT. Extra arguments go to headmix_sensitivity.py.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f scripts/calibration/headmix_sensitivity.py ]]; then
    echo "Submit from the headmix worktree root." >&2
    exit 1
fi
source env.sh
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN" >&2
    exit 1
fi
MODEL="${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
ROT_DIR="${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}"
OUT_DIR="${OUT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity}"
NUM_SHARDS="${NUM_SHARDS:-16}"

# Compute nodes must not download: local snapshot, offline hub
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR" "$OUT_DIR/logs"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false

task="${SLURM_ARRAY_TASK_ID:-0}"
dump=()
if [[ "$task" == 0 && "${DUMP_EVICT:-1}" != 0 ]]; then
    dump=(--dump_evict_scores)
fi
echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_$task on $(hostname): commit $(git rev-parse HEAD 2>/dev/null)"
echo "MODEL_PATH=$MODEL_PATH ROT_DIR=$ROT_DIR OUT_DIR=$OUT_DIR shard $task/$NUM_SHARDS ${dump[*]}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
    "$PYTHON_BIN" scripts/calibration/headmix_sensitivity.py --model_path "$MODEL_PATH" --oscar_rotation_dir "$ROT_DIR" \
    --out_dir "$OUT_DIR" --shard_index "$task" --num_shards "$NUM_SHARDS" "${dump[@]}" "$@"
