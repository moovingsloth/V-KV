#!/usr/bin/env bash
#SBATCH -J ipv-tiny
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 00:45:00
#SBATCH -o logs/slurm-%j.out
#
# One-GPU run of scripts/analysis/tiny_kv_check.py (a few dev questions, one model load), eval_ovu_slurm.sbatch conventions.
# Submit from the repository root; arguments go to tiny_kv_check.py (the model path is added):
#   PYTHON_BIN=/path/.venv/bin/python sbatch scripts/analysis/tiny_kv_check.sbatch tar --first_videos 2 --out results/tiny_checks/tar.json
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f vkv/qwen_inference_ovu.py ]]; then
    echo "Submit from the InfiniPot-V repository root." >&2
    exit 1
fi
source env.sh
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN. Run bash scripts/setup/setup_env.sh." >&2
    exit 1
fi
MODEL="${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false

echo "Job $SLURM_JOB_ID on $(hostname): $MODEL commit $(git rev-parse HEAD 2>/dev/null)  args: $*"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
    "$PYTHON_BIN" scripts/analysis/tiny_kv_check.py "$@" --model_path "$MODEL_PATH"
