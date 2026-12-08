#!/usr/bin/env bash
#SBATCH -J ipv-kvq-analysis
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:00:00
#SBATCH -o logs/slurm-%j.out
# One RTX 3090: INT4 / INT2 quantization error on real Qwen2-VL-7B Video-MME caches (scripts/analysis/analyze_kv_quant.py)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
source env.sh
source scripts/setup/resolve_model.sh "${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/analysis/analyze_kv_quant.py --model_path "$MODEL_PATH" --out "${OUT:-results/kv_quant_analysis}" "$@"
