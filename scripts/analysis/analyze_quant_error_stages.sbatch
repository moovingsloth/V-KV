#!/usr/bin/env bash
#SBATCH -J ipv-quant-stages
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:00:00
#SBATCH -o logs/slurm-%j.out
# One RTX 3090: FP16 / INT4 / INT2 / OSCAR INT2 error at the KV cache, attention scores, post-W_O output and propagated
# hidden states (scripts/analysis/analyze_quant_error_stages.py), then the figure (scripts/plotting/plot_quant_error_stages.py).
# ROT_DIR: OSCAR rotations from scripts/calibration/oscar_calibrate.sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
source env.sh
MODEL="${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
ROT_DIR="${ROT_DIR:-results/oscar/${MODEL##*/}/mlvu_v8_t4096}"
OUT="${OUT:-results/quant_error_stages}"
.venv/bin/python scripts/analysis/analyze_quant_error_stages.py --model_path "$MODEL_PATH" --oscar_rotation_dir "$ROT_DIR" \
    --out "$OUT" "$@"
.venv/bin/python scripts/plotting/plot_quant_error_stages.py "$OUT"
