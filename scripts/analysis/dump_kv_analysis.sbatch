#!/usr/bin/env bash
#SBATCH -J ipv-kv-dump
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm-%j.out
# One RTX 3090: raw KV / queries / per-mode hidden states of the 9 Video-MME analysis videos for offline analysis
# (scripts/analysis/dump_kv_analysis.py; about 20 GB in $OUT). Submit from the repository root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f vkv/quant_kv.py && -f third_party/OSCAR/rotation/compute_kv_rotation.py ]] || {
    echo "Submit from the repository root with the OSCAR submodule checked out." >&2; exit 1; }
source env.sh
source scripts/setup/resolve_model.sh "${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
ROT_DIR="${ROT_DIR:-results/oscar/${MODEL_PATH##*/}/mlvu_v8_t4096}"
.venv/bin/python scripts/analysis/dump_kv_analysis.py --model_path "$MODEL_PATH" --oscar_rotation_dir "$ROT_DIR" \
    --out "${OUT:-results/kv_dump/${MODEL_PATH##*/}_videomme9}" "$@"
