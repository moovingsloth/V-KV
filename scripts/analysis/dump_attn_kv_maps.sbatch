#!/usr/bin/env bash
#SBATCH -J ipv-attn-kv
#SBATCH -p batch_ugrad
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 08:00:00
#SBATCH -o logs/attn-kv-%A_%a.out
#SBATCH -e logs/attn-kv-%A_%a.err
#
# One RTX 3090 per array task. Slot 0 = MLVU 3_ego/ego_82.mp4 (verification).
# Slots 1-3 = MLVU 2_needle/needle_11.mp4, Video-MME first short, Video-MME first long
# (scripts/analysis/attn_kv_maps_videos.json). Full KV first, then InfiniPot-V 6K (BLOCK 46/34)
# in the same task. Submit from the repository root:
#
#   PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
#   VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
#   OUT=/data/dlehddnjs245/tmp/attn_kv_1116 \
#   MODEL=Qwen/Qwen2-VL-7B-Instruct \
#   sbatch --array=0-3 scripts/analysis/dump_attn_kv_maps.sbatch
#
# Extra args after the script name are forwarded to dump_attn_kv_maps.py
# (for example --modes fullkv to skip the compressed pass).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the InfiniPot-V repository root}"
if [[ ! -f vkv/qwen_inference_ovu.py || ! -f scripts/analysis/dump_attn_kv_maps.py ]]; then
    echo "Submit from the InfiniPot-V repository root (scripts/analysis/dump_attn_kv_maps.py must exist)." >&2
    exit 1
fi
source env.sh
source scripts/setup/resolve_model.sh "${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"

export PYTHON_BIN="${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "PYTHON_BIN not executable: $PYTHON_BIN" >&2
    exit 1
fi
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    # Keep the requested venv on PATH; env.sh would otherwise prepend $PWD/.venv
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

OUT="${OUT:-/data/dlehddnjs245/tmp/attn_kv_1116}"
case "$OUT" in
    /data/dlehddnjs245/*) ;;
    *) echo "OUT must be under /data/dlehddnjs245, got: $OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT" logs

SLOT="${SLURM_ARRAY_TASK_ID:-0}"
echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLOT} on $(hostname)"
echo "MODEL_PATH=$MODEL_PATH  PYTHON_BIN=$PYTHON_BIN  VIRTUAL_ENV=${VIRTUAL_ENV:-}  OUT=$OUT  slot=$SLOT"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

exec "$PYTHON_BIN" scripts/analysis/dump_attn_kv_maps.py \
    --model_path "$MODEL_PATH" \
    --out "$OUT" \
    --slot "$SLOT" \
    "$@"
