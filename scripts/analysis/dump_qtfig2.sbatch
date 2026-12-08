#!/usr/bin/env bash
#SBATCH -J ipv-qtfig2
#SBATCH -p batch_ugrad
#SBATCH --array=1,3
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 04:00:00
#SBATCH --nice=1000
#SBATCH -o logs/qtfig2-%A_%a.out
#SBATCH -e logs/qtfig2-%A_%a.err
#
# Quantizable Transformers Figure 2 style dump (attention probs / V / P·V) for the
# capstone figure (InfiniPot-V room, 2026-11-17). Same model and sampling as the
# attn_kv_1116 Full-KV extraction (Qwen2-VL-7B, max_frames 768 -> 384 frame groups,
# total_pixels 24576*28*28, block 32, no pooling, low_mem_prefill on), but only:
#   slot 1 = MLVU 2_needle/needle_11.mp4 (Q206), plus query rows 5274-5860
#   slot 3 = Video-MME first long video (601-1)
# Layers 2, 16, 26 -> $OUT/slotXX_<dataset>/fullkv/qtfig2_L{2,16,26}.npz + qtfig2_meta.json.
# --nice=1000 lets the headmix jobs (deadline 11/18 morning) start first.
# One RTX 3090 per array task (2 GPUs total). Submit from the repository root:
#
#   PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
#   VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
#   OUT=/data/dlehddnjs245/tmp/attn_kv_1117_qtfig2 \
#   MODEL=Qwen/Qwen2-VL-7B-Instruct \
#   bash -c 'mkdir -p logs && sbatch scripts/analysis/dump_qtfig2.sbatch'
# (Slurm opens logs/ before the script runs, so logs/ must exist at submit time.)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the InfiniPot-V repository root}"
case "$(realpath -m "$PWD")/" in
    /data/dlehddnjs245/*) ;;
    *) echo "Submit from a checkout under /data/dlehddnjs245, got: $PWD" >&2; exit 1 ;;
esac
if [[ ! -f vkv/qwen_inference_ovu.py || ! -f scripts/analysis/dump_attn_kv_maps.py ]]; then
    echo "Submit from the InfiniPot-V repository root (scripts/analysis/dump_attn_kv_maps.py must exist)." >&2
    exit 1
fi
source env.sh
source scripts/setup/resolve_model.sh "${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"

export PYTHON_BIN="${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python}"
export VIRTUAL_ENV="${VIRTUAL_ENV:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "PYTHON_BIN not executable: $PYTHON_BIN" >&2
    exit 1
fi
# Keep the requested venv on PATH; env.sh would otherwise prepend $PWD/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

OUT="$(realpath -m "${OUT:-/data/dlehddnjs245/tmp/attn_kv_1117_qtfig2}")"
case "$OUT/" in
    /data/dlehddnjs245/*) ;;
    *) echo "OUT must be under /data/dlehddnjs245, got: $OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT" logs

SLOT="${SLURM_ARRAY_TASK_ID:?run as an array task (--array=1,3)}"
case "$SLOT" in
    1) EXTRA="5274-5860" ;;
    3) EXTRA="" ;;
    *) echo "qtfig2 is defined for slots 1 and 3 only, got $SLOT" >&2; exit 1 ;;
esac
echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLOT} on $(hostname)"
echo "MODEL_PATH=$MODEL_PATH  PYTHON_BIN=$PYTHON_BIN  VIRTUAL_ENV=$VIRTUAL_ENV  OUT=$OUT  slot=$SLOT  extra=$EXTRA"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

# Not exec: keep bash alive so the EXIT trap removes this job's own TMPDIR
"$PYTHON_BIN" scripts/analysis/dump_attn_kv_maps.py \
    --model_path "$MODEL_PATH" \
    --out "$OUT" \
    --slot "$SLOT" \
    --modes fullkv \
    --no_attn2d --no_frames \
    --qtfig2_layers 2,16,26 \
    --qtfig2_extra_ranges "$EXTRA" \
    "$@"
