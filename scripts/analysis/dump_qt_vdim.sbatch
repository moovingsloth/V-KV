#!/usr/bin/env bash
#SBATCH -J ipv-qtvdim
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 04:00:00
#SBATCH -o logs/qtvdim-%j.out
#SBATCH -e logs/qtvdim-%j.err
#
# Question-token attention dump for the "question on the vertical axis" figures
# (Dongwon 2026-11-17 20:19, InfiniPot-V room: three Quantizable-Transformers-style plots).
# Same model and sampling as the attn_kv_1116 Full-KV extraction (Qwen2-VL-7B-Instruct,
# max_frames 768 -> 384 frame groups, total_pixels 24576*28*28, block 32, no pooling,
# low_mem_prefill on), slot 1 only = MLVU 2_needle/needle_11.mp4 (Q206):
#   N = 50011 cache tokens, question tokens 49935..50010 (76).
# Writes $OUT/slot01_mlvu/fullkv/
#   qt_prob_L00..27.npz  prob [76, 28, 50011] fp16  (every query head)
#   qt_vdim.npz          v [28, 50011, 128] (KV head 2, used by query head 14),
#                        attn_out [28, 76, 128] (head 14, before o_proj), attn_out_all_heads
#   meta.json            question_start, token counts, head, shapes, dtypes, o == P·V checks, commit
# Raw size ~6.3 GB before npz compression. Time limit: the 1116 Full-KV prefill of this video
# took 6714 s (with the O(N^2) 256x256 map, which is off here), so 4 h leaves room.
# One RTX 3090. Submit from the repository root:
#
#   PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
#   VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
#   OUT=/data/dlehddnjs245/tmp/attn_kv_1117_qt_vdim \
#   MODEL=Qwen/Qwen2-VL-7B-Instruct \
#   bash -c 'mkdir -p logs && sbatch scripts/analysis/dump_qt_vdim.sbatch'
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

OUT="$(realpath -m "${OUT:-/data/dlehddnjs245/tmp/attn_kv_1117_qt_vdim}")"
case "$OUT/" in
    /data/dlehddnjs245/*) ;;
    *) echo "OUT must be under /data/dlehddnjs245, got: $OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT" logs

SLOT=1
HEAD="${HEAD:-14}"
PROB_HEADS="${PROB_HEADS:-all}"
echo "Job ${SLURM_JOB_ID} on $(hostname)"
echo "MODEL_PATH=$MODEL_PATH  PYTHON_BIN=$PYTHON_BIN  VIRTUAL_ENV=$VIRTUAL_ENV  OUT=$OUT  slot=$SLOT  head=$HEAD  prob_heads=$PROB_HEADS"
echo "commit $(git rev-parse HEAD)  dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
df -h "$OUT" | tail -1 || true

# Not exec: keep bash alive so the EXIT trap removes this job's own TMPDIR
"$PYTHON_BIN" scripts/analysis/dump_attn_kv_maps.py \
    --model_path "$MODEL_PATH" \
    --out "$OUT" \
    --slot "$SLOT" \
    --modes fullkv \
    --no_attn2d --no_frames \
    --qt_vdim \
    --qt_vdim_head "$HEAD" \
    --qt_vdim_prob_heads "$PROB_HEADS" \
    "$@"
