#!/usr/bin/env bash
#SBATCH -J ipv-v2v
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 04:00:00
#SBATCH -o logs/v2v-%j.out
#SBATCH -e logs/v2v-%j.err
#
# Video-to-video attention dump (Dongwon 2026-11-18 10:47 InfiniPot-V room "제출 허용한다.", spec from the
# capstone bot 10:47): every video token as the query, all tokens as keys, Full KV, every layer x query head.
# Same model and sampling as attn_kv_1117_qt_vdim (Qwen2-VL-7B-Instruct, max_frames 768 -> 384 frame groups,
# total_pixels 24576*28*28, prefill block 32, no pooling, low_mem_prefill on). One video per job:
#   SLOT=1 EXPECT=needle_11.mp4     MLVU 2_needle/needle_11.mp4 Q206   (N 50011 in the 1116/1117 dumps)
#   SLOT=3 EXPECT=TGom0uiW130.mp4   Video-MME long TGom0uiW130         (N 46189 in the 1116/1117 dumps)
# Writes $OUT/slotXX_<dataset>/fullkv/v2v_L00-27.npz + v2v_meta_L00-27.json (see scripts/analysis/dump_v2v_attn.py).
# LAYERS (default all) splits the layers over jobs if ever needed, e.g. LAYERS=0-13 / LAYERS=14-27.
# One RTX 3090. Submit from the repository root, e.g.
#
#   PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
#   VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
#   OUT=/data/dlehddnjs245/tmp/attn_kv_1118_v2v MODEL=Qwen/Qwen2-VL-7B-Instruct SLOT=1 EXPECT=needle_11.mp4 \
#   bash -c 'mkdir -p logs && sbatch -J ipv-v2v-s1 scripts/analysis/dump_v2v.sbatch'
# (Slurm opens logs/ before the script runs, so logs/ must exist at submit time.)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the InfiniPot-V repository root}"
case "$(realpath -m "$PWD")/" in
    /data/dlehddnjs245/*) ;;
    *) echo "Submit from a checkout under /data/dlehddnjs245, got: $PWD" >&2; exit 1 ;;
esac
if [[ ! -f vkv/qwen_inference_ovu.py || ! -f scripts/analysis/dump_v2v_attn.py ]]; then
    echo "Submit from the InfiniPot-V repository root (scripts/analysis/dump_v2v_attn.py must exist)." >&2
    exit 1
fi
: "${SLOT:?set SLOT=1 (MLVU needle_11) or SLOT=3 (Video-MME TGom0uiW130)}"
: "${EXPECT:?set EXPECT to the video basename of the slot (needle_11.mp4 / TGom0uiW130.mp4)}"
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

OUT="$(realpath -m "${OUT:-/data/dlehddnjs245/tmp/attn_kv_1118_v2v}")"
case "$OUT/" in
    /data/dlehddnjs245/*) ;;
    *) echo "OUT must be under /data/dlehddnjs245, got: $OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT" logs

LAYERS="${LAYERS:-all}"
ROW_CHUNK="${ROW_CHUNK:-32}"
echo "Job ${SLURM_JOB_ID} on $(hostname)"
echo "MODEL_PATH=$MODEL_PATH  PYTHON_BIN=$PYTHON_BIN  VIRTUAL_ENV=$VIRTUAL_ENV  OUT=$OUT  slot=$SLOT  expect=$EXPECT  layers=$LAYERS  row_chunk=$ROW_CHUNK"
echo "commit $(git rev-parse HEAD)  dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
df -h "$OUT" | tail -1 || true

# Not exec: keep bash alive so the EXIT trap removes this job's own TMPDIR
"$PYTHON_BIN" scripts/analysis/dump_v2v_attn.py \
    --model_path "$MODEL_PATH" \
    --out "$OUT" \
    --slot "$SLOT" \
    --expect_video "$EXPECT" \
    --layers "$LAYERS" \
    --row_chunk "$ROW_CHUNK" \
    "$@"
