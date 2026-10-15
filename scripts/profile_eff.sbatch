#!/usr/bin/env bash
#SBATCH -J ipv-profile-eff
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 08:00:00
#SBATCH -o logs/slurm-profile-eff-%j.out
#
# Efficiency profile (qwen_inference_ovu.py --profile_eff) on the first 10 Video-MME videos of each duration,
# one process on one GPU. Submit from the repository root; configure with environment variables, pass extra
# arguments (e.g. --kv_bits 4) through:
#   BLOCK_SIZE=32 COMPRESS_FRAMES=24 EXP_TAG=prof_int4 sbatch scripts/profile_eff.sbatch --kv_bits 4
# Then: python scripts/summarize_profile_eff.py <PROFILE_OUT of each run>
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f qwen_inference_ovu.py ]]; then
    echo "Submit from the InfiniPot-V repository root." >&2
    exit 1
fi
source env.sh
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN. Run bash scripts/setup_env.sh." >&2
    exit 1
fi

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
BLOCK_SIZE="${BLOCK_SIZE:-32}"
COMPRESS_FRAMES="${COMPRESS_FRAMES:-24}"
OUTPUT_DIR="${OUTPUT_DIR:-results/profile_eff}"
EXP_TAG="${EXP_TAG:-videomme_${BLOCK_SIZE}_${COMPRESS_FRAMES}_infinipot-v_768f_profile}"
PROFILE_OUT="${PROFILE_OUT:-$OUTPUT_DIR/${MODEL##*/}/$EXP_TAG}"

# Compute nodes must not download: load the model from its local snapshot and go offline.
source scripts/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

echo "Job $SLURM_JOB_ID on $(hostname): $MODEL block=$BLOCK_SIZE compress=$COMPRESS_FRAMES tag=$EXP_TAG extra: $*"
echo "MODEL_PATH=$MODEL_PATH  profile out: $PROFILE_OUT"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

"$PYTHON_BIN" qwen_inference_ovu.py \
    --dataset videomme --model_path "$MODEL_PATH" --use_block_processing --load_dumped \
    --block_size "$BLOCK_SIZE" --compress_frame_num "$COMPRESS_FRAMES" --compression_method infinipot-v \
    --max_frames_num 768 --num_shards 1 \
    --profile_eff --profile_videos_per_duration 10 \
    --output_dir "$OUTPUT_DIR" --exp_tag "$EXP_TAG" --profile_out "$PROFILE_OUT" "$@"
