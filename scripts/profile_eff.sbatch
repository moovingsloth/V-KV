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
# Fused INT KV attention: add --fused (or --fused_kv_attn) with --kv_bits 4 / 2; the fused kernel's JIT toolchain
# (scripts/fused_env.sh, FUSED_EXT_DIR) is set up exactly as in eval_ovu_slurm.sbatch, and the profile records
# fused_kv_attn / fused_max_q / fused_startup_s and the attention calls per path (fused_calls, attn_calls):
#   EXP_TAG=prof_int4_fused sbatch scripts/profile_eff.sbatch --kv_bits 4 --kv_quantizer kivi --fused
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f qwen_inference_ovu.py ]]; then
    echo "Submit from the InfiniPot-V repository root." >&2
    exit 1
fi
source env.sh
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN. Run bash scripts/setup_env.sh." >&2
    exit 1
fi
# --fused / --fused_kv_attn: toolchain of the fused KV kernel's JIT build (scripts/fused_env.sh keeps the PYTHON_BIN
# exported above). One build dir per worktree (FUSED_EXT_DIR, default kivi-build/ext-<worktree dir name>), so
# checkouts with other kernel sources never load or overwrite each other's .so.
for arg in "$@"; do
    if [[ "$arg" == --fused || "$arg" == --fused_kv_attn ]]; then
        export FUSED_EXT_DIR="${FUSED_EXT_DIR:-/data/dlehddnjs245/cache/kivi-build/ext-$(basename "$PWD")}"
        case "$FUSED_EXT_DIR" in
            /data/dlehddnjs245/*) ;;
            *) echo "FUSED_EXT_DIR must be under /data/dlehddnjs245: $FUSED_EXT_DIR" >&2; exit 1 ;;
        esac
        source scripts/fused_env.sh
        echo "fused KV kernel: CUDA_HOME=$CUDA_HOME FUSED_EXT_DIR=$FUSED_EXT_DIR"
        break
    fi
done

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
