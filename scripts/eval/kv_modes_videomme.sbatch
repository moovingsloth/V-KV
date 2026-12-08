#!/usr/bin/env bash
#SBATCH -J kvq-videomme
#SBATCH -p batch_ugrad
#SBATCH --array=0-2
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm-%A_%a.out
#
# Full Video-MME (2700 questions) for FP16 eviction / recent FP16 + INT4 / recent FP16 + INT2.
# Array task i runs KV_MODES[i]; its 4 workers (1 RTX 3090 each) split the videos, then the task merges them.
# Same model, frames, questions and budgets (block_size=32, compress_frame_num=24 FP16-equivalent) in every mode.
# Submit from the repository root:  sbatch scripts/eval/kv_modes_videomme.sbatch
# Resubmitting resumes: finished shards are skipped and unfinished ones continue from partial.jsonl.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f vkv/quant_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/setup/aurora_env.sh

KV_MODES=(16 4 2)
export KV_BITS=${KV_MODES[${SLURM_ARRAY_TASK_ID:-0}]}
export BLOCK_SIZE=${BLOCK_SIZE:-32} COMPRESS_FRAMES=${COMPRESS_FRAMES:-24} MAX_FRAMES=${MAX_FRAMES:-768}
export OUTPUT_DIR=${OUTPUT_DIR:-results/kv_modes}
export EXP_TAG=videomme_b${BLOCK_SIZE}_c${COMPRESS_FRAMES}_f${MAX_FRAMES}_kv${KV_BITS}
export NUM_SHARDS=${SLURM_NTASKS:-4}
RUN_DIR="$OUTPUT_DIR/$(basename "$MODEL_PATH")/$EXP_TAG"
export RUN_DIR
mkdir -p "$RUN_DIR/logs"

echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname): kv_bits=$KV_BITS -> $RUN_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

srun --ntasks="$NUM_SHARDS" --gpus-per-task=1 --kill-on-bad-exit=1 \
    --output="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.out" \
    --error="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.err" \
    bash -c '
        tag=$(printf "shard_%02d_of_%02d" "$SLURM_PROCID" "$NUM_SHARDS")
        if [[ -f "$RUN_DIR/shards/$tag/results.json" ]]; then echo "$tag already done"; exit 0; fi
        echo "$tag on GPU ${CUDA_VISIBLE_DEVICES:-?}"
        exec "$PYTHON_BIN" -m vkv.qwen_inference_ovu --dataset videomme --data_path "$VIDEOMME_PATH" --load_dumped \
            --model_path "$MODEL_PATH" --output_dir "$OUTPUT_DIR" --exp_tag "$EXP_TAG" \
            --use_block_processing --block_size "$BLOCK_SIZE" --compress_frame_num "$COMPRESS_FRAMES" \
            --compression_method infinipot-v --max_frames_num "$MAX_FRAMES" --kv_bits "$KV_BITS" \
            --num_shards "$NUM_SHARDS" --shard_index "$SLURM_PROCID"
    '

"$PYTHON_BIN" scripts/eval/merge_shards.py "$RUN_DIR"
