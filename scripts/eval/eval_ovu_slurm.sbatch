#!/usr/bin/env bash
#SBATCH -J infinipot-v
#SBATCH -p batch_ugrad
#SBATCH --array=0-3
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 08:00:00
#SBATCH -o logs/slurm-%A_%a.out
#
# Offline video understanding eval (scripts/eval/run_ovu.sh) split by video over array tasks x workers,
# one Qwen-VL-7B replica per RTX 3090. Default 4 tasks x 4 GPUs = 16 shards.
# Submit from the repository root; configure with environment variables:
#   MODEL=Qwen/Qwen2.5-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v \
#   BLOCK_SIZE=32 COMPRESS_FRAMES=24 MAX_FRAMES=768 sbatch scripts/eval/eval_ovu_slurm.sbatch [extra args]
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
if [[ ! -f vkv/qwen_inference_ovu.py ]]; then
    echo "Submit from the InfiniPot-V repository root." >&2
    exit 1
fi
source env.sh
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python not found: $PYTHON_BIN. Run bash scripts/setup/setup_env.sh." >&2
    exit 1
fi

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATASET="${DATASET:-videomme}"
METHOD="${METHOD:-infinipot-v}"
BLOCK_SIZE="${BLOCK_SIZE:-32}"
COMPRESS_FRAMES="${COMPRESS_FRAMES:-24}"
MAX_FRAMES="${MAX_FRAMES:-768}"
OUTPUT_DIR="${OUTPUT_DIR:-results/ovu}"
EXP_TAG="${EXP_TAG:-${DATASET}_${BLOCK_SIZE}_${COMPRESS_FRAMES}_${METHOD}_${MAX_FRAMES}f}"

# Compute nodes must not download: load the model from its local snapshot and go offline.
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

array_task_id="${SLURM_ARRAY_TASK_ID:-0}"
array_task_min="${SLURM_ARRAY_TASK_MIN:-0}"
array_task_count="${SLURM_ARRAY_TASK_COUNT:-1}"
num_workers="${SLURM_NTASKS:-1}"
if [[ -n "${TOTAL_SHARDS:-}" ]]; then
    # Set by the submitter (e.g. scripts/eval/submit_headmix_eval.sh, TOTAL_SHARDS=4 with --array=0-3 --ntasks=1): array
    # task i runs shards i*workers.., so a subset of the array (--array=0,2) reruns exactly those shards of the run
    if [[ ! "$TOTAL_SHARDS" =~ ^[1-9][0-9]*$ ]] \
        || ((array_task_id * num_workers + num_workers > TOTAL_SHARDS)); then
        echo "TOTAL_SHARDS=$TOTAL_SHARDS does not cover array task $array_task_id x $num_workers workers" >&2
        exit 1
    fi
    export SHARD_OFFSET=$((array_task_id * num_workers))
else
    export TOTAL_SHARDS=$((array_task_count * num_workers))
    export SHARD_OFFSET=$(((array_task_id - array_task_min) * num_workers))
fi
export RUN_DIR="$OUTPUT_DIR/${MODEL##*/}/$EXP_TAG"
mkdir -p "$RUN_DIR/logs"
export MODEL_PATH DATASET METHOD BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES OUTPUT_DIR EXP_TAG

echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${array_task_id} on $(hostname): $MODEL $DATASET $METHOD"
echo "block=$BLOCK_SIZE compress=$COMPRESS_FRAMES max_frames=$MAX_FRAMES shards $SHARD_OFFSET..$((SHARD_OFFSET + num_workers - 1)) of $TOTAL_SHARDS"
echo "MODEL_PATH=$MODEL_PATH  run dir: $RUN_DIR"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

# Each worker sees its own GPU(s) from cuda:0. A shard whose results.json exists is skipped, so resubmitting resumes.
# Pass --gpus-per-task=2 to sbatch to split one replica over two GPUs (device_map=auto) if it does not fit.
gpus_per_worker="${SLURM_GPUS_PER_TASK:-1}"
gpu_args=(--gpus-per-task="$gpus_per_worker")
((gpus_per_worker == 1)) && gpu_args+=(--gpu-bind=single:1)
# Python stdout / stderr go to the per-worker files under $RUN_DIR/logs; if srun fails, copy the tail of each worker's
# stderr into this job's slurm log so the traceback is visible there too.
srun_rc=0
srun --ntasks="$num_workers" "${gpu_args[@]}" --kill-on-bad-exit=1 \
    --output="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.out" \
    --error="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.err" \
    bash -c '
        shard=$((SHARD_OFFSET + SLURM_PROCID))
        tag=$(printf "shard_%02d_of_%02d" "$shard" "$TOTAL_SHARDS")
        if [[ -f "$RUN_DIR/shards/$tag/results.json" ]]; then
            echo "$tag already done"; exit 0
        fi
        exec "$PYTHON_BIN" -m vkv.qwen_inference_ovu \
            --dataset "$DATASET" --output_dir "$OUTPUT_DIR" --exp_tag "$EXP_TAG" \
            --model_path "$MODEL_PATH" --use_block_processing --block_size "$BLOCK_SIZE" \
            --compress_frame_num "$COMPRESS_FRAMES" --compression_method "$METHOD" \
            --max_frames_num "$MAX_FRAMES" --load_dumped \
            --num_shards "$TOTAL_SHARDS" --shard_index "$shard" "$@"
    ' infinipot-v-eval "$@" || srun_rc=$?
if ((srun_rc != 0)); then
    echo "srun failed (exit $srun_rc); worker stderr tails from $RUN_DIR/logs:"
    for f in "$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-"*.err; do
        [[ -f "$f" ]] || continue
        echo "===== $f (last 40 lines)"
        tail -n 40 "$f"
    done
    exit "$srun_rc"
fi

# Merge when every shard is done. A 1-GPU / single-shard run writes flat results under
# $RUN_DIR (no shards/), so treat that as already complete and skip find/merge.
if [[ -f "$RUN_DIR/results.json" ]] && (( TOTAL_SHARDS == 1 )); then
    echo "Single-shard flat results at $RUN_DIR (no merge needed)"
elif [[ -d "$RUN_DIR/shards" ]]; then
    completed=$(find "$RUN_DIR/shards" -path "*_of_$(printf %02d "$TOTAL_SHARDS")/results.json" | wc -l)
    echo "Completed shards: $completed/$TOTAL_SHARDS"
    if ((completed == TOTAL_SHARDS)) && mkdir "$RUN_DIR/.merge.lock" 2>/dev/null; then
        "$PYTHON_BIN" scripts/eval/merge_shards.py "$RUN_DIR"
    fi
else
    echo "No results.json and no shards/ under $RUN_DIR" >&2
    exit 1
fi
