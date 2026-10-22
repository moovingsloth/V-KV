#!/usr/bin/env bash
# One-GPU, five-question Video-MME dev smoke: INT4 KIVI g64, 3K, adaptive pooling.
# Run inside a one-GPU allocation on seraph; this script submits nothing.
#   cd /data/dlehddnjs245/projects/InfiniPot-V-wt/van-granularity
#   bash scripts/smoke_van_granularity.sh
#
# Example main runs (dev540 = dev20_seed0 video subset, 540 questions; no max_samples).
# These commands are examples only, never executed by this script:
#   DEV_LIST=/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt NTASKS=4 EXTRA_ARGS="--van_granularity frame" TAG_SUFFIX=_vanframe bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
#   DEV_LIST=/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt NTASKS=4 EXTRA_ARGS="--van_granularity segment --van_segment_frames 4" TAG_SUFFIX=_vanseg4 bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
# Main examples use the queue's default pooling off; append --adaptive_pooling to
# EXTRA_ARGS and choose a distinct TAG_SUFFIX to match the smoke's pooling on.
set -euo pipefail
trap 'exit 1' ERR

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_DIR"
die() { echo "smoke_van_granularity: $*" >&2; exit 1; }
[[ "$REPO_DIR" == /data/dlehddnjs245/projects/InfiniPot-V-wt/van-granularity ]] || die "unexpected worktree: $REPO_DIR"
source env.sh
PYTHON_BIN=${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python}
DEV_LIST=${DEV_LIST:-/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt}
EXP_TAG=${EXP_TAG:-smoke_van_g64_3k_$(date +%Y%m%d_%H%M%S)_$$}
OUTPUT_DIR=results/ovu
for p in "$(realpath -m "$PYTHON_BIN")" "$(realpath -m "$DEV_LIST")" "$TMPDIR"; do
    [[ "$p" == /data/dlehddnjs245/* ]] || die "path outside /data/dlehddnjs245: $p"
done
[[ -x "$PYTHON_BIN" ]] || die "Python not found: $PYTHON_BIN"
[[ -f "$DEV_LIST" ]] || die "video list not found: $DEV_LIST"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ -n "$CUDA_VISIBLE_DEVICES" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || die "use exactly one GPU"
source scripts/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/smoke-van-$$
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

# Check all destinations before starting; an existing directory would resume.
for mode in token frame segment; do
    [[ ! -e "$OUTPUT_DIR/Qwen2-VL-7B-Instruct/${EXP_TAG}_$mode" ]] || die "output exists: ${EXP_TAG}_$mode"
done
echo "commit $(git log --oneline -1) MODEL_PATH=$MODEL_PATH"
for mode in token frame segment; do
    segment_frames=1
    [[ "$mode" != segment ]] || segment_frames=4
    tag=${EXP_TAG}_$mode
    run_dir=$OUTPUT_DIR/Qwen2-VL-7B-Instruct/$tag
    mkdir -p "$run_dir/logs"
    "$PYTHON_BIN" qwen_inference_ovu.py \
        --dataset videomme --output_dir "$OUTPUT_DIR" --exp_tag "$tag" \
        --model_path "$MODEL_PATH" --use_block_processing --block_size 23 \
        --compress_frame_num 17 --compression_method infinipot-v \
        --max_frames_num 768 --load_dumped --num_shards 1 --shard_index 0 \
        --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 \
        --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 \
        --video_list "$DEV_LIST" --adaptive_pooling --max_samples 5 \
        --van_granularity "$mode" --van_segment_frames "$segment_frames" --van_agg mean \
        2>&1 | tee "$run_dir/logs/smoke.log"
    "$PYTHON_BIN" scripts/check_van_budget.py "$run_dir/results.json" \
        --granularity "$mode" --segment-frames "$segment_frames" --expected-rows 5
done
