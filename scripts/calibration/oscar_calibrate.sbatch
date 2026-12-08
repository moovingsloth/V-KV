#!/usr/bin/env bash
#SBATCH -J ipv-oscar-calib
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm-%j.out
#
# One RTX 3090, three steps for the OSCAR INT2 KV path (Qwen2-VL-7B, paper sampling):
#   1. scripts/calibration/oscar_calibrate.py: Q/K/V of 8 MLVU videos -> third_party/OSCAR rotations in $ROT_DIR
#   2. scripts/analysis/analyze_kv_quant.py --oscar_rotation_dir: INT4 / INT2 / OSCAR-INT2 attention error on the 9 Video-MME
#      videos of docs/kv_quant_analysis.md -> results/kv_quant_analysis_oscar
#   3. Smoke run of both evaluation modes on 1/300 of Video-MME (9 questions) at the 6K budget, plus the fake
#      quantization path with the default INT2 as a sanity check -> results/smoke/<model>/${SMOKE_TAG}_*
# Submit from the repository root:  sbatch scripts/calibration/oscar_calibrate.sbatch      (SKIP_CALIB=1 reuses $ROT_DIR)
# Extra arguments go to every OSCAR smoke run (e.g. --no_oscar_center_keys for OSCAR as published).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f vkv/quant_kv.py && -f third_party/OSCAR/rotation/compute_kv_rotation.py ]] || {
    echo "Submit from the repository root with the OSCAR submodule checked out (git submodule update --init)." >&2
    exit 1; }
source env.sh
MODEL="${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
ROT_DIR="${ROT_DIR:-results/oscar/${MODEL##*/}/mlvu_v8_t4096}"
PAPER=(--query_ratio 0.125 --video_max_pixels 0 --video_total_pixels $((24576 * 28 * 28)))

if [[ -z "${SKIP_CALIB:-}" ]]; then
    $PY scripts/calibration/oscar_calibrate.py --model_path "$MODEL_PATH" --data_path "$INFINIPOT_DATA/MLVU" \
        --output_dir "$ROT_DIR" --num_videos 8 --tokens_per_video 4096
fi

$PY scripts/analysis/analyze_kv_quant.py --model_path "$MODEL_PATH" --out results/kv_quant_analysis_oscar \
    --oscar_rotation_dir "$ROT_DIR"

common=(--dataset videomme --output_dir results/smoke --model_path "$MODEL_PATH" --use_block_processing
        --block_size 46 --compress_frame_num 34 --compression_method infinipot-v --max_frames_num 768 --load_dumped
        --num_shards 300 --shard_index 0 "${PAPER[@]}" --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR")
SMOKE_TAG=${SMOKE_TAG:-oscarc}
$PY vkv/qwen_inference_ovu.py "${common[@]}" --exp_tag "${SMOKE_TAG}_fq2_6kf" --kv_bits 16 --fake_quant_bits 2 "$@"
$PY vkv/qwen_inference_ovu.py "${common[@]}" --exp_tag "${SMOKE_TAG}_int2_6kf" --kv_bits 2 "$@"
$PY vkv/qwen_inference_ovu.py "${common[@]}" --exp_tag minmax_fq2_6kf --kv_bits 16 --fake_quant_bits 2 --kv_quantizer minmax
