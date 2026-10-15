#!/usr/bin/env bash
#SBATCH -J fused-agree-dev
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 72:00:00
#SBATCH -o logs/slurm-%j.out
#
# End-to-end answer agreement, fused kernel (--fused_kv_attn) vs the PyTorch dequant path, in the accuracy-table
# setup (scripts/submit_dev_queue.sh): Video-MME dev subset (videomme_dev20_seed0.txt, random 20% of the videos,
# seed 0), Qwen2-VL-7B, paper sampling, InfiniPot-V eviction (TaR + VaN + pooling) on INT4 KIVI and INT2 OSCAR,
# budgets 3k (block 23 / compress 17) and 6k (46 / 34), recent FP16 frames at the default int(0.125 x block).
# Runs go one after the other on one GPU and resume from partial.jsonl when resubmitted.
#   sbatch scripts/fused_agreement_dev.sbatch [run ...]     (default: all; run = <mode>_<budget>, e.g. int4_kivi_6k)
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f fused_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/aurora_env.sh
source scripts/fused_env.sh
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader
git log --oneline -1 || true
MODEL_PATH=/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct
ROT_DIR=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096
DEV_LIST=${DEV_LIST:-/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt}
OUT=results/fused_agreement_dev
common=(--model_path "$MODEL_PATH" --dataset videomme --data_path "$VIDEOMME_PATH" --load_dumped
        --use_block_processing --compression_method infinipot-v --max_frames_num 768
        --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
        --video_list "$DEV_LIST" --output_dir "$OUT")
declare -A MODES=([int4_kivi]="--kv_bits 4 --kv_quantizer kivi"
                  [int2_oscar]="--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR")
declare -A BUDGETS=([3k]="--block_size 23 --compress_frame_num 17" [6k]="--block_size 46 --compress_frame_num 34")
RUNS=("$@"); ((${#RUNS[@]})) || RUNS=(int4_kivi_6k int2_oscar_6k int4_kivi_3k int2_oscar_3k)
for run in "${RUNS[@]}"; do
    m=${run%_*}; b=${run##*_}
    for path in torch fused; do
        extra=(); [[ $path == fused ]] && extra=(--fused_kv_attn)
        echo "=== ${run}_${path} ==="
        # shellcheck disable=SC2086
        "$PYTHON_BIN" qwen_inference_ovu.py "${common[@]}" ${MODES[$m]} ${BUDGETS[$b]} "${extra[@]}" --exp_tag "${run}_${path}"
    done
    "$PYTHON_BIN" scripts/fused_agreement.py "$OUT" --modes "${RUNS[@]}" || true
done
