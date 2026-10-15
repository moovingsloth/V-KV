#!/usr/bin/env bash
#SBATCH -J fused-agree
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 06:00:00
#SBATCH -o logs/slurm-%j.out
#
# End-to-end answer agreement, fused kernel (--fused_kv_attn) vs the PyTorch path, on 20 Video-MME videos
# (shard 0 of 45, 60 questions), Qwen2-VL-7B, paper sampling, budget 6kf (block 46 / compress 34), the cmp_* settings
# of INT4 KIVI (cmp_int4_kivi_6kf) and INT2 OSCAR (cmp_oscar_int2_6kf). The four runs go one after the other on one
# GPU; scripts/fused_agreement.py compares them. Submit from the repository root: sbatch scripts/fused_agreement.sbatch
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f fused_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/aurora_env.sh
source scripts/fused_env.sh
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader
MODEL_PATH=/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct
ROT_DIR=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096
OUT=${AGREE_OUT:-results/fused_agreement}
# RUNS: which <mode>_<path> runs (default: the four of job 113644); fp16_torch = FP16 KV baseline, same settings
RUNS=${RUNS:-"int4_kivi_torch int4_kivi_fused int2_oscar_torch int2_oscar_fused"}
common=(--model_path "$MODEL_PATH" --dataset videomme --data_path "$VIDEOMME_PATH" --load_dumped
        --use_block_processing --block_size 46 --compress_frame_num 34 --compression_method infinipot-v
        --max_frames_num 768 --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
        --num_shards 45 --shard_index 0 --output_dir "$OUT")
declare -A MODES=([int4_kivi]="--kv_bits 4 --kv_quantizer kivi"
                  [int2_oscar]="--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR"
                  [fp16]="--kv_bits 16")
echo "git $(git rev-parse HEAD) dirty=$([[ -n $(git status --porcelain --untracked-files=no) ]] && echo 1 || echo 0)"
for run in $RUNS; do
    m=${run%_*}; path=${run##*_}
    extra=()
    if [[ $path == fused ]]; then extra=(--fused_kv_attn); fi
    # shellcheck disable=SC2086
    "$PYTHON_BIN" qwen_inference_ovu.py "${common[@]}" ${MODES[$m]} "${extra[@]}" --exp_tag "$run" || echo "run $run failed"
done
modes=$(for r in $RUNS; do if [[ $r == *_fused ]]; then echo "${r%_fused}"; fi; done | sort -u)
"$PYTHON_BIN" scripts/fused_agreement.py "$OUT" ${modes:+--modes $modes}
if [[ "${WITH_MICRO:-0}" == 1 ]]; then
    "$PYTHON_BIN" scripts/bench_fused_decode.py --micro --out "$OUT/micro" || echo "micro failed"
fi
