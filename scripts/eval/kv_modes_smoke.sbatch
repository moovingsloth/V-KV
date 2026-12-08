#!/usr/bin/env bash
#SBATCH -J kvq-smoke
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:30:00
#SBATCH -o logs/slurm-%j.out
#
# One RTX 3090: unit tests (incl. FlashAttention vs math), then the same inputs under
#   fp16 (original eviction) / fp16_lowmem (same non-KV savings as the INT modes) / int4 / int2,
# each in its own process so every peak-memory number is measured independently.
# Inputs: the README sample video and 1/300 of Video-MME (3 videos, 9 questions).
# Submit from the repository root:  sbatch scripts/eval/kv_modes_smoke.sbatch
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f vkv/quant_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/setup/aurora_env.sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$PYTHON_BIN" -m unittest discover -s tests -v

OUT=results/kv_modes_smoke/${SLURM_JOB_ID}  # per job: runs resume from partial.jsonl
MODEL_NAME=$(basename "$MODEL_PATH")
common=(--model_path "$MODEL_PATH" --use_block_processing --block_size 32 --compress_frame_num 24
        --compression_method infinipot-v --max_frames_num 768)
declare -A MODES=([fp16]="--kv_bits 16" [fp16_lowmem]="--kv_bits 16 --low_mem_prefill on"
                  [int4]="--kv_bits 4" [int2]="--kv_bits 2")
ORDER=(fp16 fp16_lowmem int4 int2)

for name in "${ORDER[@]}"; do
    # shellcheck disable=SC2086
    "$PYTHON_BIN" -m vkv.qwen_inference_ovu --dataset sample --output_dir "$OUT/sample" --exp_tag "$name" \
        "${common[@]}" ${MODES[$name]} --verbose
done
for name in "${ORDER[@]}"; do
    # shellcheck disable=SC2086
    "$PYTHON_BIN" -m vkv.qwen_inference_ovu --dataset videomme --data_path "$VIDEOMME_PATH" --load_dumped \
        --num_shards 300 --shard_index 0 --output_dir "$OUT/videomme" --exp_tag "$name" \
        "${common[@]}" ${MODES[$name]}
done

echo "=== sample (223 frames) ==="
"$PYTHON_BIN" scripts/analysis/summarize_kv_modes.py "${ORDER[@]/#/$OUT/sample/$MODEL_NAME/}" \
    --output "$OUT/sample_table.md"
echo "=== Video-MME 1/300 ==="
"$PYTHON_BIN" scripts/analysis/summarize_kv_modes.py \
    $(for n in "${ORDER[@]}"; do echo "$OUT/videomme/$MODEL_NAME/$n/shards/shard_00_of_300"; done) \
    --output "$OUT/videomme_table.md"
