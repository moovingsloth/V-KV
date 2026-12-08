#!/usr/bin/env bash
#SBATCH -J infinipot-v-smoke
#SBATCH -p debug_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 00:40:00
#SBATCH -o logs/slurm-%j.out
#
# One RTX 3090: driver/flash-attn check, the README sample, then 1/300 of Video-MME (3 videos, 9 questions)
# to calibrate per-question time before the 16-GPU run. Results go to results/smoke (not merged).
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
source env.sh
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
source scripts/setup/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false

nvidia-smi
.venv/bin/python - <<'EOF'
import torch, flash_attn
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 8, 64, device="cuda", dtype=torch.bfloat16)
flash_attn_func(q, q, q, causal=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      "sm", torch.cuda.get_device_capability(0), "flash_attn", flash_attn.__version__, "OK")
EOF

common=(--model_path "$MODEL_PATH" --use_block_processing --block_size 32 --compress_frame_num 24
        --compression_method infinipot-v --max_frames_num 768)
# Extra arguments (e.g. --block_size -1 for full KV) override the defaults above for the Video-MME run.
if [[ -z "${SKIP_SAMPLE:-}" ]]; then
    /usr/bin/time -v .venv/bin/python -m vkv.qwen_inference_ovu --dataset sample --output_dir results/smoke \
        --exp_tag sample "${common[@]}" --verbose
fi
/usr/bin/time -v .venv/bin/python -m vkv.qwen_inference_ovu --dataset videomme --output_dir results/smoke \
    --exp_tag "${SMOKE_TAG:-videomme_1of300}" "${common[@]}" --load_dumped --num_shards 300 --shard_index 0 \
    --verbose "$@"
