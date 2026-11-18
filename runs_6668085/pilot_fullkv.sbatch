#!/usr/bin/env bash
#SBATCH -p batch_ugrad
#SBATCH -J ipv-pilot-fullkv
#SBATCH --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --mem-per-cpu=6G
#SBATCH -t 00:45:00
#SBATCH -o /data/dlehddnjs245/projects/InfiniPot-V/runs_6668085/logs/pilot-%j.out
set -euo pipefail
cd /data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/kivi-main; source env.sh
source scripts/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TMPDIR=/data/dlehddnjs245/tmp/slurm-$SLURM_JOB_ID
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
PY=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro/.venv/bin/python
srun --gpu-bind=single:1 $PY qwen_inference_ovu.py --dataset $DS --output_dir /data/dlehddnjs245/projects/InfiniPot-V/runs_6668085/pilot --exp_tag pilot_fullkv_$DS \
  --model_path "$MODEL_PATH" --use_block_processing --block_size 32 --compress_frame_num 0 --compression_method none \
  --max_frames_num 768 --load_dumped --num_shards $NS --shard_index $SI \
  --video_max_pixels 0 --video_total_pixels 19267584 --kv_bits 16 --low_mem_prefill on
