#!/usr/bin/env bash
#SBATCH -J predecode-mlvu-mid-t0
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH -t 05:00:00
#SBATCH -o /data/dlehddnjs245/projects/InfiniPot-V/predecode/logs/predecode-%x-%j.out
#
# One-off: mid tier task_index=0 only (same split as array job 112772_0), 160G after 64G OOM.
# Existing dumps are skipped.
set -euo pipefail

WORKTREE=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro
PREDECODE=/data/dlehddnjs245/projects/InfiniPot-V/predecode
bounds=(--min_frame_pixels $((1280 * 720)) --max_frame_pixels $((1920 * 1080)))

source "$WORKTREE/env.sh"
source "$WORKTREE/scripts/resolve_model.sh" Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_JOB_ID} on $(hostname): TIER=mid mid-t0 ${bounds[*]} num_tasks=2 task_index=0 mem=160G"
/usr/bin/time -v "$WORKTREE/.venv/bin/python" "$PREDECODE/predecode_mlvu.py" \
    --worktree "$WORKTREE" --model_path "$MODEL_PATH" \
    --max_frames_num 768 --video_max_pixels 0 --video_total_pixels 19267584 \
    --manifest "$PREDECODE/mlvu_ffprobe.csv" "${bounds[@]}" \
    --num_tasks 2 --task_index 0
