#!/usr/bin/env bash
#SBATCH -J predecode-mlvu
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 05:00:00
#SBATCH -o /data/dlehddnjs245/projects/InfiniPot-V/predecode/logs/predecode-%x-%A_%a.out
#
# CPU-only pre-decode of the MLVU --load_dumped inputs (Qwen2-VL-7B, 768 frames, max_pixels 0,
# total_pixels 19267584), split by video over the array. Existing dumps are skipped, so resubmitting resumes.
# Peak RSS grows with native resolution, so videos go to three tiers (by width x height in mlvu_ffprobe.csv),
# each submitted with its own --mem (>= 2x the peak RSS measured for that tier) and array size:
#   cd /data/dlehddnjs245/projects/InfiniPot-V/predecode
#   TIER=light sbatch -J predecode-mlvu-light --array=0-2 --mem=32G  predecode_mlvu.sbatch  # <=1280x720, 933 videos
#   TIER=mid   sbatch -J predecode-mlvu-mid   --array=0-1 --mem=64G  predecode_mlvu.sbatch  # <=1920x1080, 240 videos
#   TIER=xl    sbatch -J predecode-mlvu-xl    --array=0   --mem=160G predecode_mlvu.sbatch  # larger, 36 videos
# The site plugin raises CPU-only requests to 8 CPUs; decoding uses ~1.5 cores, the rest is idle.
set -euo pipefail

WORKTREE=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro
PREDECODE=/data/dlehddnjs245/projects/InfiniPot-V/predecode
case "${TIER:?Set TIER=light, mid or xl}" in
    light) bounds=(--min_frame_pixels 0 --max_frame_pixels $((1280 * 720))) ;;
    mid) bounds=(--min_frame_pixels $((1280 * 720)) --max_frame_pixels $((1920 * 1080))) ;;
    xl) bounds=(--min_frame_pixels $((1920 * 1080)) --max_frame_pixels 0) ;;
    *) echo "Unknown TIER=$TIER" >&2; exit 1 ;;
esac

source "$WORKTREE/env.sh"
source "$WORKTREE/scripts/resolve_model.sh" Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false

echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname): TIER=$TIER ${bounds[*]}"
/usr/bin/time -v "$WORKTREE/.venv/bin/python" "$PREDECODE/predecode_mlvu.py" \
    --worktree "$WORKTREE" --model_path "$MODEL_PATH" \
    --max_frames_num 768 --video_max_pixels 0 --video_total_pixels 19267584 \
    --manifest "$PREDECODE/mlvu_ffprobe.csv" "${bounds[@]}" \
    --num_tasks "${SLURM_ARRAY_TASK_COUNT:-1}" --task_index "$((${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0}))"
