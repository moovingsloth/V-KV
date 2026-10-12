#!/usr/bin/env bash
# Guarded submission of the PR #4 reproduction (budget 6kf = 46 / 34 frames) with scripts/eval_ovu_slurm.sbatch.
# Refuses to call sbatch unless BLOCK_SIZE=46 and COMPRESS_FRAMES=34 are set explicitly, so the sbatch defaults
# (32 / 24) cannot slip in. Arguments are forwarded to sbatch unchanged.
#
#   MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
#   MAX_FRAMES=768 EXP_TAG=<tag> bash scripts/submit_pr4_repro.sh [sbatch args] [extra eval args]
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ "${BLOCK_SIZE-}" != 46 || "${COMPRESS_FRAMES-}" != 34 ]]; then
    echo "submit_pr4_repro: refusing to submit: need BLOCK_SIZE=46 COMPRESS_FRAMES=34," \
        "got BLOCK_SIZE=${BLOCK_SIZE-<unset>} COMPRESS_FRAMES=${COMPRESS_FRAMES-<unset>}" >&2
    exit 1
fi

for var in MODEL DATASET EXP_TAG BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES METHOD; do
    echo "submit_pr4_repro: $var=${!var-<unset>}" >&2
done

# eval_ovu_slurm.sbatch must be submitted from the repository root (it runs from SLURM_SUBMIT_DIR).
cd "$ROOT"
exec sbatch "$ROOT/scripts/eval_ovu_slurm.sbatch" "$@"
