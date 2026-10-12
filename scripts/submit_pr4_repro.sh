#!/usr/bin/env bash
# Guarded submission of the PR #4 reproduction (budget 6kf = 46 / 34 frames) with scripts/eval_ovu_slurm.sbatch.
# Refuses to call sbatch unless BLOCK_SIZE=46 and COMPRESS_FRAMES=34 are set explicitly, so the sbatch defaults
# (32 / 24) cannot slip in, and refuses --block_size / --compress_frame_num arguments, which would override them.
#
#   MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
#   MAX_FRAMES=768 EXP_TAG=<tag> bash scripts/submit_pr4_repro.sh [sbatch opts] [-- eval args]
#
# Arguments before the first '--' go to sbatch (before the script path), arguments after it go to the eval
# (after the script path); without '--' all arguments are sbatch options. All are forwarded unchanged.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ "${BLOCK_SIZE-}" != 46 || "${COMPRESS_FRAMES-}" != 34 ]]; then
    echo "submit_pr4_repro: refusing to submit: need BLOCK_SIZE=46 COMPRESS_FRAMES=34," \
        "got BLOCK_SIZE=${BLOCK_SIZE-<unset>} COMPRESS_FRAMES=${COMPRESS_FRAMES-<unset>}" >&2
    exit 1
fi

sbatch_opts=()
eval_args=()
while (($#)); do
    if [[ "$1" == -- ]]; then
        shift
        eval_args=("$@")
        break
    fi
    sbatch_opts+=("$1")
    shift
done

for arg in "${sbatch_opts[@]}" "${eval_args[@]}"; do
    case "$arg" in
        --block_size | --block_size=* | --compress_frame_num | --compress_frame_num=*)
            echo "submit_pr4_repro: refusing to submit: argument '$arg' would override" \
                "BLOCK_SIZE=46 COMPRESS_FRAMES=34; set them through the environment only" >&2
            exit 1
            ;;
    esac
done

for var in MODEL DATASET EXP_TAG BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES METHOD; do
    echo "submit_pr4_repro: $var=${!var-<unset>}" >&2
done

# eval_ovu_slurm.sbatch must be submitted from the repository root (it runs from SLURM_SUBMIT_DIR).
cd "$ROOT"
exec sbatch "${sbatch_opts[@]}" "$ROOT/scripts/eval_ovu_slurm.sbatch" "${eval_args[@]}"
