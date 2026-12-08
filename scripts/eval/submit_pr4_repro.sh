#!/usr/bin/env bash
# Guarded submission of the PR #4 reproduction (budget 6kf = 46 / 34 frames) with scripts/eval/eval_ovu_slurm.sbatch.
# Refuses to call sbatch unless BLOCK_SIZE=46 and COMPRESS_FRAMES=34 are set explicitly, so the sbatch defaults
# (32 / 24) cannot slip in. Also refuses arguments that would override the budget: --block_size /
# --compress_frame_num (eval args: also argparse abbreviations such as --block=32), --kv_budget and its
# abbreviations, an sbatch --export that drops the environment (NONE, no ALL) or sets BLOCK_SIZE /
# COMPRESS_FRAMES to other values, and sbatch --export-file (and its abbreviations). sbatch always gets --export=ALL
# as its last option, so neither a user --export nor SBATCH_EXPORT in the environment decides what the job inherits.
#
#   MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
#   MAX_FRAMES=768 EXP_TAG=<tag> bash scripts/eval/submit_pr4_repro.sh [sbatch opts] [-- eval args]
#
# Arguments before the first '--' go to sbatch (before the script path), arguments after it go to the eval
# (after the script path); without '--' all arguments are sbatch options. All are forwarded unchanged, followed by
# --export=ALL on the sbatch side.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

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

refuse() {
    echo "submit_pr4_repro: refusing to submit: $*" >&2
    exit 1
}

# Long option arguments ("--name" / "--name=value") whose name is a non-empty prefix of one of the given option
# names, i.e. that argparse would accept as that option. A bare '--' is not matched.
abbreviates() {
    local arg=$1 name opt
    shift
    [[ "$arg" == --?* ]] || return 1
    name=${arg%%=*}
    name=${name#--}
    [[ -n "$name" ]] || return 1
    for opt; do
        [[ "$opt" == "$name"* ]] && return 0
    done
    return 1
}

override_msg="would override BLOCK_SIZE=46 COMPRESS_FRAMES=34; set them through the environment only"

# sbatch --export=VAL: the job must inherit the environment (ALL) and must not change BLOCK_SIZE / COMPRESS_FRAMES.
check_export() {
    local val=$1 shown=$2 rest tok has_all=0
    rest=$val,
    while [[ -n "$rest" ]]; do
        tok=${rest%%,*}
        rest=${rest#*,}
        case "${tok^^}" in
            NONE | NIL) refuse "sbatch option '$shown' drops the environment ($override_msg)" ;;
        esac
        case "$tok" in
            ALL) has_all=1 ;;
            BLOCK_SIZE=*) [[ "$tok" == BLOCK_SIZE=46 ]] || refuse "sbatch option '$shown' $override_msg" ;;
            COMPRESS_FRAMES=*) [[ "$tok" == COMPRESS_FRAMES=34 ]] || refuse "sbatch option '$shown' $override_msg" ;;
        esac
    done
    ((has_all)) || refuse "sbatch option '$shown' does not export ALL, so BLOCK_SIZE=46 COMPRESS_FRAMES=34" \
        "would not reach the job"
}

for ((i = 0; i < ${#sbatch_opts[@]}; i++)); do
    arg=${sbatch_opts[i]}
    case "$arg" in
        --block_size | --block_size=* | --compress_frame_num | --compress_frame_num=*)
            refuse "argument '$arg' $override_msg"
            ;;
        --export=*)
            check_export "${arg#--export=}" "$arg"
            ;;
        --export)
            ((i + 1 < ${#sbatch_opts[@]})) || refuse "sbatch option '--export' has no value"
            check_export "${sbatch_opts[i + 1]}" "--export ${sbatch_opts[i + 1]}"
            ;;
        # --export-file and its abbreviations (--export-f, ...): variables from a file could change BLOCK_SIZE /
        # COMPRESS_FRAMES without showing up here.
        --export-*)
            refuse "sbatch option '$arg' (--export-file) could override BLOCK_SIZE=46 COMPRESS_FRAMES=34"
            ;;
    esac
    if abbreviates "$arg" kv_budget; then
        refuse "argument '$arg' would override the budget given by BLOCK_SIZE=46 COMPRESS_FRAMES=34"
    fi
done

for arg in "${eval_args[@]}"; do
    if abbreviates "$arg" block_size compress_frame_num; then
        refuse "argument '$arg' $override_msg"
    fi
    if abbreviates "$arg" kv_budget; then
        refuse "argument '$arg' would override the budget given by BLOCK_SIZE=46 COMPRESS_FRAMES=34"
    fi
done

for var in MODEL DATASET EXP_TAG BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES METHOD; do
    echo "submit_pr4_repro: $var=${!var-<unset>}" >&2
done

# eval_ovu_slurm.sbatch must be submitted from the repository root (it runs from SLURM_SUBMIT_DIR).
# The last --export on the command line wins over earlier ones and over SBATCH_EXPORT.
cd "$ROOT"
exec sbatch "${sbatch_opts[@]}" --export=ALL "$ROOT/scripts/eval/eval_ovu_slurm.sbatch" "${eval_args[@]}"
