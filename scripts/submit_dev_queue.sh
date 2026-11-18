#!/usr/bin/env bash
# Dev-subset queue: Video-MME ($MODEL, default Qwen2-VL-7B; paper sampling, --tar_ratio 0.5 --query_ratio 0.125) on
# the videos of --video_list, one eval_ovu_slurm.sbatch job per run with --array=0 (default 4 x GPU; NTASKS=1
# JOB_PREFIX=ipv-dev1g for 1-GPU). EXTRA_ARGS="..." appends qwen_inference_ovu.py args to every run; TAG_SUFFIX is
# appended to EXP_TAG. QUESTION_IDS=592-1,605-1 (non-empty) appends --question_ids "$QUESTION_IDS" after EXTRA_ARGS
# (only those questions of the listed videos).
#
#   bash scripts/submit_dev_queue.sh <run> [<run> ...]     (on the login node; prints "<jobid> <run>" per job)
#   DRY_RUN=1 bash scripts/submit_dev_queue.sh <run> ...   (prints the sbatch commands only)
#
# <run> = <mode>_<budget>, EXP_TAG=dev_<run>:
#   fp16_<b>             --kv_bits 16 (FP16 eviction)
#   int4_kivi_<b>        --kv_bits 4 --kv_quantizer kivi (groups of 32, residual 128)
#   int4_kivi_g<G>_<b>   ... --kivi_group_size G (e.g. g64)
#   int4_kivi_r<N>_<b>   ... --kivi_residual N (e.g. r32, r128, r256)
#   int4_oscar_<b>       --kv_bits 4 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR
#   int4_minmax_<b>      --kv_bits 4 --kv_quantizer minmax
#   int2_oscar_<b>       --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR
#   kept_int4_kivi_g<G>_<b>  --kv_bits 16 --kept_kv_bits 4 --kv_quantizer kivi --kivi_group_size G (e.g. g64): FP16
#                        eviction's tokens (equal token count), stored as real KIVI INT4 (docs/kept_kv_real.md)
#   kept_int2_oscar_<b>  --kv_bits 16 --kept_kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR: the same,
#                        OSCAR INT2
# Budgets <b> (BLOCK_SIZE / COMPRESS_FRAMES: FP16-equivalent frames before / after compression at 130 tokens per
# frame; for INT4 / INT2 these are byte budgets, for kept_* the FP16 eviction's token budgets):
#   3k = 23 / 17   4.5k = 35 / 26   6k = 46 / 34   9k = 69 / 51   12k = 92 / 68
# 4.5k is 1.5 x 3k = 0.75 x 6k = 34.5 / 25.5, rounded half up (4500 / 130 = 34.6 -> 35; 35 x 34 / 46 = 25.9 -> 26).
# Recent FP16 frames (default int(0.125 x block)): 2 / 4 / 5 / 8 / 11. --kivi_residual N keeps ceil(N / tokens per
# frame) recent frames FP16 if that is more, so with Video-MME's >= 119 tokens per frame r32 / r128 equal int4_kivi at
# every budget, and r256 (3 frames below 128 tokens per frame) differs only at 3k.
#
# Environment: DEV_LIST (video list), MODEL (HF repo id, default Qwen/Qwen2-VL-7B-Instruct; results go to
# results/ovu/<model name>/dev_<run>), ROT_DIR (OSCAR rotations of MODEL; the default is Qwen2-VL-7B's, so oscar runs
# with another MODEL need ROT_DIR), PYTHON_BIN (forwarded to the job; default: the sbatch file's .venv), DRY_RUN=1,
# FS_TIMEOUT (seconds for /data checks, default 30), EXTRA_ARGS, TAG_SUFFIX, QUESTION_IDS, NTASKS, JOB_PREFIX (above).
set -euo pipefail

FS_TIMEOUT=${FS_TIMEOUT:-30}
die() { echo "submit_dev_queue: $*" >&2; exit 1; }
(($#)) || { sed -n "2,34p" "$0" >&2; exit 1; }

DEFAULT_MODEL=Qwen/Qwen2-VL-7B-Instruct
MODEL=${MODEL:-$DEFAULT_MODEL}
rot_dir_given=${ROT_DIR:+1}

# Paths relative to the caller's directory are made absolute (symlinks kept: a venv python must stay a symlink)
DEV_LIST=$(realpath -ms "${DEV_LIST:-/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt}")
ROT_DIR=$(realpath -ms "${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}")
[[ -n "${PYTHON_BIN:-}" ]] && export PYTHON_BIN=$(realpath -ms "$PYTHON_BIN")
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PAPER=(--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125)
QIDS=()
[[ -n "${QUESTION_IDS:-}" ]] && QIDS=(--question_ids "$QUESTION_IDS")

# run -> budget (block, compress) and eval args (args); dies on an unknown run
parse_run() {
    local run=$1 mode=${1%_*}
    case "${run##*_}" in
        3k)   block=23 compress=17 ;;
        4.5k) block=35 compress=26 ;;
        6k)   block=46 compress=34 ;;
        9k)   block=69 compress=51 ;;
        12k)  block=92 compress=68 ;;
        *) die "unknown budget in $run (3k, 4.5k, 6k, 9k, 12k)" ;;
    esac
    [[ "$mode" != "$run" ]] || die "run $run has no <mode>_<budget> form"
    case "$mode" in
        fp16)          args=(--kv_bits 16) ;;
        int4_kivi)     args=(--kv_bits 4 --kv_quantizer kivi) ;;
        int4_kivi_g*)  [[ "${mode#int4_kivi_g}" =~ ^[1-9][0-9]*$ ]] || die "bad group size in $run"
                       args=(--kv_bits 4 --kv_quantizer kivi --kivi_group_size "${mode#int4_kivi_g}") ;;
        int4_kivi_r*)  [[ "${mode#int4_kivi_r}" =~ ^[0-9]+$ ]] || die "bad residual in $run"
                       args=(--kv_bits 4 --kv_quantizer kivi --kivi_residual "${mode#int4_kivi_r}") ;;
        int4_oscar)    args=(--kv_bits 4 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR") ;;
        int4_minmax)   args=(--kv_bits 4 --kv_quantizer minmax) ;;
        int2_oscar)    args=(--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR") ;;
        kept_int4_kivi_g*)
                       [[ "${mode#kept_int4_kivi_g}" =~ ^[1-9][0-9]*$ ]] || die "bad group size in $run"
                       args=(--kv_bits 16 --kept_kv_bits 4 --kv_quantizer kivi
                             --kivi_group_size "${mode#kept_int4_kivi_g}") ;;
        kept_int2_oscar)
                       args=(--kv_bits 16 --kept_kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR") ;;
        *) die "unknown run mode in $run" ;;
    esac
}

# Resolve every run before submitting any, so a typo submits nothing
needs_rot=0
for run in "$@"; do
    parse_run "$run"
    [[ "$run" == int4_oscar_* || "$run" == int2_oscar_* || "$run" == kept_int2_oscar_* ]] && needs_rot=1
done
# Qwen2-VL-7B and Qwen2.5-VL-7B rotations have the same shapes, so a mismatch would load without an error
if ((needs_rot)) && [[ "$MODEL" != "$DEFAULT_MODEL" && -z "$rot_dir_given" ]]; then
    die "oscar runs with MODEL=$MODEL need ROT_DIR (the default rotations are $DEFAULT_MODEL's)"
fi

if [[ "${DRY_RUN:-0}" != 1 ]]; then
    timeout "$FS_TIMEOUT" test -f "$DEV_LIST" || die "video list not found: $DEV_LIST"
    if ((needs_rot)); then
        for f in k_rotation_qqt_r_h_pbr.pt v_rotation_sst_r_h_pbr.pt; do
            timeout "$FS_TIMEOUT" test -f "$ROT_DIR/$f" || die "missing $ROT_DIR/$f"
        done
        # scripts/oscar_calibrate.py records the calibrated model; the rotations must be MODEL's
        calib=$(timeout "$FS_TIMEOUT" grep -m1 '"model_path"' "$ROT_DIR/calibration.json" 2>/dev/null || true)
        calib=${calib%\"*}
        calib=${calib##*/}
        [[ -z "$calib" || "$calib" == "${MODEL##*/}" ]] || die "ROT_DIR $ROT_DIR was calibrated on $calib, not ${MODEL##*/}"
    fi
    if [[ -n "${PYTHON_BIN:-}" ]]; then
        timeout "$FS_TIMEOUT" test -x "$PYTHON_BIN" || die "Python not found: $PYTHON_BIN"
    fi
    mkdir -p logs
fi

echo "commit: $(git log --oneline -1 2>/dev/null || echo unknown)  model: $MODEL  video list: $DEV_LIST" >&2
for run in "$@"; do
    parse_run "$run"
    # NTASKS=1 (default keep sbatch file's 4) matches the ipv-dev1g pattern used to fill the 16-GPU QoS.
    ntasks=${NTASKS:-}
    job_prefix=${JOB_PREFIX:-ipv-dev}
    sbatch_opts=(--parsable --array=0 -J "${job_prefix}-$run" --export=ALL)
    [[ -n "$ntasks" ]] && sbatch_opts+=(--ntasks="$ntasks")
    cmd=(sbatch "${sbatch_opts[@]}" scripts/eval_ovu_slurm.sbatch
         "${args[@]}" "${PAPER[@]}" --video_list "$DEV_LIST" ${EXTRA_ARGS:-} ${QIDS[@]+"${QIDS[@]}"})
    vars=(MODEL=$MODEL DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=$block
          COMPRESS_FRAMES=$compress MAX_FRAMES=768 OUTPUT_DIR=results/ovu EXP_TAG=dev_$run${TAG_SUFFIX:-})
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        echo "${vars[*]} ${PYTHON_BIN:+PYTHON_BIN=$PYTHON_BIN }${cmd[*]}"
        continue
    fi
    jobid=$(env "${vars[@]}" "${cmd[@]}") || die "sbatch failed for $run"
    echo "${jobid%%;*} $run${TAG_SUFFIX:-}"
done
