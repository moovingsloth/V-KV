#!/usr/bin/env bash
# Stage 4 of head-wise mixed precision (docs/headmix.md): Video-MME and MLVU evals of the six --head_bits
# assignments (top / rand x 25 / 50 / 75 % of the KV heads 4-bit) with the exact 6K pooling-on baseline settings:
# 12 scripts/eval_ovu_slurm.sbatch jobs. Run on the seraph login node from anywhere:
#
#   EXPECTED_SHA=<short sha> DRY_RUN=1 bash scripts/submit_headmix_eval.sh    prints the sbatch commands
#   EXPECTED_SHA=<short sha> TEST_ONLY=1 bash scripts/submit_headmix_eval.sh  sbatch --test-only, submits nothing
#   EXPECTED_SHA=<short sha> bash scripts/submit_headmix_eval.sh              submits
#   EXPECTED_SHA=<short sha> STAGE1_JOB=<array job id> bash scripts/submit_headmix_eval.sh
#       chains scripts/headmix_assign.sbatch after the stage-1 array (afterok) and the 12 evals after it, so the
#       assignment files need not exist yet
#
# Refuses unless the worktree WT is at EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable.
# EXP_TAG = headmix_<cfg>_<videomme|mlvu>_6k_pool_<EXPECTED_SHA>; results under $WT/results/ovu/Qwen2-VL-7B-Instruct/.
# A run whose merged results.json exists is skipped.
#
# GPU plan: one job per run, --array=0 --ntasks=4 --gpus-per-task=1 (eval_ovu_slurm.sbatch's worker mode:
# TOTAL_SHARDS = 1 array task x 4 workers = 4 shards, as the baselines' 4 array tasks). 12 jobs count as 12 of
# the 32 submitted jobs per user and need 48 GPU-shards; with 16 GPUs per user 4 runs run at a time.
# Submission order (the scheduler starts them in this order as GPUs free up): configs top50 rand50 top25 rand25
# top75 rand75 (the 3-bit-average pair first), each as Video-MME then MLVU.
set -euo pipefail
die() { echo "submit_headmix_eval: $*" >&2; exit 1; }

WT="${WT:-/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix}"
EXPECTED_SHA="${EXPECTED_SHA:?set EXPECTED_SHA to the short commit to evaluate (git rev-parse --short HEAD)}"
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
ROT_DIR="${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}"
RESULTS="${RESULTS:-$WT/results/headmix_20261117}"
ASSIGN_DIR="${ASSIGN_DIR:-$RESULTS/assign}"
CONFIGS="${CONFIGS:-top50 rand50 top25 rand25 top75 rand75}"
BENCHES="${BENCHES:-videomme mlvu}"
TIME_LIMIT="${TIME_LIMIT:-30:00:00}"
MODEL=Qwen/Qwen2-VL-7B-Instruct

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
grep -q -- '"--head_bits"' qwen_inference_ovu.py || die "this checkout has no --head_bits"
[[ -d "$ROT_DIR" ]] || [[ "${DRY_RUN:-0}" == 1 ]] || die "OSCAR rotations not found: $ROT_DIR"

dry=0; [[ "${DRY_RUN:-0}" == 1 ]] && dry=1
test_only=0; [[ "${TEST_ONLY:-0}" == 1 ]] && test_only=1

# submit <label> <command...>: prints it; DRY_RUN: does not run it; TEST_ONLY: sbatch --test-only instead (its
# report goes to stderr); otherwise runs it and prints the job id. Sets JOB_ID.
submit() {
    local label=$1; shift
    echo "($label) ${*}"
    if ((dry)); then
        JOB_ID="<$label>"
    elif ((test_only)); then
        local args=() a
        for a in "$@"; do
            [[ "$a" == --parsable ]] && args+=(--test-only) || args+=("$a")
        done
        "${args[@]}"
        JOB_ID="<$label>"
    else
        JOB_ID=$("$@")
        JOB_ID=${JOB_ID%%;*}
        echo "  -> job $JOB_ID"
    fi
}

dep=()
if [[ -n "${STAGE1_JOB:-}" ]]; then
    mkdir -p logs
    submit assign env SENS_DIR="$RESULTS/sensitivity" ASSIGN_DIR="$ASSIGN_DIR" \
        sbatch --parsable --export=ALL --dependency=afterok:"$STAGE1_JOB" scripts/headmix_assign.sbatch
    ((dry || test_only)) || dep=(--dependency=afterok:"$JOB_ID")
else
    for cfg in $CONFIGS; do
        [[ -f "$ASSIGN_DIR/headmix_$cfg.json" ]] || die "assignment missing: $ASSIGN_DIR/headmix_$cfg.json (run scripts/headmix_assign.py or set STAGE1_JOB)"
    done
fi

echo "commit: $(git log --oneline -1)  PYTHON_BIN=$PYTHON_BIN  ASSIGN_DIR=$ASSIGN_DIR"
((dry)) || mkdir -p logs
manifest="$RESULTS/submitted_eval_jobs.tsv"
for cfg in $CONFIGS; do
    for bench in $BENCHES; do
        tag="headmix_${cfg}_${bench}_6k_pool_${EXPECTED_SHA}"
        if [[ -f "results/ovu/${MODEL##*/}/$tag/results.json" ]]; then
            echo "($tag) already finished, skipped"
            continue
        fi
        submit "$tag" env MODEL="$MODEL" DATASET="$bench" METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
            MAX_FRAMES=768 EXP_TAG="$tag" \
            sbatch --parsable --export=ALL --array=0 --ntasks=4 --gpus-per-task=1 -t "$TIME_LIMIT" -J "ipv-6k-$tag" \
            "${dep[@]}" scripts/eval_ovu_slurm.sbatch \
            --kv_bits mixed --head_bits "$ASSIGN_DIR/headmix_$cfg.json" --kivi_group_size 64 \
            --oscar_rotation_dir "$ROT_DIR" --adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 \
            --query_ratio 0.125 --tar_ratio 0.5
        if ! ((dry || test_only)); then
            mkdir -p "$RESULTS"
            printf '%s\t%s\t%s\t%s\n' "$JOB_ID" "$tag" "$EXPECTED_SHA" "$(date -Is)" >> "$manifest"
        fi
    done
done
