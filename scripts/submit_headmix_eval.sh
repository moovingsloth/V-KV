#!/usr/bin/env bash
# Stage 4 of head-wise mixed precision (docs/headmix.md): Video-MME (2,700 questions) and MLVU (2,156 = 2,174 minus
# the 8 OSCAR calibration videos) evals of the --head_bits assignments with the exact 6K pooling-on baseline settings,
# in WAVES of 16 GPUs. Run on the seraph login node from anywhere:
#
#   EXPECTED_SHA=<short sha> WAVE=top50 DRY_RUN=1 bash scripts/submit_headmix_eval.sh    prints the sbatch commands
#   EXPECTED_SHA=<short sha> WAVE=top50 TEST_ONLY=1 bash scripts/submit_headmix_eval.sh  sbatch --test-only
#   EXPECTED_SHA=<short sha> WAVE=top50 bash scripts/submit_headmix_eval.sh              submits one wave
#   EXPECTED_SHA=<short sha> WAVE=all bash scripts/submit_headmix_eval.sh                submits every wave, chained
#   EXPECTED_SHA=<short sha> WAVE=all STAGE1_JOB=<array job id> bash scripts/submit_headmix_eval.sh
#       also chains scripts/headmix_assign.sbatch after the stage-1 array (afterok) and the first wave after it, so
#       the assignment files need not exist yet
#   EXPECTED_SHA=<short sha> WAVE=entropy25 DEP=afterany:<job>:<job>... bash scripts/submit_headmix_eval.sh
#       DEP (only without STAGE1_JOB): the --dependency of the first submitted wave, e.g. to queue entropy25 behind
#       the jobs of the top75 wave; later waves still wait for the previous wave
#
# From a second worktree (stage 1 + chain submitted from the original one at an older commit, docs/headmix.md
# "Seraph procedure"): WT=<second worktree> RESULTS=<original results/headmix_20261117> EXPECTED_SHA=<its sha>
# WAVE=entropy25 DEP=... . The SHA / clean-tree checks, qwen_inference_ovu.py checks, --check_report and the
# sbatch submission all run in WT (the script cds there); ASSIGN_DIR defaults to $RESULTS/assign, the manifest
# goes to $RESULTS, eval results to $WT/results/ovu.
#
# Waves (WAVE=top50|top25|top75|entropy25|all; default all), in this order:
#   top50      headmix_top50 + its random control headmix_rand50 (same count, numpy seed 0) x {Video-MME, MLVU}
#   top25      headmix_top25 + headmix_rand25, x {Video-MME, MLVU}
#   top75      headmix_top75 + headmix_rand75, x {Video-MME, MLVU}
#   entropy25  headmix_entropy25 x {Video-MME, MLVU} (scripts/headmix_assign.py --rule entropy). Its random control is
#              headmix_rand25 of the top25 wave (same count, same file and EXP_TAG), not run twice. Skipped, with
#              the reason, (WAVE=all) if the file does not exist yet, or if entropy25_report.json says "shortfall"
#              (only reports of the old share-filtered rule; the current rule has no shortfall).
#              The file is used only if entropy25_report.json has status "ok" and matches it (headmix_assign.py
#              --check_report: file sha256, rule settings, source table sha256); otherwise the script refuses
#              before submitting anything
# One run = one job with --array=0 --ntasks=4 --gpus-per-task=1 (eval_ovu_slurm.sbatch's worker mode:
# TOTAL_SHARDS = 1 array task x 4 workers = the baselines' 4 non-overlapping video shards), so a 4-run wave takes
# 16 GPUs (the per-user limit) and 4 of the 32 jobs a user may have submitted (array tasks count). WAVE=all submits
# each wave with --dependency=afterany:<every job of the previous wave>, so at most one wave (16 GPUs) requests GPUs
# at once and a failed run does not block the next wave. Jobs: 3 x 4 + 2 (entropy25) + 1 (assign) = 15, plus the 16
# stage-1 array tasks if those are still queued (31 <= 32). TEST_ONLY drops the dependencies (no real job ids).
#
# Refuses unless the worktree WT is at EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable.
# EXP_TAG = headmix_<cfg>_<videomme|mlvu2156>_6k_pool_<EXPECTED_SHA>; results under
# $WT/results/ovu/Qwen2-VL-7B-Instruct/<EXP_TAG>/. A run whose merged results.json exists is skipped. MLVU runs add
# --exclude_calibration_videos 8. Prints a table of the runs (wave, config, dataset, GPUs, shards, EXP_TAG, job).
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
WAVE="${WAVE:-all}"
TIME_LIMIT="${TIME_LIMIT:-30:00:00}"
MODEL=Qwen/Qwen2-VL-7B-Instruct
SHARDS=4  # workers (= GPUs) per run

case "$WAVE" in
    all) WAVES=(top50 top25 top75 entropy25) ;;
    top50|top25|top75|entropy25) WAVES=("$WAVE") ;;
    *) die "WAVE must be top50, top25, top75, entropy25 or all (got $WAVE)" ;;
esac

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
grep -q -- '"--head_bits"' qwen_inference_ovu.py || die "this checkout has no --head_bits"
grep -q -- '"--exclude_calibration_videos"' qwen_inference_ovu.py || die "this checkout has no --exclude_calibration_videos"
[[ -d "$ROT_DIR" ]] || [[ "${DRY_RUN:-0}" == 1 ]] || die "OSCAR rotations not found: $ROT_DIR"

dry=0; [[ "${DRY_RUN:-0}" == 1 ]] && dry=1
test_only=0; [[ "${TEST_ONLY:-0}" == 1 ]] && test_only=1

# wave_configs <wave>: the assignment configs of a wave
wave_configs() {
    case "$1" in
        entropy25) echo entropy25 ;;
        *) echo "$1 rand${1#top}" ;;
    esac
}

# entropy_skip_reason: why the entropy25 wave cannot run now (empty if it can); "invalid assignment: ..." if the file
# is not the one a successful entropy25_report.json describes (a leftover of an earlier run)
entropy_skip_reason() {
    local report="$ASSIGN_DIR/entropy25_report.json" file="$ASSIGN_DIR/headmix_entropy25.json" why
    if [[ -f "$report" ]] && grep -q '"status": "shortfall"' "$report"; then
        echo "fewer candidate heads than needed (not padded): $report"
    elif [[ -f "$file" ]]; then
        why=$("$PYTHON_BIN" scripts/headmix_assign.py --check_report "$report" --assignment "$file" 2>&1) \
            || echo "invalid assignment: ${why:-headmix_assign.py --check_report failed}"
    else
        echo "no $file yet (submit WAVE=entropy25 once scripts/headmix_assign.sbatch has run)"
    fi
}

# submit <label> <command...>: prints it; DRY_RUN: does not run it; TEST_ONLY: sbatch --test-only instead (its
# report goes to stderr) without --dependency; otherwise runs it and prints the job id. Sets JOB_ID.
submit() {
    local label=$1; shift
    echo "($label) ${*}"
    if ((dry)); then
        JOB_ID="<$label>"
    elif ((test_only)); then
        local args=() a
        for a in "$@"; do
            case "$a" in
                --parsable) args+=(--test-only) ;;
                --dependency=*) ;;
                *) args+=("$a") ;;
            esac
        done
        "${args[@]}"
        JOB_ID="<$label>"
    else
        JOB_ID=$("$@")
        JOB_ID=${JOB_ID%%;*}
        echo "  -> job $JOB_ID"
    fi
}

[[ -n "${STAGE1_JOB:-}" && "$WAVE" == entropy25 ]] && die "WAVE=entropy25 needs the assignment, not STAGE1_JOB"
[[ -n "${STAGE1_JOB:-}" && -n "${DEP:-}" ]] && die "set either STAGE1_JOB or DEP, not both"
dep_re='^(after|afterany|afterok|afternotok):[0-9_]+(:[0-9_]+)*([,?](after|afterany|afterok|afternotok):[0-9_]+(:[0-9_]+)*)*$'
[[ -z "${DEP:-}" || "$DEP" =~ $dep_re ]] || die "DEP must look like afterany:<job>[:<job>...] (got $DEP)"
dep="${DEP:-}"  # afterany / afterok list the next submitted wave waits for
if [[ -n "${STAGE1_JOB:-}" ]]; then
    ((dry)) || mkdir -p logs
    submit assign env SENS_DIR="$RESULTS/sensitivity" ASSIGN_DIR="$ASSIGN_DIR" \
        sbatch --parsable --export=ALL --dependency=afterok:"$STAGE1_JOB" scripts/headmix_assign.sbatch
    dep="afterok:$JOB_ID"
else
    for wave in "${WAVES[@]}"; do
        [[ "$wave" == entropy25 ]] && continue
        for cfg in $(wave_configs "$wave"); do
            [[ -f "$ASSIGN_DIR/headmix_$cfg.json" ]] || die "assignment missing: $ASSIGN_DIR/headmix_$cfg.json (run scripts/headmix_assign.py or set STAGE1_JOB)"
        done
    done
fi

# The entropy25 wave's fate, decided before anything is submitted
entropy_reason=""
if [[ " ${WAVES[*]} " == *" entropy25 "* ]]; then
    if [[ -n "${STAGE1_JOB:-}" ]]; then
        entropy_reason="assignment is written by the chained job (submit WAVE=entropy25 after it)"
    else
        entropy_reason=$(entropy_skip_reason)
        [[ "$entropy_reason" == invalid* ]] && die "entropy25: $entropy_reason"
        [[ "$WAVE" == entropy25 && -n "$entropy_reason" && "$entropy_reason" != fewer* ]] \
            && die "entropy25: $entropy_reason"
    fi
fi

echo "commit: $(git log --oneline -1)  WT=$WT  PYTHON_BIN=$PYTHON_BIN  ASSIGN_DIR=$ASSIGN_DIR  WAVE=$WAVE${dep:+  first dependency=$dep}"
((dry)) || mkdir -p logs
manifest="$RESULTS/submitted_eval_jobs.tsv"
table=()
for wave in "${WAVES[@]}"; do
    if [[ "$wave" == entropy25 ]]; then
        if [[ -n "$entropy_reason" ]]; then
            echo "(entropy25) wave skipped: $entropy_reason"
            table+=("$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s' entropy25 entropy25 - 0 0 - "skipped")")
            continue
        fi
    fi
    wave_jobs=()
    for cfg in $(wave_configs "$wave"); do
        for bench in videomme mlvu; do
            if [[ "$bench" == mlvu ]]; then
                bench_tag=mlvu2156; extra=(--exclude_calibration_videos 8)
            else
                bench_tag=videomme; extra=()
            fi
            tag="headmix_${cfg}_${bench_tag}_6k_pool_${EXPECTED_SHA}"
            if [[ -f "results/ovu/${MODEL##*/}/$tag/results.json" ]]; then
                echo "($tag) already finished, skipped"
                table+=("$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s' "$wave" "$cfg" "$bench" 0 "$SHARDS" "$tag" finished)")
                continue
            fi
            dep_args=()
            [[ -n "$dep" ]] && dep_args=(--dependency="$dep")
            submit "$tag" env MODEL="$MODEL" DATASET="$bench" METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
                MAX_FRAMES=768 EXP_TAG="$tag" \
                sbatch --parsable --export=ALL --array=0 --ntasks="$SHARDS" --gpus-per-task=1 -t "$TIME_LIMIT" \
                -J "ipv-6k-$tag" "${dep_args[@]}" scripts/eval_ovu_slurm.sbatch \
                --kv_bits mixed --head_bits "$ASSIGN_DIR/headmix_$cfg.json" --kivi_group_size 64 \
                --oscar_rotation_dir "$ROT_DIR" --adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 \
                --query_ratio 0.125 --tar_ratio 0.5 "${extra[@]}"
            wave_jobs+=("$JOB_ID")
            table+=("$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s' "$wave" "$cfg" "$bench" "$SHARDS" "$SHARDS" "$tag" "$JOB_ID")")
            if ! ((dry || test_only)); then
                mkdir -p "$RESULTS"
                printf '%s\t%s\t%s\t%s\t%s\n' "$JOB_ID" "$tag" "$EXPECTED_SHA" "$(date -Is)" "$wave" >> "$manifest"
            fi
        done
    done
    # The next wave starts when every job of this one has ended (any state); a wave with nothing submitted keeps
    # the previous dependency
    if ((${#wave_jobs[@]})); then
        dep="afterany:$(IFS=:; echo "${wave_jobs[*]}")"
    fi
done

echo
fmt='%-10s %-10s %-9s %4s %6s  %-48s %s\n'
printf "$fmt" wave config dataset GPUs shards EXP_TAG job
for row in "${table[@]}"; do
    IFS=$'\t' read -r -a f <<< "$row"
    printf "$fmt" "${f[@]}"
done
