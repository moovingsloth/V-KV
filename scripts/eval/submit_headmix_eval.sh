#!/usr/bin/env bash
# Stage 4 of head-wise mixed precision (docs/headmix.md): Video-MME (2,700 questions) and MLVU (2,156 = 2,174 minus
# the 8 OSCAR calibration videos) evals of the --head_bits assignments with the exact 6K pooling-on baseline settings.
# Run on the seraph login node from anywhere:
#
#   EXPECTED_SHA=<short sha> DRY_RUN=1 bash scripts/eval/submit_headmix_eval.sh     prints the sbatch commands
#   EXPECTED_SHA=<short sha> TEST_ONLY=1 bash scripts/eval/submit_headmix_eval.sh   sbatch --test-only
#   EXPECTED_SHA=<short sha> STAGE1_JOB=<stage-1 array job> bash scripts/eval/submit_headmix_eval.sh
#       first submit: scripts/calibration/headmix_assign.sbatch afterok the stage-1 array, the rand runs at once, the top /
#       entropy25 runs afterok the assign job, as many as fit under MAX_JOBS
#   EXPECTED_SHA=<short sha> ASSIGN_JOB=<assign job> bash scripts/eval/submit_headmix_eval.sh
#       every later call (by hand or from cron, whenever jobs have finished): submits only the runs that are
#       neither finished nor queued, in priority order, until MAX_JOBS
#
# SHARD_MODE=single (default): one run = sbatch --array=0-3 --ntasks=1 --gpus-per-task=1 of
#   scripts/eval/eval_ovu_slurm.sbatch with TOTAL_SHARDS=4: the baselines' 4 non-overlapping video shards as 4 single-GPU
#   array tasks that start one by one as GPUs free up (backfill); 4 of the 32 jobs a user may have submitted (array
#   tasks count). The last shard to finish merges (scripts/eval/merge_shards.py); by hand:
#   $PYTHON_BIN scripts/eval/merge_shards.py <RUN_DIR>. SHARDS_SUBSET=0,2 submits only those shards (--array=0,2, still
#   TOTAL_SHARDS=4), to rerun failed shards of one run (with CONFIGS / BENCHES).
#   Dependencies: the rand runs none (their files do not depend on stage 1: if missing they are written first with
#   scripts/calibration/headmix_assign.py --rule random; DRY_RUN / TEST_ONLY only print that command); the top and entropy25
#   runs --dependency=afterok:<assign job> (ASSIGN_JOB, or the job submitted for STAGE1_JOB), so their files need
#   not exist yet (the jobs read them when they start). Priority: --nice=<wave index> x NICE_STEP (default 1000), so
#   a later wave never gets scheduler priority over an earlier one; no chaining between waves unless CHAIN=1 (then
#   each wave also waits afterany for every job of the previous wave). DEP is added to every run's dependency.
# SHARD_MODE=multi: the earlier mode, one run = one job with --array=0 --ntasks=4 --gpus-per-task=1 (eval_ovu_slurm's
#   worker mode, TOTAL_SHARDS = 1 array task x 4 workers), 4 GPUs at once; each wave afterany the previous one, the
#   first after DEP or the assign job; no nice. With STAGE1_JOB the entropy25 wave is skipped (submit it later).
#
# Waves (WAVE=top50|top25|top75|entropy25|all; default all), in priority order (wave index 0..3):
#   top50      headmix_rand50 + headmix_top50 x {Video-MME, MLVU}  (multi: top50 first)
#   top25      headmix_rand25 + headmix_top25
#   top75      headmix_rand75 + headmix_top75
#   entropy25  headmix_entropy25 (scripts/calibration/headmix_assign.py --rule entropy); its random control is headmix_rand25 of
#              the top25 wave (same file and EXP_TAG), not run twice. Without an assign job to wait for, the file
#              is used only if entropy25_report.json has status "ok" and matches it (headmix_assign.py --check_report);
#              otherwise the script refuses before submitting anything (WAVE=all: skipped if there is no file yet)
#   longdist   headmix_longdist50, headmix_longdist25, headmix_longdist75 (scripts/calibration/headmix_assign.py --rule longdist:
#              the KV heads with the longest average attention distance 4-bit, same budgets as top / rand; written
#              from $DIST_TABLE into ASSIGN_DIR if missing, like the rand files; no dependency on the assign job).
#              Wave index 4. NOT part of WAVE=all: its random / top / all-4 / all-2 controls are the runs of the
#              original worktree (91dafb6), so from a second worktree run only WAVE=longdist (WAVE=all there would
#              re-run the other configs under the new EXP_TAG sha)
# CONFIGS=rand50,top50 / BENCHES=videomme,mlvu: only those configs / benchmarks of the selected waves.
#
# Queue cap (not in DRY_RUN / TEST_ONLY, nor without squeue): the user's jobs incl. array tasks are counted
# (squeue -u $USER -h -r); a run is submitted only if all its tasks fit under MAX_JOBS (default 32, seraph's per-user
# limit); at the first that does not, nothing more is submitted and the runs left are listed. A run is skipped if
# its merged results.json exists or a job named ipv-6k-<EXP_TAG> is pending / running, so the same command can be
# repeated to fill the queue incrementally. With STAGE1_JOB, a pending / running job named headmix-assign is reused
# and none is submitted once $ASSIGN_DIR/assign_summary.csv exists; an ASSIGN_JOB that has ended is dropped from the
# dependencies if it wrote assign_summary.csv (refused otherwise).
#
# From a second worktree (docs/headmix.md "Seraph procedure"): WT=<second worktree> RESULTS=<original
# results/headmix_20261117> EXPECTED_SHA=<its sha>. The SHA / clean-tree checks, vkv/qwen_inference_ovu.py checks,
# --check_report and the sbatch submission all run in WT (the script cds there); ASSIGN_DIR defaults to
# $RESULTS/assign, the manifest goes to $RESULTS, eval results to $WT/results/ovu.
#
# Refuses unless the worktree WT is at EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable.
# EXP_TAG = headmix_<cfg>_<videomme|mlvu2156>_6k_pool_<EXPECTED_SHA>; results under
# $WT/results/ovu/Qwen2-VL-7B-Instruct/<EXP_TAG>/. MLVU runs add --exclude_calibration_videos 8. Prints a table of
# the runs (wave, config, dataset, GPUs, shards, nice, dependency, EXP_TAG, job).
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
SHARD_MODE="${SHARD_MODE:-single}"
NICE_STEP="${NICE_STEP:-1000}"
MAX_JOBS="${MAX_JOBS:-32}"
CHAIN="${CHAIN:-0}"
DIST_TABLE="${DIST_TABLE:-$WT/data/headmix/avg_attn_dist_qheads_20261117.csv}"
MODEL=Qwen/Qwen2-VL-7B-Instruct
SHARDS=4  # video shards per run (= GPUs)

case "$WAVE" in
    all) WAVES=(top50 top25 top75 entropy25) ;;
    top50|top25|top75|entropy25|longdist) WAVES=("$WAVE") ;;
    *) die "WAVE must be top50, top25, top75, entropy25, longdist or all (got $WAVE)" ;;
esac
[[ "$SHARD_MODE" == single || "$SHARD_MODE" == multi ]] || die "SHARD_MODE must be single or multi (got $SHARD_MODE)"
[[ "$NICE_STEP" =~ ^[0-9]+$ ]] || die "NICE_STEP must be a non-negative integer (got $NICE_STEP)"
[[ "$MAX_JOBS" =~ ^[0-9]+$ ]] || die "MAX_JOBS must be a non-negative integer (got $MAX_JOBS)"
array_spec=0-$((SHARDS - 1)); n_tasks=$SHARDS
if [[ -n "${SHARDS_SUBSET:-}" ]]; then
    [[ "$SHARD_MODE" == single ]] || die "SHARDS_SUBSET needs SHARD_MODE=single"
    [[ "$SHARDS_SUBSET" =~ ^[0-3](,[0-3])*$ ]] || die "SHARDS_SUBSET must be shard indices 0-3, e.g. 0,2 (got $SHARDS_SUBSET)"
    array_spec=$SHARDS_SUBSET
    n_tasks=$(tr , '\n' <<< "$SHARDS_SUBSET" | sort -u | wc -l)
fi
for c in ${CONFIGS:+${CONFIGS//,/ }}; do
    [[ " top25 top50 top75 rand25 rand50 rand75 entropy25 longdist25 longdist50 longdist75 " == *" $c "* ]] || die "unknown config in CONFIGS: $c"
done
for b in ${BENCHES:+${BENCHES//,/ }}; do
    [[ "$b" == videomme || "$b" == mlvu ]] || die "BENCHES must list videomme / mlvu (got $b)"
done
[[ -z "${STAGE1_JOB:-}" || "${STAGE1_JOB}" =~ ^[0-9]+$ ]] || die "STAGE1_JOB must be a job id (got $STAGE1_JOB)"
[[ -z "${ASSIGN_JOB:-}" || "${ASSIGN_JOB}" =~ ^[0-9]+$ ]] || die "ASSIGN_JOB must be a job id (got $ASSIGN_JOB)"
[[ -n "${STAGE1_JOB:-}" && -n "${ASSIGN_JOB:-}" ]] && die "set either STAGE1_JOB or ASSIGN_JOB, not both"
[[ -n "${STAGE1_JOB:-}" && -n "${DEP:-}" ]] && die "set either STAGE1_JOB or DEP, not both"
[[ "$SHARD_MODE" == multi && -n "${STAGE1_JOB:-}" && "$WAVE" == entropy25 ]] \
    && die "WAVE=entropy25 needs the assignment, not STAGE1_JOB (SHARD_MODE=multi)"
dep_re='^(after|afterany|afterok|afternotok):[0-9_]+(:[0-9_]+)*([,?](after|afterany|afterok|afternotok):[0-9_]+(:[0-9_]+)*)*$'
[[ -z "${DEP:-}" || "$DEP" =~ $dep_re ]] || die "DEP must look like afterany:<job>[:<job>...] (got $DEP)"
[[ "$SHARD_MODE" == single && "${DEP:-}" == *"?"* ]] && die "SHARD_MODE=single joins DEP with other dependencies by ',': no '?' in DEP"

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
grep -q -- '"--head_bits"' vkv/qwen_inference_ovu.py || die "this checkout has no --head_bits"
grep -q -- '"--exclude_calibration_videos"' vkv/qwen_inference_ovu.py || die "this checkout has no --exclude_calibration_videos"
[[ -d "$ROT_DIR" ]] || [[ "${DRY_RUN:-0}" == 1 ]] || die "OSCAR rotations not found: $ROT_DIR"

dry=0; [[ "${DRY_RUN:-0}" == 1 ]] && dry=1
test_only=0; [[ "${TEST_ONLY:-0}" == 1 ]] && test_only=1

# The user's queue, read once: "<job id> <name>" of pending / running jobs, and the job count incl. array tasks
sq=0; queued=""; n_jobs=0
if ! ((dry || test_only)) && command -v squeue > /dev/null; then
    sq=1
    user="${USER:-$(id -un)}"
    queued=$(squeue -u "$user" -h -o "%i %j")
    n_jobs=$(squeue -u "$user" -h -r | wc -l)
fi
queued_id_of() { awk -v n="$1" '$2 == n { print $1; exit }' <<< "$queued"; }
is_queued_id() { awk -v i="$1" '$1 == i || index($1, i "_") == 1 { f = 1 } END { exit !f }' <<< "$queued"; }

# wave_configs <wave>: the assignment configs of a wave in submission order
wave_configs() {
    case "$1" in
        entropy25) echo entropy25 ;;
        longdist) echo longdist50 longdist25 longdist75 ;;
        *) if [[ "$SHARD_MODE" == single ]]; then echo "rand${1#top} $1"; else echo "$1 rand${1#top}"; fi ;;
    esac
}
wave_index() { case "$1" in top50) echo 0 ;; top25) echo 1 ;; top75) echo 2 ;; entropy25) echo 3 ;; longdist) echo 4 ;; esac; }
want() { [[ -z "${CONFIGS:-}" || ",$CONFIGS," == *",$1,"* ]]; }
want_bench() { [[ -z "${BENCHES:-}" || ",$BENCHES," == *",$1,"* ]]; }

# entropy_skip_reason: why the entropy25 wave cannot run now (empty if it can); "invalid assignment: ..." if the file
# is not the one a successful entropy25_report.json describes (a leftover of an earlier run)
entropy_skip_reason() {
    local report="$ASSIGN_DIR/entropy25_report.json" file="$ASSIGN_DIR/headmix_entropy25.json" why
    if [[ -f "$report" ]] && grep -q '"status": "shortfall"' "$report"; then
        echo "fewer candidate heads than needed (not padded): $report"
    elif [[ -f "$file" ]]; then
        why=$("$PYTHON_BIN" scripts/calibration/headmix_assign.py --check_report "$report" --assignment "$file" 2>&1) \
            || echo "invalid assignment: ${why:-headmix_assign.py --check_report failed}"
    else
        echo "no $file yet (submit WAVE=entropy25 once scripts/calibration/headmix_assign.sbatch has run)"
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

# The configs this call may submit
selected=()
for wave in "${WAVES[@]}"; do
    for cfg in $(wave_configs "$wave"); do
        want "$cfg" && selected+=("$cfg")
    done
done
((${#selected[@]})) || die "CONFIGS=${CONFIGS:-} selects nothing in WAVE=$WAVE"

# Random controls: table-independent, written now if missing (identical to what the assign job writes, which keeps
# existing files and fails on different ones)
missing_rand=0
for cfg in "${selected[@]}"; do
    [[ "$cfg" == rand* && ! -f "$ASSIGN_DIR/headmix_$cfg.json" ]] && missing_rand=1
done
if ((missing_rand)); then
    gen=("$PYTHON_BIN" scripts/calibration/headmix_assign.py --rule random --out_dir "$ASSIGN_DIR" --seed "${SEED:-0}")
    echo "(rand) ${gen[*]}"
    if ((dry || test_only)); then
        echo "  not run (DRY_RUN / TEST_ONLY)"
    else
        "${gen[@]}" || die "writing the rand files failed"
    fi
fi

# longdist: table-independent like rand, written now if missing (kept if the same heads, refused if different)
missing_longdist=0
for cfg in "${selected[@]}"; do
    [[ "$cfg" == longdist* && ! -f "$ASSIGN_DIR/headmix_$cfg.json" ]] && missing_longdist=1
done
if ((missing_longdist)); then
    [[ -f "$DIST_TABLE" ]] || die "longdist: no distance table $DIST_TABLE"
    gen=("$PYTHON_BIN" scripts/calibration/headmix_assign.py --rule longdist --dist_table "$DIST_TABLE" --out_dir "$ASSIGN_DIR")
    echo "(longdist) ${gen[*]}"
    if ((dry || test_only)); then
        echo "  not run (DRY_RUN / TEST_ONLY)"
    else
        "${gen[@]}" || die "writing the longdist files failed"
    fi
fi

# The assign job the top / entropy25 runs wait for (empty: their files must exist)
assign_id="${ASSIGN_JOB:-}"
if [[ -n "${STAGE1_JOB:-}" ]]; then
    reuse=""; ((sq)) && reuse=$(queued_id_of headmix-assign)
    if [[ -n "$reuse" ]]; then
        assign_id=$reuse
        echo "(assign) job $assign_id (headmix-assign) is already queued, reused"
    elif [[ -f "$ASSIGN_DIR/assign_summary.csv" ]]; then
        echo "(assign) $ASSIGN_DIR/assign_summary.csv exists, no assign job submitted"
    else
        ((sq && n_jobs + 1 > MAX_JOBS)) && die "no room for the assign job: $n_jobs jobs queued, MAX_JOBS=$MAX_JOBS"
        ((dry)) || mkdir -p logs
        submit assign env SENS_DIR="$RESULTS/sensitivity" ASSIGN_DIR="$ASSIGN_DIR" \
            sbatch --parsable --export=ALL --dependency=afterok:"$STAGE1_JOB" scripts/calibration/headmix_assign.sbatch
        assign_id=$JOB_ID
        n_jobs=$((n_jobs + 1))
        echo "  re-run with ASSIGN_JOB=$assign_id instead of STAGE1_JOB to add the runs left"
    fi
elif [[ -n "$assign_id" ]] && ((sq)) && ! is_queued_id "$assign_id"; then
    [[ -f "$ASSIGN_DIR/assign_summary.csv" ]] \
        || die "assign job $assign_id is no longer queued and $ASSIGN_DIR/assign_summary.csv does not exist (failed? see logs/slurm-$assign_id.out)"
    echo "(assign) job $assign_id has ended and wrote $ASSIGN_DIR/assign_summary.csv: no dependency on it"
    assign_id=""
fi
if [[ -z "$assign_id" ]]; then
    for cfg in "${selected[@]}"; do
        [[ "$cfg" == top* && ! -f "$ASSIGN_DIR/headmix_$cfg.json" ]] \
            && die "assignment missing: $ASSIGN_DIR/headmix_$cfg.json (run scripts/calibration/headmix_assign.sbatch, or set ASSIGN_JOB / STAGE1_JOB)"
    done
fi

# The entropy25 wave's fate, decided before any run is submitted
entropy_reason=""
if [[ " ${selected[*]} " == *" entropy25 "* ]]; then
    if [[ -n "$assign_id" ]]; then
        [[ "$SHARD_MODE" == multi ]] \
            && entropy_reason="assignment is written by the chained job (submit WAVE=entropy25 after it)"
    else
        entropy_reason=$(entropy_skip_reason)
        [[ "$entropy_reason" == invalid* ]] && die "entropy25: $entropy_reason"
        [[ "$WAVE" == entropy25 && -n "$entropy_reason" && "$entropy_reason" != fewer* ]] \
            && die "entropy25: $entropy_reason"
    fi
fi

echo "commit: $(git log --oneline -1)  WT=$WT  PYTHON_BIN=$PYTHON_BIN  ASSIGN_DIR=$ASSIGN_DIR  WAVE=$WAVE" \
    "SHARD_MODE=$SHARD_MODE${assign_id:+  assign job=$assign_id}${DEP:+  DEP=$DEP}"
((sq)) && echo "queue: $n_jobs of MAX_JOBS=$MAX_JOBS jobs (array tasks counted)"
((dry)) || mkdir -p logs
manifest="$RESULTS/submitted_eval_jobs.tsv"
table=(); not_submitted=(); capped=0
row() { table+=("$(printf '%s\t' "$@")"); }
# multi: the first wave waits for DEP or the assign job, each later one for every job of the previous wave
chain_dep="${DEP:-}"
[[ "$SHARD_MODE" == multi && -n "$assign_id" ]] && chain_dep="afterok:$assign_id"
prev_wave_dep=""  # single with CHAIN=1
for wave in "${WAVES[@]}"; do
    widx=$(wave_index "$wave")
    if [[ "$wave" == entropy25 && -n "$entropy_reason" ]] && want entropy25; then
        echo "(entropy25) wave skipped: $entropy_reason"
        row entropy25 entropy25 - 0 0 - - - skipped
        continue
    fi
    wave_jobs=()
    for cfg in $(wave_configs "$wave"); do
        want "$cfg" || continue
        for bench in videomme mlvu; do
            want_bench "$bench" || continue
            if [[ "$bench" == mlvu ]]; then
                bench_tag=mlvu2156; extra=(--exclude_calibration_videos 8)
            else
                bench_tag=videomme; extra=()
            fi
            tag="headmix_${cfg}_${bench_tag}_6k_pool_${EXPECTED_SHA}"
            name="ipv-6k-$tag"
            if [[ "$SHARD_MODE" == single ]]; then
                deps=()
                [[ -n "${DEP:-}" ]] && deps+=("$DEP")
                [[ "$cfg" != rand* && "$cfg" != longdist* && -n "$assign_id" ]] && deps+=("afterok:$assign_id")
                [[ "$CHAIN" == 1 && -n "$prev_wave_dep" ]] && deps+=("$prev_wave_dep")
                dep=$(IFS=,; echo "${deps[*]}")
                nice=$((widx * NICE_STEP)); gpus=$n_tasks; shards="$array_spec/$SHARDS"; need=$n_tasks
            else
                dep=$chain_dep; nice=-; gpus=$SHARDS; shards="0-$((SHARDS - 1))/$SHARDS"; need=1
            fi
            if [[ -f "results/ovu/${MODEL##*/}/$tag/results.json" ]]; then
                echo "($tag) already finished, skipped"
                row "$wave" "$cfg" "$bench" 0 "$shards" "$nice" - "$tag" finished
                continue
            fi
            queued_job=""; ((sq)) && queued_job=$(queued_id_of "$name")
            if [[ -n "$queued_job" ]]; then
                echo "($tag) already queued as job $queued_job, skipped"
                row "$wave" "$cfg" "$bench" 0 "$shards" "$nice" - "$tag" "queued:$queued_job"
                continue
            fi
            if ((capped)) || ((sq && n_jobs + need > MAX_JOBS)); then
                capped=1
                not_submitted+=("$tag")
                row "$wave" "$cfg" "$bench" 0 "$shards" "$nice" "${dep:--}" "$tag" "NOT submitted (cap)"
                continue
            fi
            dep_args=(); [[ -n "$dep" ]] && dep_args=(--dependency="$dep")
            if [[ "$SHARD_MODE" == single ]]; then
                submit "$tag" env MODEL="$MODEL" DATASET="$bench" METHOD=infinipot-v BLOCK_SIZE=46 \
                    COMPRESS_FRAMES=34 MAX_FRAMES=768 EXP_TAG="$tag" TOTAL_SHARDS="$SHARDS" \
                    sbatch --parsable --export=ALL --array="$array_spec" --ntasks=1 --gpus-per-task=1 \
                    -t "$TIME_LIMIT" -J "$name" --nice="$nice" "${dep_args[@]}" scripts/eval/eval_ovu_slurm.sbatch \
                    --kv_bits mixed --head_bits "$ASSIGN_DIR/headmix_$cfg.json" --kivi_group_size 64 \
                    --oscar_rotation_dir "$ROT_DIR" --adaptive_pooling --video_max_pixels 0 \
                    --video_total_pixels 19267584 --query_ratio 0.125 --tar_ratio 0.5 "${extra[@]}"
            else
                submit "$tag" env -u TOTAL_SHARDS MODEL="$MODEL" DATASET="$bench" METHOD=infinipot-v BLOCK_SIZE=46 \
                    COMPRESS_FRAMES=34 MAX_FRAMES=768 EXP_TAG="$tag" \
                    sbatch --parsable --export=ALL --array=0 --ntasks="$SHARDS" --gpus-per-task=1 -t "$TIME_LIMIT" \
                    -J "$name" "${dep_args[@]}" scripts/eval/eval_ovu_slurm.sbatch \
                    --kv_bits mixed --head_bits "$ASSIGN_DIR/headmix_$cfg.json" --kivi_group_size 64 \
                    --oscar_rotation_dir "$ROT_DIR" --adaptive_pooling --video_max_pixels 0 \
                    --video_total_pixels 19267584 --query_ratio 0.125 --tar_ratio 0.5 "${extra[@]}"
            fi
            n_jobs=$((n_jobs + need))
            wave_jobs+=("$JOB_ID")
            row "$wave" "$cfg" "$bench" "$gpus" "$shards" "$nice" "${dep:--}" "$tag" "$JOB_ID"
            if ! ((dry || test_only)); then
                mkdir -p "$RESULTS"
                printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$JOB_ID" "$tag" "$EXPECTED_SHA" "$(date -Is)" "$wave" \
                    "$SHARD_MODE:$array_spec" >> "$manifest"
            fi
        done
    done
    # The next wave starts when every job of this one has ended (any state); a wave with nothing submitted keeps
    # the previous dependency
    if ((${#wave_jobs[@]})); then
        chain_dep="afterany:$(IFS=:; echo "${wave_jobs[*]}")"
        prev_wave_dep=$chain_dep
    fi
done

echo
fmt='%-10s %-10s %-9s %4s %-7s %5s  %-32s %-48s %s\n'
printf "$fmt" wave config dataset GPUs shards nice dependency EXP_TAG job
for r in "${table[@]}"; do
    IFS=$'\t' read -r -a f <<< "$r"
    printf "$fmt" "${f[@]}"
done
if ((${#not_submitted[@]})); then
    echo
    echo "NOT submitted (MAX_JOBS=$MAX_JOBS reached, $n_jobs jobs queued): ${not_submitted[*]}"
    echo "Re-run this command (ASSIGN_JOB=<assign job> instead of STAGE1_JOB) when jobs have finished."
fi
