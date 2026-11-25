#!/usr/bin/env bash
# Layer-wise mixed-precision KV (docs/layermix.md): Video-MME long (main, 900 questions) and short (control, 900) of
# Qwen2-VL-7B, InfiniPot-V 6K pooling-on (BLOCK 46 / COMPRESS 34, the settings of the INT4 KIVI g64 baseline job
# 117397), a bit width per layer from configs/layermix/<cond>.json (mean 3 bits): 4-bit layers KIVI g64, 2-bit
# layers OSCAR (the headmix default, the project rule "2-bit is OSCAR"; same rotations / clip as job 117433).
# One sbatch per shard = one independent 1-GPU job (--array=<i> of scripts/eval_ovu_slurm.sbatch with TOTAL_SHARDS),
# each writing its own <RUN_DIR>/shards/shard_XX_of_NN/results.json; the last shard of a run merges it
# (scripts/merge_shards.py); scripts/layermix_summary.py merges any complete run left and prints the table.
# Run on the seraph login node:
#
#   EXPECTED_SHA=<short sha> DRY_RUN=1 bash scripts/submit_layermix_eval.sh     prints the shard table and commands
#   EXPECTED_SHA=<short sha> TEST_ONLY=1 bash scripts/submit_layermix_eval.sh   sbatch --test-only per shard
#   EXPECTED_SHA=<short sha> bash scripts/submit_layermix_eval.sh               submits
#
# CONDS (default "red4_blue2 blue4_red2 rand4_seed0", the main set): conditions in submission order. Also:
#   all2  uniform INT2 OSCAR (--kv_bits 2 --kv_quantizer oscar); NOT needed: reuse job 117433 (same settings)
#   all4  uniform INT4 KIVI g64; NOT needed: reuse job 117397 (same settings)
# SPLITS (default "long short"); LONG_SHARDS (default 4) / SHORT_SHARDS (default 2) video shards per split, so the
# main set is 3 x (4 + 2) = 18 single-GPU jobs. SHARDS_SUBSET=0,2 submits only those shard indices (reruns).
# Repeatable: a shard is skipped if its results.json exists or a job with its name is pending / running.
# MAX_JOBS (default 32, seraph's per-user job cap incl. array tasks): stops before exceeding it and lists the rest.
# NICE (default 0) is passed as --nice. TIME_LIMIT default 06:00:00.
# SMOKE=1: one job per condition (first split of SPLITS, shard 0 only) on the first SMOKE_SAMPLES (default 2)
#   questions (--max_samples), tag suffix _smoke and job name lmix-<sha>-<cond>-<split>-smoke; its log has the
#   "[layermix] layer_bits=[...]" line of the run. Smoke results never mix with the full run dirs.
# Front / back conditions (2026-11-18): CONDS="front2 back2" (configs/layermix/front2.json, back2.json).
# Head-wise matched conditions (2026-11-18 23:02): CONDS="long16 short16 rand16_seed0 long56 short56 rand56_seed0"
#   SPLITS=long (configs/headmix_matched/*.json via --head_bits, scripts/headmix_matched_assign.py; tag headmatch_*).
#   Inverted (2026-11-18 23:11): CONDS="long16lo short16lo rand16lo_seed0 long56lo short56lo rand56lo_seed0" (those 16 / 56 KV heads 2-bit, rest 4-bit).
# 4-layer 2-bit conditions (2026-11-18 23:07): CONDS="long4lo short4lo first4lo last4lo" (4 layers 2-bit OSCAR, other 24 4-bit).
# Random 4-layer 2-bit control (2026-11-19 07:04): CONDS="rand4lo_seed0" (layers 7 13 16 21 = sorted default_rng(0).choice(28, 4)).
# MLVU (2026-11-19 07:09): DATASET=mlvu runs the same conditions on the whole MLVU eval set (2,174 questions; MLVU has
#   no long-video split, so --durations is not passed and SPLITS is ignored), MLVU_SHARDS (default 8) video shards per
#   condition, no --exclude_calibration_videos (the 2,156-question number without the 8 OSCAR calibration videos is
#   computed afterwards from the per-question results). Tag <prefix>_<cond>_mlvu_6k_pool_<sha>, job name
#   lmix-<sha>-<cond>-mlvu-<i>of<n>. all4 / all2 on MLVU: reuse 117403 / 117443 (same flags, 50092c4).
# KVTuner (2026-11-26, PLAN.md): CONDS=kvtuner_3p71 uses configs/kvtuner/kvtuner_3p71.json (scripts/kvtuner_search.py)
#   with --layer_bits, tag prefix kvtuner. BUDGET=3k|6k|12k (default 6k) sets BLOCK_SIZE/COMPRESS_FRAMES 23/17 (job
#   115749), 46/34 (117397) or 92/68 (115737), tag _<budget>_pool_; the job name gets -<budget> after the split only
#   when BUDGET != 6k, so 6K tags and names are unchanged. EXCLUDE=<nodes> (e.g. aurora-g6) adds sbatch --exclude.
#   WORKERS=<n> (default 1): n > 1 submits ONE sbatch per run (--array=0 --ntasks=n --gpus-per-task=1,
#   TOTAL_SHARDS=n; eval_ovu_slurm.sbatch runs n workers on shards 0..n-1 and merges), job name
#   lmix-<sha>-<cond>-<split>-<budget>-w<n>, to stay under the per-user job cap; the run is skipped if all n shards
#   are done or the job is queued. LONG_SHARDS / SHORT_SHARDS / MLVU_SHARDS are then ignored; no SMOKE / SHARDS_SUBSET.
# Results: $OUTPUT_DIR/Qwen2-VL-7B-Instruct/layermix_<cond>_vmme<split>_<budget>_pool_<sha>/ (DATASET=mlvu: _mlvu_)
# Refuses unless WT is at EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable.
# Only /data/dlehddnjs245 paths are used.
set -euo pipefail
die() { echo "submit_layermix_eval: $*" >&2; exit 1; }

WT="${WT:-/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix}"
EXPECTED_SHA="${EXPECTED_SHA:?set EXPECTED_SHA to the short commit to evaluate (git rev-parse --short HEAD)}"
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-$WT/results/layermix_20261117}"
CONDS="${CONDS:-red4_blue2 blue4_red2 rand4_seed0}"
SPLITS="${SPLITS:-long short}"
LONG_SHARDS="${LONG_SHARDS:-4}"
SHORT_SHARDS="${SHORT_SHARDS:-2}"
DATASET="${DATASET:-videomme}"
MLVU_SHARDS="${MLVU_SHARDS:-8}"
TIME_LIMIT="${TIME_LIMIT:-06:00:00}"
# OSCAR rotations of the 2-bit layers: the ones of the INT2 OSCAR baseline 117433 and of headmix
ROT_DIR="${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}"
MAX_JOBS="${MAX_JOBS:-32}"
NICE="${NICE:-0}"
SMOKE="${SMOKE:-0}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-2}"
# Sampled repeats (2026-11-24): GEN_SEED=<int> adds --do_sample --gen_seed with TEMPERATURE / TOP_P / TOP_K (all
# required then), tag suffix _s<seed> and job-name suffix -s<seed>. Empty GEN_SEED: greedy, names unchanged.
GEN_SEED="${GEN_SEED:-}"
gen_args=(); seed_tag=""; seed_name=""
if [[ -n "$GEN_SEED" ]]; then
    [[ "$GEN_SEED" =~ ^[0-9]+$ ]] || die "GEN_SEED must be a non-negative integer"
    : "${TEMPERATURE:?set TEMPERATURE with GEN_SEED}" "${TOP_P:?set TOP_P with GEN_SEED}" "${TOP_K:?set TOP_K with GEN_SEED}"
    gen_args=(--do_sample --gen_seed "$GEN_SEED" --temperature "$TEMPERATURE" --top_p "$TOP_P" --top_k "$TOP_K")
    seed_tag="_s$GEN_SEED"; seed_name="-s$GEN_SEED"
fi
BUDGET="${BUDGET:-6k}"
case "$BUDGET" in
    3k) block=23; compress=17 ;;
    6k) block=46; compress=34 ;;
    12k) block=92; compress=68 ;;
    *) die "BUDGET must be 3k, 6k or 12k (got $BUDGET)" ;;
esac
budget_name=""; [[ "$BUDGET" == 6k ]] || budget_name="-$BUDGET"
EXCLUDE="${EXCLUDE:-}"
exclude_args=()
if [[ -n "$EXCLUDE" ]]; then
    exclude_re='^[][A-Za-z0-9,-]+$'  # letters, digits, ",", "-", "[" and "]" (slurm hostlists)
    [[ "$EXCLUDE" =~ $exclude_re ]] || die "EXCLUDE must be a node list like aurora-g6 or aurora-g[1,6] (got $EXCLUDE)"
    exclude_args=(--exclude="$EXCLUDE")
fi
WORKERS="${WORKERS:-1}"
MODEL=Qwen/Qwen2-VL-7B-Instruct

for v in "$WT" "$OUTPUT_DIR" "$PYTHON_BIN" "$VIRTUAL_ENV" "$ROT_DIR"; do
    case "$v" in /data/dlehddnjs245/*|/home/dlehddnjs245/*) ;; *) die "path outside /data/dlehddnjs245: $v" ;; esac
done
for n in "$LONG_SHARDS" "$SHORT_SHARDS" "$MLVU_SHARDS" "$MAX_JOBS" "$NICE" "$SMOKE_SAMPLES" "$WORKERS"; do
    [[ "$n" =~ ^[0-9]+$ ]] || die "LONG_SHARDS / SHORT_SHARDS / MLVU_SHARDS / MAX_JOBS / NICE / SMOKE_SAMPLES / WORKERS must be integers"
done
((WORKERS >= 1)) || die "WORKERS must be >= 1"
((WORKERS == 1)) || [[ "$SMOKE" != 1 && -z "${SHARDS_SUBSET:-}" ]] || die "WORKERS > 1 does not support SMOKE or SHARDS_SUBSET"
((LONG_SHARDS >= 1 && SHORT_SHARDS >= 1 && MLVU_SHARDS >= 1)) || die "LONG_SHARDS, SHORT_SHARDS and MLVU_SHARDS must be >= 1"
case "$DATASET" in
    videomme) for s in $SPLITS; do [[ "$s" == long || "$s" == short || "$s" == medium ]] || die "unknown split $s"; done ;;
    mlvu) SPLITS=all ;;  # the whole eval set: MLVU has no duration split
    *) die "DATASET must be videomme or mlvu (got $DATASET)" ;;
esac
[[ -z "${SHARDS_SUBSET:-}" || "$SHARDS_SUBSET" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "SHARDS_SUBSET must look like 0,2"

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
grep -q -- '"--layer_bits"' qwen_inference_ovu.py || die "this checkout has no --layer_bits"
grep -q -- '"--durations"' qwen_inference_ovu.py || die "this checkout has no --durations"
[[ -d "$ROT_DIR" ]] || die "OSCAR rotations not found: $ROT_DIR"

dry=0; [[ "${DRY_RUN:-0}" == 1 ]] && dry=1
test_only=0; [[ "${TEST_ONLY:-0}" == 1 ]] && test_only=1
smoke=0; smoke_args=(); [[ "$SMOKE" == 1 ]] && { smoke=1; smoke_args=(--max_samples "$SMOKE_SAMPLES"); SPLITS="${SPLITS%% *}"; }

# Arguments of each condition (the 117397 / 117433 settings). 4-bit: KIVI g64, residual 128 (default); 2-bit: OSCAR
# with ROT_DIR, clip 0.96 / 0.92 and centered keys (defaults); the 2-bit format flag is not passed (default oscar).
common=(--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --query_ratio 0.125 --tar_ratio 0.5)
cond_args() {
    case "$1" in
        all4) echo "--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64" ;;
        all2) echo "--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR" ;;
        # Head-wise counterparts (configs/headmix_matched, 2026-11-18): same budget, 16 / 56 KV heads 4-bit
        long16|short16|rand16_seed0|long56|short56|rand56_seed0|long16lo|short16lo|rand16lo_seed0|long56lo|short56lo|rand56lo_seed0)
           [[ -f "configs/headmix_matched/$1.json" ]] || die "no configs/headmix_matched/$1.json"
           echo "--kv_bits mixed --head_bits $WT/configs/headmix_matched/$1.json --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR" ;;
        *) if [[ -f "configs/kvtuner/$1.json" ]]; then
               echo "--kv_bits mixed --layer_bits $WT/configs/kvtuner/$1.json --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR"
               return
           fi
           [[ -f "configs/layermix/$1.json" ]] || die "no configs/layermix/$1.json"
           echo "--kv_bits mixed --layer_bits $WT/configs/layermix/$1.json --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR" ;;
    esac
}
shards_of() {
    if ((WORKERS > 1)); then echo "$WORKERS"
    elif [[ "$DATASET" == mlvu ]]; then echo "$MLVU_SHARDS"
    elif [[ "$1" == long ]]; then echo "$LONG_SHARDS"; else echo "$SHORT_SHARDS"; fi
}
# Tag part and extra arguments of a split: Video-MME vmme<split> + --durations <split>; MLVU mlvu, no filter
split_tag() { if [[ "$DATASET" == mlvu ]]; then echo mlvu; else echo "vmme$1"; fi; }
split_args() { [[ "$DATASET" == mlvu ]] || echo "--durations $1"; }

sq=0; queued=""; n_jobs=0
if ! ((dry || test_only)) && command -v squeue > /dev/null; then
    sq=1
    user="${USER:-$(id -un)}"
    queued=$(squeue -u "$user" -h -o "%i %j")
    n_jobs=$(squeue -u "$user" -h -r | wc -l)
fi
queued_id_of() { awk -v n="$1" '$2 == n { print $1; exit }' <<< "$queued"; }

table=(); not_submitted=(); capped=0
mkdir -p "$OUTPUT_DIR" logs
manifest="$OUTPUT_DIR/submitted_${EXPECTED_SHA}.tsv"
for cond in $CONDS; do
    read -r -a cargs <<< "$(cond_args "$cond")"
    for split in $SPLITS; do
        n=$(shards_of "$split")
        prefix=layermix; [[ -f "configs/headmix_matched/$cond.json" ]] && prefix=headmatch
        [[ -f "configs/kvtuner/$cond.json" ]] && prefix=kvtuner
        tag="${prefix}_${cond}_$(split_tag "$split")_${BUDGET}_pool_${EXPECTED_SHA}${seed_tag}"
        read -r -a sargs <<< "$(split_args "$split")"
        ((smoke)) && tag="${tag}_smoke"
        run_dir="$OUTPUT_DIR/${MODEL##*/}/$tag"
        idx=$(seq 0 $((n - 1)))
        [[ -n "${SHARDS_SUBSET:-}" ]] && idx=$(tr , '\n' <<< "$SHARDS_SUBSET" | awk -v n="$n" '$1 < n')
        ((smoke)) && idx=0
        ((WORKERS > 1)) && idx=0  # one multi-worker job for the whole run
        for i in $idx; do
            shard=$(printf "shard_%02d_of_%02d" "$i" "$n")
            # The commit is part of the name: jobs of another commit (e.g. the held d7dcf11 jobs 123525-123527, KIVI
            # 2-bit) never count as "already queued" for this one
            sname="$split"; [[ "$DATASET" == mlvu ]] && sname=mlvu
            name="lmix-${EXPECTED_SHA}-${cond}-${sname}${budget_name}-${i}of${n}${seed_name}"
            ((smoke)) && name="lmix-${EXPECTED_SHA}-${cond}-${sname}${budget_name}-smoke"
            done_run=0
            if ((WORKERS > 1)); then
                shard=$(printf "shard_00-%02d_of_%02d" "$((n - 1))" "$n")
                name="lmix-${EXPECTED_SHA}-${cond}-${sname}-${BUDGET}-w${WORKERS}${seed_name}"
                n_done=0  # find on a missing dir would fail the pipeline (pipefail)
                if [[ -d "$run_dir/shards" ]]; then
                    n_done=$(find "$run_dir/shards" -path "*_of_$(printf %02d "$n")/results.json" | wc -l)
                fi
                { [[ -f "$run_dir/results.json" ]] || ((n_done == n)); } && done_run=1
            else
                [[ -f "$run_dir/shards/$shard/results.json" ]] && done_run=1
            fi
            if ((done_run)); then
                table+=("$cond $split $shard $name done"); continue
            fi
            q=""; ((sq)) && q=$(queued_id_of "$name")
            if [[ -n "$q" ]]; then table+=("$cond $split $shard $name queued:$q"); continue; fi
            if ((capped)) || ((sq && n_jobs + 1 > MAX_JOBS)); then
                capped=1; not_submitted+=("$name"); table+=("$cond $split $shard $name NOT-submitted(cap)"); continue
            fi
            cmd=(env MODEL="$MODEL" DATASET="$DATASET" METHOD=infinipot-v BLOCK_SIZE="$block" COMPRESS_FRAMES="$compress"
                MAX_FRAMES=768 EXP_TAG="$tag" OUTPUT_DIR="$OUTPUT_DIR" TOTAL_SHARDS="$n"
                PYTHON_BIN="$PYTHON_BIN" VIRTUAL_ENV="$VIRTUAL_ENV"
                sbatch --parsable --export=ALL --array="$i" --ntasks="$WORKERS" --gpus-per-task=1 -t "$TIME_LIMIT"
                -J "$name" --nice="$NICE" ${exclude_args[@]+"${exclude_args[@]}"} scripts/eval_ovu_slurm.sbatch
                "${cargs[@]}" "${common[@]}" ${gen_args[@]+"${gen_args[@]}"} ${sargs[@]+"${sargs[@]}"} ${smoke_args[@]+"${smoke_args[@]}"})
            echo "($name) ${cmd[*]}"
            if ((dry)); then
                job="<dry>"
            elif ((test_only)); then
                "${cmd[@]/--parsable/--test-only}" || die "sbatch --test-only failed for $name"
                job="<test-only>"
            else
                job=$("${cmd[@]}"); job=${job%%;*}
                n_jobs=$((n_jobs + 1))
                printf '%s\t%s\t%s\t%s\t%s\n' "$job" "$name" "$tag" "$EXPECTED_SHA" "$(date -Is)" >> "$manifest"
            fi
            table+=("$cond $split $shard $name $job")
        done
    done
done

echo
printf '%-12s %-6s %-16s %-30s %s\n' condition split shard job_name job
for r in "${table[@]}"; do
    read -r -a f <<< "$r"
    printf '%-12s %-6s %-16s %-30s %s\n' "${f[@]}"
done
if ((${#not_submitted[@]})); then
    echo
    echo "NOT submitted (MAX_JOBS=$MAX_JOBS reached): ${not_submitted[*]}"
    echo "Re-run the same command when jobs have finished."
fi
