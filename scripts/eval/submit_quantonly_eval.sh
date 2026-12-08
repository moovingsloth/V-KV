#!/usr/bin/env bash
# Quantization only, equal tokens (docs/quantonly.md): Video-MME long and short of Qwen2-VL-7B with EXACTLY the tokens
# the FP16 InfiniPot-V 6K pooling-on reference keeps (job 121800, --dump_keep_steps), replayed with
# --force_keep_indices_from (no byte budget), stored as
#   tok-all4        uniform INT4 KIVI g64                        (the replay of job 121812, now with sparsity)
#   tok-all2        uniform INT2 OSCAR                           (the replay of job 121813, now with sparsity)
#   tok-red4_blue2  layer-wise mixed: configs/layermix/red4_blue2.json, 4-bit layers KIVI g64, 2-bit layers OSCAR
#   tok-all2-sys0fp16   (docs/quantonly_ab.md, condition A; not in the default CONDS) uniform INT2 OSCAR, but only the
#                   first system token (position 0) stays FP16; the other system tokens INT2 (--sys_fp16_tokens 1)
#   tok-all2-v4l14to27  (docs/quantonly_ab.md, condition B; not in the default CONDS) uniform INT2 OSCAR keys; the
#                   values of layers 14-27 KIVI INT4 g64 (--value_4bit_layers 14-27 --kivi_group_size 64)
#   scripts/eval/submit_quantonly_ab.sh submits these two (20 jobs) from the quantonly-ab worktree
#   tok-fp16        optional, not in the default CONDS: FP16 InfiniPot-V without replay (its own selection, the
#                   reference's settings), as the FP16 sparsity baseline
# The question / answer tokens' KV stays FP16 in every condition. Same blocks, frames and common arguments as
# scripts/eval/submit_layermix_eval.sh (BLOCK 46 / COMPRESS 34, 768 frames, ROT_DIR of job 117433), plus
# --attn_sparsity_dir <run dir>/attn_sparsity/shard_XX (per-decode-step attention sparsity) unless SPARSITY=0.
# One sbatch per shard = one 1-GPU job (--array=<i> of scripts/eval/eval_ovu_slurm.sbatch with TOTAL_SHARDS); the last
# shard of a run merges it (scripts/eval/merge_shards.py); scripts/analysis/quantonly_summary.py makes the tables.
# Run on the seraph login node:
#
#   EXPECTED_SHA=<short sha> DRY_RUN=1 bash scripts/eval/submit_quantonly_eval.sh     prints the shard table and commands
#   EXPECTED_SHA=<short sha> TEST_ONLY=1 bash scripts/eval/submit_quantonly_eval.sh   sbatch --test-only per shard
#   EXPECTED_SHA=<short sha> bash scripts/eval/submit_quantonly_eval.sh               submits
#
# CONDS (default "tok-all4 tok-all2 tok-red4_blue2"), SPLITS (default "long short"), LONG_SHARDS (default 6) /
# SHORT_SHARDS (default 4) video shards per split: 3 x (6 + 4) = 30 single-GPU jobs. SHARDS_SUBSET=0,2 submits only
# those shard indices (reruns). Repeatable: a shard is skipped if its results.json exists or a job with its name is
# pending / running. MAX_JOBS (default 32, seraph's per-user cap incl. array tasks): stops before exceeding it and
# lists the rest. NICE (default 0; the layermix jobs it must follow are all already RUNNING) is passed as --nice.
# TIME_LIMIT default 08:00:00 (docs/quantonly.md "Runtime estimate": about 1.5-2.1 h per shard at 128 new tokens per
# answer, up to 4.7 h long / 6.4 h short if every answer reaches 512; batch_grad has no time limit).
# REF_DIR (default the 121800 run dir): its merged retained_tokens/ must hold a dump for every question of SPLITS
# (scripts/analysis/check_ref_coverage.py, EXPECT_PER_SPLIT default 900 questions per split; checked before any submission,
# in DRY_RUN only if REF_DIR exists). A question without a dump makes the replay raise and ends that shard's job.
# ANSWER_MODE (default reason) / MAX_NEW_TOKENS (default 512): passed as --answer_mode / --max_new_tokens (set either to
# "" to leave the vkv/qwen_inference_ovu.py default: letter / 300); reason adds "_reason" to the run tag and "-reason" to
# job names. MIN_NEW_TOKENS (default 128 with reason, else ""): --min_new_tokens, the stop tokens are masked for that many
# steps (Qwen2-VL-7B otherwise stops right after the letter: smoke 123685, 2 tokens); reason with it tags the run
# "_reasonmin<N>" and the jobs "-reasonmin<N>", so these runs never share a folder with the letter-only 9f490d7 ones.
# SMOKE=1 (+ SMOKE_SAMPLES, default 2): one shard per (cond, split), --max_samples, "_smoke" / "-smoke".
# Results: $OUTPUT_DIR/Qwen2-VL-7B-Instruct/quantonly_<cond>_vmme<split>_6k_pool_<sha>/
# Job names: qo-<sha>-<cond>-<split>-<i>of<N>. Manifest of submitted jobs: $OUTPUT_DIR/submitted_<sha>.tsv.
# Refuses unless WT is at EXPECTED_SHA with no modified tracked file and PYTHON_BIN is executable.
# Only /data/dlehddnjs245 paths are used; DRY_RUN creates nothing.
set -euo pipefail
die() { echo "submit_quantonly_eval: $*" >&2; exit 1; }

WT="${WT:-/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly}"
EXPECTED_SHA="${EXPECTED_SHA:?set EXPECTED_SHA to the short commit to evaluate (git rev-parse --short HEAD)}"
VENV_DEFAULT=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export VIRTUAL_ENV="${VIRTUAL_ENV:-$VENV_DEFAULT}"
export PYTHON_BIN="${PYTHON_BIN:-$VENV_DEFAULT/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-$WT/results/quantonly_20261117}"
# FP16 reference with per-step keep masks (job 121800, commit 46ffb8a; merged retained_tokens/)
REF_DIR="${REF_DIR:-/data/dlehddnjs245/projects/InfiniPot-V-wt/eqtok-shardmerge/results/ovu/Qwen2-VL-7B-Instruct/eqtok1111b_vmme_6k_pool_fp16ref_46ffb8a}"
CONDS="${CONDS:-tok-all4 tok-all2 tok-red4_blue2}"
SPLITS="${SPLITS:-long short}"
LONG_SHARDS="${LONG_SHARDS:-6}"
SHORT_SHARDS="${SHORT_SHARDS:-4}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
# OSCAR rotations of the 2-bit layers: the ones of the INT2 OSCAR baseline 117433, headmix and layermix
ROT_DIR="${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}"
MAX_JOBS="${MAX_JOBS:-32}"
NICE="${NICE:-0}"
SPARSITY="${SPARSITY:-1}"
# Dongwon 11/17 18:57 "이유 설명까지 길게 생성하는 설정으로 해.": letter first, then the explanation, 512 new tokens
ANSWER_MODE="${ANSWER_MODE-reason}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS-512}"
# Qwen2-VL-7B answers "C" + <|im_end|> to the reason prompt (smoke 123685): mask the stop tokens for 128 steps
if [[ -z "${MIN_NEW_TOKENS+x}" ]]; then
    if [[ "$ANSWER_MODE" == reason ]]; then MIN_NEW_TOKENS=128; else MIN_NEW_TOKENS=""; fi
fi
# SMOKE=1: one shard per (condition, split) with --max_samples SMOKE_SAMPLES (default 2), tag / name suffix smoke
SMOKE="${SMOKE:-0}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-2}"
EXPECT_PER_SPLIT="${EXPECT_PER_SPLIT:-900}"
MODEL=Qwen/Qwen2-VL-7B-Instruct

for v in "$WT" "$OUTPUT_DIR" "$PYTHON_BIN" "$VIRTUAL_ENV" "$ROT_DIR" "$REF_DIR"; do
    case "$v" in /data/dlehddnjs245/*|/home/dlehddnjs245/*) ;; *) die "path outside /data/dlehddnjs245: $v" ;; esac
done
for n in "$LONG_SHARDS" "$SHORT_SHARDS" "$MAX_JOBS" "$NICE" "$EXPECT_PER_SPLIT"; do
    [[ "$n" =~ ^[0-9]+$ ]] || die "LONG_SHARDS / SHORT_SHARDS / MAX_JOBS / NICE / EXPECT_PER_SPLIT must be integers"
done
((LONG_SHARDS >= 1 && SHORT_SHARDS >= 1)) || die "LONG_SHARDS and SHORT_SHARDS must be >= 1"
for s in $SPLITS; do [[ "$s" == long || "$s" == short || "$s" == medium ]] || die "unknown split $s"; done
for c in $CONDS; do
    [[ " tok-all4 tok-all2 tok-red4_blue2 tok-fp16 tok-all2-sys0fp16 tok-all2-v4l14to27 " == *" $c "* ]] \
        || die "unknown condition $c"
done
[[ "$SPARSITY" == 0 || "$SPARSITY" == 1 ]] || die "SPARSITY must be 0 or 1"
[[ "$SMOKE" == 0 || "$SMOKE" == 1 ]] || die "SMOKE must be 0 or 1"
[[ "$SMOKE_SAMPLES" =~ ^[1-9][0-9]*$ ]] || die "SMOKE_SAMPLES must be a positive integer"
[[ -z "${SHARDS_SUBSET:-}" || "$SHARDS_SUBSET" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "SHARDS_SUBSET must look like 0,2"
[[ -z "${ANSWER_MODE:-}" || "$ANSWER_MODE" == letter || "$ANSWER_MODE" == reason ]] \
    || die "ANSWER_MODE must be letter or reason"
[[ -z "${MAX_NEW_TOKENS:-}" || "$MAX_NEW_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_NEW_TOKENS must be a positive integer"
[[ -z "${MIN_NEW_TOKENS:-}" || "$MIN_NEW_TOKENS" =~ ^[0-9]+$ ]] || die "MIN_NEW_TOKENS must be a non-negative integer"
[[ -z "${MIN_NEW_TOKENS:-}" ]] || ((MIN_NEW_TOKENS <= ${MAX_NEW_TOKENS:-300})) \
    || die "MIN_NEW_TOKENS ($MIN_NEW_TOKENS) must be <= MAX_NEW_TOKENS (${MAX_NEW_TOKENS:-300})"

cd "$WT" && [ "$(git rev-parse --short HEAD)" = "$EXPECTED_SHA" ] && [ "$(git status --porcelain -uno | wc -l)" = 0 ] \
    && [ -x "$PYTHON_BIN" ] \
    || die "refusing: need $WT at $EXPECTED_SHA (HEAD $(git -C "$WT" rev-parse --short HEAD 2>/dev/null || echo ?)), no modified tracked files and an executable PYTHON_BIN ($PYTHON_BIN)"
for flag in --layer_bits --durations --force_keep_indices_from --attn_sparsity_dir --answer_mode \
        $([[ -n "${MIN_NEW_TOKENS:-}" && "$MIN_NEW_TOKENS" != 0 ]] && echo --min_new_tokens) \
        $([[ " $CONDS " == *" tok-all2-sys0fp16 "* ]] && echo --sys_fp16_tokens) \
        $([[ " $CONDS " == *" tok-all2-v4l14to27 "* ]] && echo --value_4bit_layers); do
    grep -q -- "\"$flag\"" vkv/qwen_inference_ovu.py || die "this checkout has no $flag"
done
[[ -d "$ROT_DIR" ]] || die "OSCAR rotations not found: $ROT_DIR"
[[ -f configs/layermix/red4_blue2.json ]] || die "no configs/layermix/red4_blue2.json"

dry=0; [[ "${DRY_RUN:-0}" == 1 ]] && dry=1
test_only=0; [[ "${TEST_ONLY:-0}" == 1 ]] && test_only=1

# The reference must cover every question of SPLITS (only if a condition replays it)
if [[ " $CONDS " == *" tok-all"* || " $CONDS " == *" tok-red4_blue2 "* ]]; then
    if [[ -d "$REF_DIR" ]]; then
        "$PYTHON_BIN" scripts/analysis/check_ref_coverage.py "$REF_DIR" --durations "$(tr ' ' , <<< "$SPLITS")" \
            --expect_per_split "$EXPECT_PER_SPLIT" || die "the reference $REF_DIR does not cover the questions"
    elif ((dry)); then
        echo "Note: REF_DIR $REF_DIR not found here; coverage not checked (DRY_RUN)"
    else
        die "reference not found: $REF_DIR"
    fi
fi

# Arguments of each condition. 4-bit: KIVI g64, residual 128 (default); 2-bit: OSCAR with ROT_DIR, clip 0.96 / 0.92
# and centered keys (defaults); the 2-bit format flag of the mixed condition is not passed (default oscar).
common=(--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --query_ratio 0.125 --tar_ratio 0.5)
cond_args() {
    case "$1" in
        tok-all4) echo "--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 --force_keep_indices_from $REF_DIR" ;;
        tok-all2) echo "--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR --force_keep_indices_from $REF_DIR" ;;
        tok-red4_blue2) echo "--kv_bits mixed --layer_bits $WT/configs/layermix/red4_blue2.json --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR --force_keep_indices_from $REF_DIR" ;;
        tok-all2-sys0fp16) echo "--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR --force_keep_indices_from $REF_DIR --sys_fp16_tokens 1" ;;
        tok-all2-v4l14to27) echo "--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR --force_keep_indices_from $REF_DIR --value_4bit_layers 14-27 --kivi_group_size 64" ;;
        tok-fp16) echo "--kv_bits 16" ;;
    esac
}
shards_of() { if [[ "$1" == long ]]; then echo "$LONG_SHARDS"; else echo "$SHORT_SHARDS"; fi; }
answer_args=()
[[ -n "${ANSWER_MODE:-}" ]] && answer_args+=(--answer_mode "$ANSWER_MODE")
[[ -n "${MAX_NEW_TOKENS:-}" ]] && answer_args+=(--max_new_tokens "$MAX_NEW_TOKENS")
min_tag=""
if [[ -n "${MIN_NEW_TOKENS:-}" && "$MIN_NEW_TOKENS" != 0 ]]; then
    answer_args+=(--min_new_tokens "$MIN_NEW_TOKENS"); min_tag="min$MIN_NEW_TOKENS"
fi
mode_tag=""; mode_name=""
[[ "${ANSWER_MODE:-letter}" == reason ]] && { mode_tag="_reason$min_tag"; mode_name="-reason$min_tag"; }
[[ "${ANSWER_MODE:-letter}" != reason && -n "$min_tag" ]] && { mode_tag="_$min_tag"; mode_name="-$min_tag"; }
smoke_args=()
if ((SMOKE)); then mode_tag+="_smoke"; mode_name+="-smoke"; smoke_args=(--max_samples "$SMOKE_SAMPLES"); fi

sq=0; queued=""; n_jobs=0
if ! ((dry || test_only)) && command -v squeue > /dev/null; then
    sq=1
    user="${USER:-$(id -un)}"
    queued=$(squeue -u "$user" -h -o "%i %j")
    n_jobs=$(squeue -u "$user" -h -r | wc -l)
fi
queued_id_of() { awk -v n="$1" '$2 == n { print $1; exit }' <<< "$queued"; }

table=(); not_submitted=(); capped=0
((dry)) || mkdir -p "$OUTPUT_DIR" logs
manifest="$OUTPUT_DIR/submitted_${EXPECTED_SHA}.tsv"
for cond in $CONDS; do
    read -r -a cargs <<< "$(cond_args "$cond")"
    for split in $SPLITS; do
        n=$(shards_of "$split"); ((SMOKE)) && n=1
        tag="quantonly_${cond}_vmme${split}_6k_pool${mode_tag}_${EXPECTED_SHA}"
        run_dir="$OUTPUT_DIR/${MODEL##*/}/$tag"
        idx=$(seq 0 $((n - 1)))
        [[ -n "${SHARDS_SUBSET:-}" ]] && idx=$(tr , '\n' <<< "$SHARDS_SUBSET" | awk -v n="$n" '$1 < n')
        for i in $idx; do
            shard=$(printf "shard_%02d_of_%02d" "$i" "$n")
            name="qo-${EXPECTED_SHA}-${cond}${mode_name}-${split}-${i}of${n}"
            if [[ -f "$run_dir/shards/$shard/results.json" ]]; then
                table+=("$cond $split $shard $name done"); continue
            fi
            q=""; ((sq)) && q=$(queued_id_of "$name")
            if [[ -n "$q" ]]; then table+=("$cond $split $shard $name queued:$q"); continue; fi
            if ((capped)) || ((sq && n_jobs + 1 > MAX_JOBS)); then
                capped=1; not_submitted+=("$name"); table+=("$cond $split $shard $name NOT-submitted(cap)"); continue
            fi
            sparsity_args=()
            ((SPARSITY)) && sparsity_args=(--attn_sparsity_dir "$run_dir/attn_sparsity/$(printf "shard_%02d" "$i")")
            cmd=(env MODEL="$MODEL" DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34
                MAX_FRAMES=768 EXP_TAG="$tag" OUTPUT_DIR="$OUTPUT_DIR" TOTAL_SHARDS="$n"
                PYTHON_BIN="$PYTHON_BIN" VIRTUAL_ENV="$VIRTUAL_ENV"
                sbatch --parsable --export=ALL --array="$i" --ntasks=1 --gpus-per-task=1 -t "$TIME_LIMIT"
                -J "$name" --nice="$NICE" scripts/eval/eval_ovu_slurm.sbatch
                "${cargs[@]}" "${common[@]}" --durations "$split" ${sparsity_args[@]+"${sparsity_args[@]}"}
                ${answer_args[@]+"${answer_args[@]}"} ${smoke_args[@]+"${smoke_args[@]}"})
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
printf '%-16s %-6s %-16s %-40s %s\n' condition split shard job_name job
for r in "${table[@]}"; do
    read -r -a f <<< "$r"
    printf '%-16s %-6s %-16s %-40s %s\n' "${f[@]}"
done
if ((${#not_submitted[@]})); then
    echo
    echo "NOT submitted (MAX_JOBS=$MAX_JOBS reached): ${not_submitted[*]}"
    echo "Re-run the same command when jobs have finished."
fi
