#!/usr/bin/env bash
#SBATCH -J kl-acc-corr
#SBATCH -p batch_ugrad
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 04:00:00
#SBATCH -o logs/slurm-%j.out
#
# Error -> accuracy hook on full Video-MME (2700 questions) at the 6K budget (scripts/analysis/kl_accuracy_corr.py): per
# question, attention KL of INT4 (min-max) / INT2 (OSCAR, mode int2_oscar) vs FP16 at the answer query and
# correctness of each mode, then the point-biserial / Spearman correlations (scripts/analysis/analyze_kl_accuracy.py ->
# $RUN_DIR/kl_accuracy_corr.json).
# Qwen2-VL-7B, paper sampling, InfiniPot-V FP16 eviction, budget 46 / 34 frames (6K at 130 tokens per frame), no
# pooling: the setting of docs/int4_vs_fp16_eviction.md. The 4 workers (1 RTX 3090 each) split the videos.
# Submit from the repository root:  mkdir -p logs && sbatch scripts/analysis/kl_accuracy_corr.sbatch [extra args]
#   extra args go to kl_accuracy_corr.py, e.g. --kv_budget 6000 (token reading of 6K) or --limit 6 (smoke test).
#   MODEL_PATH / BLOCK_SIZE / COMPRESS_FRAMES / MAX_FRAMES / KV_BUDGET / RUN_DIR override the defaults.
#   OSCAR_ROTATION_DIR: the OSCAR rotations of Qwen2-VL-7B (scripts/calibration/oscar_calibrate.py on MLVU, docs/oscar_int2.md);
#   the job stops before srun if either rotation file or the third_party/OSCAR submodule is missing
#   (git submodule update --init third_party/OSCAR), or if scripts/calibration/oscar_smoke.py rejects the rotations.
#   The default RUN_DIR names the budget: .../videomme_b46_c34_f768_oscar (frames) or .../videomme_kv6000_f768_oscar
#   (tokens); the _oscar suffix keeps it apart from runs made before INT2 used OSCAR.
# Resubmitting with the same settings resumes: each shard skips the questions whose rows are all in its JSONL.
# Different settings (budget, modes, model, ...) into an existing RUN_DIR are refused (shard_*.config.json).
#
# Estimated runtime: ~1.5 h wall (5-6 GPU-hours over 4 GPUs); limit 4 h for margin and the unmeasured parts.
# Basis (no measured logs of this script yet; results/ and logs/ are not in the repository):
#   - docs/int4_vs_fp16_eviction.md, FP16 eviction 6K no pooling (job 110136, same model / sampling / budget,
#     4 x RTX 3090): mean prefill 14.5 s and decode 0.08 s per question.
#   - Here the prefill runs once per video (900 videos x 14.5 s = 3.6 GPU-h; the compression is query-agnostic),
#     and each of the 2700 questions adds 3 greedy decodes (~0.1 s each; the INT caches hold dequantized values,
#     so they decode at FP16 speed), two INT round trips of the cache plus the KL hook (estimated < 1 s), and the
#     reload of the dumped video inputs (not measured; assumed 1-2 s) = 1.5-2.5 GPU-h.
#   - For scale: kv_modes_videomme.sbatch (12 h) and eval_ovu_slurm.sbatch (8 h) budget a full 2700-question pass
#     that prefills every question again, i.e. 3x the prefills of this job.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f vkv/quant_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
export MODEL_PATH=${MODEL_PATH:-/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct}
export OSCAR_ROTATION_DIR=${OSCAR_ROTATION_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}
for _f in k_rotation_qqt_r_h_pbr.pt v_rotation_sst_r_h_pbr.pt; do
    [[ -f "$OSCAR_ROTATION_DIR/$_f" ]] || { echo "OSCAR_ROTATION_DIR=$OSCAR_ROTATION_DIR has no $_f" >&2; exit 1; }
done
unset _f
[[ -f third_party/OSCAR/rotation/compute_kv_rotation.py ]] || {
    echo "third_party/OSCAR/rotation/compute_kv_rotation.py is missing: git submodule update --init third_party/OSCAR" >&2
    exit 1
}
source scripts/setup/aurora_env.sh
# Not set by aurora_env.sh; would default to ~/.nv and ~/.cache, which compute nodes cannot use
export CUDA_CACHE_PATH=$ROOT/cache/nv HF_XET_CACHE=$ROOT/cache/hf-xet-infinipot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for _var in HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE TRANSFORMERS_CACHE TORCH_HOME TRITON_CACHE_DIR TMPDIR \
            XDG_CACHE_HOME MPLCONFIGDIR CUDA_CACHE_PATH HF_XET_CACHE; do
    [[ "${!_var}" == /data/dlehddnjs245/* ]] || { echo "$_var=${!_var} is outside /data/dlehddnjs245" >&2; exit 1; }
done
unset _var
mkdir -p "$CUDA_CACHE_PATH"

export BLOCK_SIZE=${BLOCK_SIZE:-46} COMPRESS_FRAMES=${COMPRESS_FRAMES:-34} MAX_FRAMES=${MAX_FRAMES:-768}
export NUM_SHARDS=${SLURM_NTASKS:-4}
# --kv_budget among the extra args wins over KV_BUDGET (it is passed after it), so name the run dir after it
KV_BUDGET=${KV_BUDGET:-0}
_args=("$@")
for ((_i = 0; _i < ${#_args[@]}; _i++)); do
    case ${_args[_i]} in
        --kv_budget=*) KV_BUDGET=${_args[_i]#*=} ;;
        --kv_budget) KV_BUDGET=${_args[_i + 1]:-} ;;
    esac
done
unset _args _i
[[ "$KV_BUDGET" =~ ^[0-9]+$ ]] || { echo "--kv_budget / KV_BUDGET must be a non-negative integer: '$KV_BUDGET'" >&2; exit 1; }
export KV_BUDGET
if (( KV_BUDGET > 0 )); then _budget=kv${KV_BUDGET}; else _budget=b${BLOCK_SIZE}_c${COMPRESS_FRAMES}; fi
export RUN_DIR=${RUN_DIR:-results/kl_accuracy/$(basename "$MODEL_PATH")/videomme_${_budget}_f${MAX_FRAMES}_oscar}
unset _budget
mkdir -p "$RUN_DIR/logs"

echo "Job $SLURM_JOB_ID on $(hostname): $MODEL_PATH block=$BLOCK_SIZE compress=$COMPRESS_FRAMES kv_budget=$KV_BUDGET -> $RUN_DIR"
echo "OSCAR rotations: $OSCAR_ROTATION_DIR"
# 28 layers x 128 x 128, orthogonal, OSCAR INT2 round trip + KL hook on random tensors (CPU, seconds)
"$PYTHON_BIN" scripts/calibration/oscar_smoke.py "$OSCAR_ROTATION_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

srun --ntasks="$NUM_SHARDS" --gpus-per-task=1 --kill-on-bad-exit=1 \
    --output="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.out" \
    --error="$RUN_DIR/logs/job-${SLURM_JOB_ID}-worker-%t.err" \
    bash -c '
        echo "shard $SLURM_PROCID of $NUM_SHARDS on GPU ${CUDA_VISIBLE_DEVICES:-?}"
        exec "$PYTHON_BIN" scripts/analysis/kl_accuracy_corr.py --model_path "$MODEL_PATH" --data_path "$VIDEOMME_PATH" \
            --out "$RUN_DIR" --block_size "$BLOCK_SIZE" --compress_frame_num "$COMPRESS_FRAMES" \
            --max_frames_num "$MAX_FRAMES" --kv_budget "$KV_BUDGET" --oscar_rotation_dir "$OSCAR_ROTATION_DIR" \
            --num_shards "$NUM_SHARDS" --shard_index "$SLURM_PROCID" "$@"
    ' kl-acc-corr "$@"

"$PYTHON_BIN" scripts/analysis/analyze_kl_accuracy.py "$RUN_DIR"/shard_*_of_"$(printf %02d "$NUM_SHARDS")".jsonl \
    --out "$RUN_DIR/kl_accuracy_corr.json"
echo "wrote $RUN_DIR/kl_accuracy_corr.json"
