#!/usr/bin/env bash
#SBATCH -J fused-smoke
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 01:45:00
#SBATCH -o logs/slurm-%j.out
#
# Smoke test of --fused (scripts/fused_smoke.py): the first N_QUESTIONS (20) questions of the Video-MME dev list, with
# the settings of the original dev runs (scripts/submit_dev_queue.sh: Qwen2-VL-7B, paper sampling, --tar_ratio 0.5
# --query_ratio 0.125, infinipot-v, 3k = block 23 / compress 17), each mode with the flag off (PyTorch dequant path) and
# with --fused, compared per question and against the original 0923788 runs (EXP_TAG dev_<mode>_rep2).
# Output: results/fused_smoke/<short sha>_<job id>/ (answers.jsonl, summary.json, summary.md, one eval dir per run).
# Submit from the repository root; arguments = modes (default: int4_kivi_g64_3k int2_oscar_3k, then the --equal_bytes
# variants int4_kivi_g64_3k_eqb int2_oscar_3k_eqb):
#   PYTHON_BIN=/path/.venv/bin/python sbatch scripts/fused_smoke.sbatch [mode ...]
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f fused_kv.py && -f qwen_inference_ovu.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source env.sh
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
MODEL="${MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
source scripts/resolve_model.sh "$MODEL"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
export FUSED_EXT_DIR="${FUSED_EXT_DIR:-/data/dlehddnjs245/cache/kivi-build/ext-$(basename "$PWD")}"
case "$FUSED_EXT_DIR" in /data/dlehddnjs245/*) ;; *) echo "FUSED_EXT_DIR outside /data/dlehddnjs245" >&2; exit 1 ;; esac

N_QUESTIONS=${N_QUESTIONS:-20}
DEV_LIST=${DEV_LIST:-/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt}
ROT_DIR=${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}
ORIG=${ORIG:-/data/dlehddnjs245/projects/InfiniPot-V-wt/kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct}
OUT=results/fused_smoke/$(git rev-parse --short HEAD)_${SLURM_JOB_ID}
mkdir -p "$OUT"
echo "Job $SLURM_JOB_ID on $(hostname): commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l) out=$OUT"
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader || true

declare -A MODES=([int4_kivi_g64_3k]="--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64"
                  [int2_oscar_3k]="--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR"
                  [int4_kivi_g64_3k_eqb]="--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 --equal_bytes"
                  [int2_oscar_3k_eqb]="--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR --equal_bytes")
# eval_ovu_slurm.sbatch's fixed args + submit_dev_queue.sh's PAPER args and 3k budget, one shard
common=(--dataset videomme --output_dir "$OUT" --model_path "$MODEL_PATH" --use_block_processing --block_size 23
        --compress_frame_num 17 --compression_method infinipot-v --max_frames_num 768 --load_dumped
        --num_shards 1 --shard_index 0
        --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
        --video_list "$DEV_LIST")
RUNS=("$@"); ((${#RUNS[@]})) || RUNS=(int4_kivi_g64_3k int2_oscar_3k int4_kivi_g64_3k_eqb int2_oscar_3k_eqb)
status=0
# GPU unit tests of the kernel first (also JIT-builds the extension into FUSED_EXT_DIR once, outside the timed runs)
echo "=== tests.test_fused_kernel ($(date +%T)) ==="
( source scripts/fused_env.sh; export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID}
  srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 "$PYTHON_BIN" -m unittest tests.test_fused_kernel -v ) \
    > "$OUT/unit_test_fused_kernel.log" 2>&1 && echo "unit tests OK" || { echo "unit tests FAILED"; status=1; }
tail -n 5 "$OUT/unit_test_fused_kernel.log"
done_modes=()
orig=()
for mode in "${RUNS[@]}"; do
    [[ -n "${MODES[$mode]:-}" ]] || { echo "unknown mode $mode" >&2; exit 1; }
    for path in torch fused; do
        echo "=== ${mode}_${path} ($(date +%T)) ==="
        # shellcheck disable=SC2086
        cmd=("$PYTHON_BIN" scripts/fused_smoke.py run --n_questions "$N_QUESTIONS" -- "${common[@]}" ${MODES[$mode]}
             --exp_tag "${mode}_${path}")
        if [[ $path == fused ]]; then
            # Flag-off runs keep eval_ovu_slurm.sbatch's environment; only --fused gets the JIT toolchain
            ( source scripts/fused_env.sh; export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID}
              srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 "${cmd[@]}" --fused ) || status=1
        else
            srun --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 "${cmd[@]}" || status=1
        fi
    done
    done_modes+=("$mode")
    [[ -f "$ORIG/dev_${mode}_rep2/results.json" ]] && orig+=("$mode=$ORIG/dev_${mode}_rep2/results.json")
    "$PYTHON_BIN" scripts/fused_smoke.py summarize "$OUT" --modes "${done_modes[@]}" --orig "${orig[@]}" || status=1
done
echo "exit status $status ($(date +%T))"
exit $status
