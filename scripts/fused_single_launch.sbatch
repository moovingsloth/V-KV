#!/usr/bin/env bash
#SBATCH -J fused-single
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 04:00:00
#SBATCH -o logs/slurm-%j.out
#
# Single-launch fused decode (FUSED_KV_SINGLE=1) and the CUDA-graph prototype vs the default 3-launch path:
#  1. scripts/verify_single_launch.py: bitwise output match (single, repeat, graph replay) vs 3-launch, error vs a
#     float32 reference, CUDA-event timings incl. FP16 SDPA on the same tokens
#  2. microbenchmark vs FA (bench_fused_decode.py --micro), 3-launch and single
#  3. Video-MME dev shard 0 (same settings as fused_agreement.sbatch): int2_oscar fused with FUSED_KV_SINGLE=1,
#     compared with job 113669's int2_oscar_torch and int2_oscar_fused (3-launch)
# Submit from the repository root, after 113669: sbatch --dependency=afterany:113669 scripts/fused_single_launch.sbatch
set -uo pipefail  # no set -e: every step runs; each exit code is recorded and the job fails if any step failed
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f fused_kv.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source scripts/aurora_env.sh
source scripts/fused_env.sh
export FUSED_EXT_DIR=${FUSED_EXT_DIR:-/data/dlehddnjs245/cache/kivi-build/ext-fused-int2-perf}
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader
echo "git $(git rev-parse HEAD) dirty=$(if [[ -n $(git status --porcelain --untracked-files=no) ]]; then echo 1; else echo 0; fi)"
OUT=results/single_launch
mkdir -p "$OUT"
STATUS=$OUT/step_status.json
declare -A RC
FAILED=0
write_status() {  # write every recorded exit code (and git HEAD) to $STATUS
    { echo "{\"git\": \"$(git rev-parse HEAD)\", \"job\": \"${SLURM_JOB_ID:-}\", \"steps\": {"
      local first=1; for k in "${!RC[@]}"; do if (( !first )); then echo ","; fi; first=0; printf '  "%s": %s' "$k" "${RC[$k]}"; done
      echo "}}"; } > "$STATUS"
}
step() {  # step NAME CMD...: run, log and record the exit code
    local name=$1; shift
    echo "== step $name: $*"
    "$@"; local rc=$?
    RC[$name]=$rc
    echo "== step $name exit=$rc"
    (( rc == 0 )) || FAILED=1
    write_status
}
step verify "$PYTHON_BIN" scripts/verify_single_launch.py --no-graph --out "$OUT/verify.json"  # graph prototype not checked in this run
step micro_3launch "$PYTHON_BIN" scripts/bench_fused_decode.py --micro --out "$OUT/micro_3launch"
step micro_single env FUSED_KV_SINGLE=1 "$PYTHON_BIN" scripts/bench_fused_decode.py --micro --out "$OUT/micro_single"

MODEL_PATH=/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct
ROT_DIR=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096
A=$OUT/agree
step e2e_single env FUSED_KV_SINGLE=1 "$PYTHON_BIN" qwen_inference_ovu.py --model_path "$MODEL_PATH" --dataset videomme --data_path "$VIDEOMME_PATH" \
    --load_dumped --use_block_processing --block_size 46 --compress_frame_num 34 --compression_method infinipot-v \
    --max_frames_num 768 --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 \
    --num_shards 45 --shard_index 0 --output_dir "$A" --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR" \
    --fused_kv_attn --exp_tag int2_oscar_fused
V2=results/fused_agreement_v2/Qwen2-VL-7B-Instruct
M=$A/Qwen2-VL-7B-Instruct
if [[ -d $V2/int2_oscar_torch && -d $V2/int2_oscar_fused && -d $M/int2_oscar_fused ]]; then
    rm -rf "$M/int2_oscar_torch" "$M/int2oscar3launch_torch" "$M/int2oscar3launch_fused"
    cp -r "$V2/int2_oscar_torch" "$M/int2_oscar_torch"            # torch vs single-launch
    cp -r "$V2/int2_oscar_fused" "$M/int2oscar3launch_torch"      # 3-launch fused (as the reference side)
    cp -r "$M/int2_oscar_fused" "$M/int2oscar3launch_fused"       # vs single-launch
    step agreement "$PYTHON_BIN" scripts/fused_agreement.py "$A" --modes int2_oscar int2oscar3launch
else
    echo "agreement skipped: missing run directories (113669 output or single-launch run)"
    RC[agreement]=99; FAILED=1
    write_status
fi
echo "step exit codes: $(for k in "${!RC[@]}"; do printf '%s=%s ' "$k" "${RC[$k]}"; done)-> $STATUS"
exit $FAILED
