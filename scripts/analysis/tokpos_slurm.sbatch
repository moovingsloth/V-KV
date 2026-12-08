#!/usr/bin/env bash
#SBATCH -J ipv-tokpos-3k
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 08:00:00
#SBATCH -o logs/slurm-tokpos-%j.out
# Token-position dump on 5 Video-MME questions (scripts/analysis/tokpos_questions.txt), Qwen2-VL-7B 3K pool:
# FP16 / INT4 KIVI g64 / INT2 OSCAR evals with --dump_retained_tokens --dump_all_layers, then tokpos_aux.py
# (frames, patch grid, full-KV adjacent-frame K/V cosine and static labels, FP16 and INT4 dequant).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[[ -f vkv/qwen_inference_ovu.py ]] || { echo "submit from repo root" >&2; exit 1; }
source env.sh
export PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
export VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
[[ -x "$PYTHON_BIN" ]] || { echo "no $PYTHON_BIN" >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
MP=/data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct
QL=scripts/analysis/tokpos_questions.txt
OUT=results/ovu
OSCAR=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096
echo "job $SLURM_JOB_ID on $(hostname) commit $(git rev-parse --short HEAD) python $PYTHON_BIN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
common=(--dataset videomme --output_dir "$OUT" --model_path "$MP" --use_block_processing --block_size 23
        --compress_frame_num 17 --compression_method infinipot-v --tar_ratio 0.5 --query_ratio 0.125
        --adaptive_pooling --max_frames_num 768 --load_dumped --video_max_pixels 0 --video_total_pixels 19267584
        --question_list "$QL" --dump_retained_tokens --dump_all_layers)
run() { local tag=$1; shift
  [[ -f "$OUT/Qwen2-VL-7B-Instruct/$tag/results.json" ]] && { echo "$tag done"; return; }
  echo "=== $tag $(date)"; "$PYTHON_BIN" -m vkv.qwen_inference_ovu "${common[@]}" --exp_tag "$tag" "$@"; }
run tokpos_fp16_3k_pool_0923788
run tokpos_int4_kivi_g64_3k_pool_0923788 --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64
run tokpos_int2_oscar_3k_pool_0923788 --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$OSCAR"
echo "=== aux $(date)"
"$PYTHON_BIN" scripts/analysis/tokpos_aux.py --model_path "$MP" --question_list "$QL" \
    --out "$OUT/Qwen2-VL-7B-Instruct/tokpos_aux_3k_0923788" --bits 4 --group_size 64
echo "=== all done $(date)"
