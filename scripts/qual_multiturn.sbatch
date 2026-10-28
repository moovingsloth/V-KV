#!/usr/bin/env bash
#SBATCH -p batch_ugrad
#SBATCH -J ipv-qual-multiturn
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 03:00:00
#SBATCH -o /data/dlehddnjs245/tmp/qual_multiturn/slurm-%j.out
# Figure A1 style multi-turn qualitative run: MLVU ego_82, Qwen2-VL-7B, same settings as eff1028 (3K = block 23/17).
set -uo pipefail
WT=/data/dlehddnjs245/projects/InfiniPot-V-wt/qual-multiturn
export PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
[[ -x $PYTHON_BIN ]] || { echo "no venv $PYTHON_BIN"; exit 1; }
cd $WT; source env.sh
source scripts/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TMPDIR=/data/dlehddnjs245/tmp/slurm-$SLURM_JOB_ID; mkdir -p $TMPDIR
O=/data/dlehddnjs245/tmp/qual_multiturn/out; mkdir -p $O
echo "commit $(git rev-parse --short HEAD) dirty=$(git status --porcelain -uno | wc -l) PYTHON_BIN=$PYTHON_BIN host=$(hostname)"
V=/data/dlehddnjs245/datasets/InfiniPot-V/MLVU/video/3_ego/ego_82.mp4
C=(--model_path "$MODEL_PATH" --video $V --questions /data/dlehddnjs245/tmp/qual_multiturn/questions.json
   --max_frames_num 768 --adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125)
IPV=(--compression_method infinipot-v --block_size 23 --compress_frame_num 17)
run(){ n=$1; shift; echo "=== $n $(date)"; $PYTHON_BIN qual_multiturn.py "${C[@]}" --cond $n --out $O/$n.json "$@" || echo "FAILED $n"; }
run ipv_fp16_3k   "${IPV[@]}" --kv_bits 16
run ipv_int4_kivi_g64_3k "${IPV[@]}" --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64
run snapkv_3k_q1  --compression_method none --block_size 23 --compress_frame_num 0 --kv_bits 16 --low_mem_prefill on --snapkv_budget_from $O/ipv_fp16_3k.json
run fullkv        --compression_method none --block_size 23 --compress_frame_num 0 --kv_bits 16 --low_mem_prefill on
run ipv_int2_oscar_3k "${IPV[@]}" --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir mlvu_v8_t4096
rm -rf $TMPDIR; echo "done $(date)"
