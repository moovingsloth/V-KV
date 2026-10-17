#!/usr/bin/env bash
# Efficiency profiling runs (30 Video-MME videos, 1 GPU each), reusable for later kernel reruns:
#   bash scripts/submit_profile_eff.sh <setting> [...]   (repo root; OUT_ROOT, PYTHON_BIN, ROT_DIR, TAG_SUFFIX, EXTRA_ARGS overridable)
# 24 GB GPUs: the FLOP count's math attention OOMs at 12k / eqtok with 1024-query chunks. 12k can count FLOPs with
# EXTRA_ARGS="--profile_flops_q_chunk 256" (same FLOPs, smaller fp32 score chunks); EXTRA_ARGS="--profile_flops_samples 0"
# skips the count. Fused INT KV attention (kv_bits 4 / 2 settings, not the fake-quant *_eqtok): EXTRA_ARGS="--fused"
# TAG_SUFFIX=_fused (profile_eff.sbatch then sources scripts/fused_env.sh).
set -euo pipefail
OUT_ROOT=${OUT_ROOT:-/data/dlehddnjs245/projects/InfiniPot-V/results/efficiency}
export PYTHON_BIN=${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro/.venv/bin/python}
ROT_DIR=${ROT_DIR:-/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096}
mkdir -p logs
for s in "$@"; do
  qr=0.125
  case "$s" in
    *_3k) b=23 c=17;; *_6k) b=46 c=34;; *_12k) b=92 c=68;;
    fp16_eqtok) b=117 c=105 qr=0.045;; int2_oscar_eqtok|int2_nooscar_eqtok) b=46 c=34;;
    *) echo "unknown $s"; exit 1;;
  esac
  case "$s" in
    fp16_*) m=(--kv_bits 16);;
    int4_*) m=(--kv_bits 4);;
    int2_oscar_eqtok) m=(--kv_bits 16 --fake_quant_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR");;
    int2_nooscar_eqtok) m=(--kv_bits 16 --fake_quant_bits 2 --kv_quantizer minmax);;
    int2_oscar_*) m=(--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR");;
    int2_nooscar_*) m=(--kv_bits 2);;
  esac
  tag=profile_${s}${TAG_SUFFIX:-}
  MODEL=Qwen/Qwen2-VL-7B-Instruct BLOCK_SIZE=$b COMPRESS_FRAMES=$c OUTPUT_DIR=$OUT_ROOT/runs EXP_TAG=$tag \
  PROFILE_OUT=$OUT_ROOT/$tag sbatch --parsable -J ipv-$tag --export=ALL scripts/profile_eff.sbatch \
    "${m[@]}" --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio $qr ${EXTRA_ARGS:-} | sed "s/$/ $tag/"
done
