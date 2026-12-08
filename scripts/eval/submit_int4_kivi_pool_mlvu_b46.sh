#!/usr/bin/env bash
# INT4 KIVI + adaptive pooling counterpart of gen_mlvu_int4_pool_b46 (minmax INT4 + pooling): MLVU dev,
# Qwen2-VL-7B, budget b46
# (BLOCK_SIZE=46 / COMPRESS_FRAMES=34), MAX_FRAMES=768, paper sampling, one eval_ovu_slurm.sbatch job of
# 4 x RTX 3090 (4 shards, merged by the job). Only --kv_quantizer minmax -> kivi differs from gen_mlvu_int4_pool_b46.
#
#   bash scripts/eval/submit_int4_kivi_pool_mlvu_b46.sh            (on the seraph login node; submits)
#   DRY_RUN=1 bash scripts/eval/submit_int4_kivi_pool_mlvu_b46.sh  (prints the sbatch command only)
#
# KIVI (docs/kivi_int4.md): keys per channel over groups of 32 tokens, values per token in groups of 32, fp16
# scales / zero points, the 128 most recent tokens FP16 (covered by the 5 recent FP16 frames of >= 112 tokens).
# Same FP16-equivalent byte budgets as FP16 / minmax INT4; KIVI's key group statistics are counted in them.
# Needs PR #34 (bounded INT pooling scratch memory) in this checkout; ALLOW_WITHOUT_PR34=1 overrides.
set -euo pipefail

# Filesystem checks under /data are bounded by timeout (FS_TIMEOUT seconds)
FS_TIMEOUT=${FS_TIMEOUT:-30}
die() { echo "submit_int4_kivi_pool_mlvu_b46: $*" >&2; exit 1; }

ROOT=$(timeout "$FS_TIMEOUT" realpath "$(dirname "${BASH_SOURCE[0]}")/../..") || die "cannot resolve the checkout"
case "$ROOT/" in
    /data/dlehddnjs245/*|/home/dlehddnjs245/*) ;;
    *) die "checkout $ROOT is outside /data/dlehddnjs245 and /home/dlehddnjs245" ;;
esac
timeout "$FS_TIMEOUT" test -e "$ROOT/.git" || die "$ROOT is not a git checkout"
cd "$ROOT"
REF=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro

timeout "$FS_TIMEOUT" git merge-base --is-ancestor db3c27c HEAD 2>/dev/null || die "HEAD lacks db3c27c (PR #33, INT4 + pooling)"
if ! timeout "$FS_TIMEOUT" grep -q test_grid_bounded_by_tokens_not_span tests/test_int_kv_pool.py 2>/dev/null; then
    [[ "${ALLOW_WITHOUT_PR34:-0}" == 1 ]] || die "PR #34 is not in this checkout; update it first or set ALLOW_WITHOUT_PR34=1"
    echo "submit_int4_kivi_pool_mlvu_b46: WARNING: submitting without PR #34" >&2
fi
timeout "$FS_TIMEOUT" grep -q '^def kivi_quantize_keys' vkv/quant_kv.py 2>/dev/null || die "this checkout has no --kv_quantizer kivi"

export PYTHON_BIN=${PYTHON_BIN:-$REF/.venv/bin/python}
timeout "$FS_TIMEOUT" test -x "$PYTHON_BIN" || die "Python not found: $PYTHON_BIN"

quant=(--kv_quantizer kivi)

export MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=mlvu METHOD=infinipot-v
export BLOCK_SIZE=46 COMPRESS_FRAMES=34 MAX_FRAMES=768 OUTPUT_DIR=results/ovu
export EXP_TAG=gen_mlvu_int4_kivi_pool_b46
eval_args=(--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
    --kv_bits 4 --adaptive_pooling "${quant[@]}")
cmd=(sbatch --array=0 -J "ipv-gen-mlvu-int4_kivi_pool-b46" -t 14:00:00 --export=ALL
    scripts/eval/eval_ovu_slurm.sbatch "${eval_args[@]}")

for var in PYTHON_BIN MODEL DATASET METHOD BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES OUTPUT_DIR EXP_TAG; do
    echo "$var=${!var}"
done
echo "commit: $(timeout "$FS_TIMEOUT" git log --oneline -1)"
echo "(cd $ROOT && ${cmd[*]})"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
timeout "$FS_TIMEOUT" mkdir -p logs
"${cmd[@]}"
