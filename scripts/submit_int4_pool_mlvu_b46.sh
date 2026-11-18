#!/usr/bin/env bash
# INT4 + adaptive pooling counterpart of job 112882 (ipv-gen-mlvu-fp16_pool-b46): MLVU dev, Qwen2-VL-7B, budget b46
# (BLOCK_SIZE=46 / COMPRESS_FRAMES=34), MAX_FRAMES=768, paper sampling, one eval_ovu_slurm.sbatch job of
# 4 x RTX 3090 (4 shards, merged by the job). Only --kv_bits 16 -> 4 and the quantizer flags differ from 112882.
#
#   bash scripts/submit_int4_pool_mlvu_b46.sh            (on the seraph login node; submits)
#   DRY_RUN=1 bash scripts/submit_int4_pool_mlvu_b46.sh  (prints the sbatch command only)
#
# QUANTIZER=minmax (default) is the INT4 format of every earlier INT4 run (cmp_int4_6kf / 110137,
# gen_mlvu_int4_b46 / 112736, 112805): groups of 64 + key channel norm. QUANTIZER=oscar uses the OSCAR settings
# of the cmp_oscar_int2_* runs instead (EXP_TAG / job name get an _oscar suffix).
# Needs PR #34 (bounded INT pooling scratch memory) in this checkout; ALLOW_WITHOUT_PR34=1 overrides.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
REF=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro
ROT_DIR=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096

die() { echo "submit_int4_pool_mlvu_b46: $*" >&2; exit 1; }

git merge-base --is-ancestor db3c27c HEAD 2>/dev/null || die "HEAD lacks db3c27c (PR #33, INT4 + pooling)"
if ! grep -q test_grid_bounded_by_tokens_not_span tests/test_int_kv_pool.py 2>/dev/null; then
    [[ "${ALLOW_WITHOUT_PR34:-0}" == 1 ]] || die "PR #34 is not in this checkout; update it first or set ALLOW_WITHOUT_PR34=1"
    echo "submit_int4_pool_mlvu_b46: WARNING: submitting without PR #34" >&2
fi

export PYTHON_BIN=${PYTHON_BIN:-$REF/.venv/bin/python}
[[ -x "$PYTHON_BIN" ]] || die "Python not found: $PYTHON_BIN"

QUANTIZER=${QUANTIZER:-minmax}
case "$QUANTIZER" in
    minmax) quant=(--kv_quantizer minmax) suffix= ;;
    oscar)
        for f in k_rotation_qqt_r_h_pbr.pt v_rotation_sst_r_h_pbr.pt; do
            [[ -f "$ROT_DIR/$f" ]] || die "Missing $ROT_DIR/$f"
        done
        quant=(--kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR" --oscar_clip_k 0.96 --oscar_clip_v 0.92)
        suffix=_oscar
        ;;
    *) die "QUANTIZER must be minmax or oscar, got $QUANTIZER" ;;
esac

export MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=mlvu METHOD=infinipot-v
export BLOCK_SIZE=46 COMPRESS_FRAMES=34 MAX_FRAMES=768 OUTPUT_DIR=results/ovu
export EXP_TAG=gen_mlvu_int4_pool${suffix}_b46
eval_args=(--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
    --kv_bits 4 --adaptive_pooling "${quant[@]}")
cmd=(sbatch --array=0 -J "ipv-gen-mlvu-int4_pool${suffix}-b46" -t 14:00:00 --export=ALL
    scripts/eval_ovu_slurm.sbatch "${eval_args[@]}")

mkdir -p logs
for var in PYTHON_BIN MODEL DATASET METHOD BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES OUTPUT_DIR EXP_TAG; do
    echo "$var=${!var}"
done
echo "commit: $(git log --oneline -1)"
echo "(cd $ROOT && ${cmd[*]})"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
"${cmd[@]}"
