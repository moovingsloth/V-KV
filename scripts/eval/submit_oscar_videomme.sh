#!/usr/bin/env bash
# Full Video-MME runs for the OSCAR INT2 comparison at the paper's budgets (Qwen2-VL-7B, paper sampling, no pooling;
# same settings as the cmp_* runs of docs/int4_vs_fp16_eviction.md). Each run is one eval_ovu_slurm.sbatch job of
# 4 x RTX 3090 (4 shards, merged by the job).
#
#   bash scripts/eval/submit_oscar_videomme.sh <run> [<run> ...]        (from the repository root, on the login node)
#
# Runs (budget 6kf = 46 / 34 frames, 3kf = 23 / 17 frames):
#   oscar_fq2_{6kf,3kf}    step 1, equal tokens: FP16 eviction, kept tokens older than the 5 / 2 recent frames
#                          quantized -> dequantized once with OSCAR INT2 (--fake_quant_bits 2)
#   minmax_fq2_{6kf,3kf}   control for step 1: the same with the existing INT2 (groups of 64, key channel norm)
#   oscar_int2_{6kf,3kf}   step 2, equal bytes: INT2 storage with OSCAR (84 B per token and head, ~6.1 tokens per
#                          FP16 token); compare with cmp_int2_* (58.8 / 53.8) and cmp_fp16_nopool_* (62.2 / 60.5)
# ROT_DIR overrides the rotation directory (default: scripts/calibration/oscar_calibrate.sbatch output).
# DEPENDENCY=afterok:<calibration job id> queues the runs behind a calibration job that has not finished yet.
set -euo pipefail
[[ -f vkv/quant_kv.py ]] || { echo "Run from the repository root." >&2; exit 1; }
(($#)) || { sed -n "2,18p" "$0"; exit 1; }

MODEL=${MODEL:-Qwen/Qwen2-VL-7B-Instruct}
ROT_DIR=${ROT_DIR:-results/oscar/${MODEL##*/}/mlvu_v8_t4096}
if [[ -z "${DEPENDENCY:-}" ]]; then
    for f in k_rotation_qqt_r_h_pbr.pt v_rotation_sst_r_h_pbr.pt; do
        [[ -f "$ROT_DIR/$f" ]] || { echo "Missing $ROT_DIR/$f: run scripts/calibration/oscar_calibrate.sbatch first." >&2; exit 1; }
    done
fi
ROT_DIR=$(readlink -m "$ROT_DIR")
[[ "$ROT_DIR" == /data/dlehddnjs245/* ]] || { echo "Rotation dir outside /data/dlehddnjs245: $ROT_DIR" >&2; exit 1; }
PAPER=(--query_ratio 0.125 --video_max_pixels 0 --video_total_pixels $((24576 * 28 * 28)))
mkdir -p logs

for run in "$@"; do
    case "$run" in
        *_6kf) block=46 compress=34 ;;
        *_3kf) block=23 compress=17 ;;
        *) echo "Unknown run: $run" >&2; exit 1 ;;
    esac
    case "${run%_*}" in
        oscar_fq2)  mode=(--kv_bits 16 --fake_quant_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR") ;;
        minmax_fq2) mode=(--kv_bits 16 --fake_quant_bits 2 --kv_quantizer minmax) ;;
        oscar_int2) mode=(--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir "$ROT_DIR") ;;
        *) echo "Unknown run: $run" >&2; exit 1 ;;
    esac
    MODEL=$MODEL DATASET=videomme METHOD=infinipot-v BLOCK_SIZE=$block COMPRESS_FRAMES=$compress MAX_FRAMES=768 \
    EXP_TAG=cmp_$run sbatch --array=0 -J "ipv-cmp-$run" ${DEPENDENCY:+--dependency=$DEPENDENCY} \
        scripts/eval/eval_ovu_slurm.sbatch "${mode[@]}" "${PAPER[@]}"
done
