#!/usr/bin/env bash
# Quantization-only conditions A and B (docs/quantonly_ab.md), on top of the equal-token quantization-only runs of
# scripts/eval/submit_quantonly_eval.sh (same replay of the FP16 job 121800, question KV FP16, reason answers with
# --min_new_tokens 128 / --max_new_tokens 512, Video-MME long 6 + short 4 shards, one GPU per shard, 8 h):
#   tok-all2-sys0fp16    A: uniform INT2 OSCAR, only the first system token (position 0) K / V FP16
#   tok-all2-v4l14to27   B: uniform INT2 OSCAR keys, values of layers 14-27 KIVI INT4 g64
# 2 conditions x 10 shards = 20 single-GPU jobs. The baselines (tok-all4, tok-all2 of c86fd3a) are not rerun.
# Every variable of submit_quantonly_eval.sh applies (DRY_RUN, TEST_ONLY, SMOKE, SHARDS_SUBSET, MAX_JOBS, NICE ...);
# this wrapper only changes the defaults of WT, CONDS and OUTPUT_DIR. Run on the seraph login node:
#
#   cd /data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly-ab
#   EXPECTED_SHA=$(git rev-parse --short HEAD) DRY_RUN=1 bash scripts/eval/submit_quantonly_ab.sh     20 commands
#   EXPECTED_SHA=$(git rev-parse --short HEAD) TEST_ONLY=1 bash scripts/eval/submit_quantonly_ab.sh   sbatch --test-only
#   EXPECTED_SHA=$(git rev-parse --short HEAD) SMOKE=1 CONDS=tok-all2-v4l14to27 SPLITS=long \
#       bash scripts/eval/submit_quantonly_ab.sh                                                     smoke: 1 job, 2 questions
#   EXPECTED_SHA=$(git rev-parse --short HEAD) bash scripts/eval/submit_quantonly_ab.sh               submits the 20 jobs
set -euo pipefail
export WT="${WT:-/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly-ab}"
export CONDS="${CONDS:-tok-all2-sys0fp16 tok-all2-v4l14to27}"
export OUTPUT_DIR="${OUTPUT_DIR:-$WT/results/quantonly_ab_20261118}"
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_quantonly_eval.sh"
