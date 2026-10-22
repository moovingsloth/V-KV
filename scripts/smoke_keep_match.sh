#!/usr/bin/env bash
# Keep-count smoke: first 20 dev questions, INT4 KIVI g64 3K + adaptive pooling, counts matched to rep2 (pool OFF).
# Settings/environment copied from smoke_decode_tps.sh (job 114763); the matching reference is job 114003.
# Run only on seraph, from /data/dlehddnjs245/projects/InfiniPot-V-wt/keep-match; one GPU. Submits nothing.
#   bash scripts/smoke_keep_match.sh
#   PYTHON_BIN=... REF_DIR=... EXP_TAG=... N=20 bash scripts/smoke_keep_match.sh
# The checker requires exact layer counts, FP16/retained counts, budget validity and at least N reference ids.
#
# Main dev540 run, 4 shards (DOCUMENTATION ONLY; not executed by this script):
#   EXTRA_ARGS="--adaptive_pooling --match_keep_from ../kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_rep2/partial.jsonl" TAG_SUFFIX=_pool_keepmatch NTASKS=4 bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
# Validate merged main output with scripts/check_keep_match.py --n 540 using the same --ref.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # not ROOT: env.sh sets ROOT=/data/dlehddnjs245
cd "$REPO_DIR"
source env.sh
die() { echo "smoke_keep_match: $*" >&2; exit 1; }

PYTHON_BIN=${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python}
REF_DIR=${REF_DIR:-../kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_rep2}
DEV_LIST=/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt
N=${N:-20}
OUTPUT_DIR=results/ovu
EXP_TAG=${EXP_TAG:-smoke_keep_match_dev_int4_kivi_g64_3k_pool_$(date +%Y%m%d_%H%M%S)}
RUN_DIR=$OUTPUT_DIR/Qwen2-VL-7B-Instruct/$EXP_TAG

for p in "$REPO_DIR" "$(realpath -m "$PYTHON_BIN")" "$(realpath -m "$REF_DIR")" "$DEV_LIST" "$TMPDIR"; do
    [[ "$p" == /data/dlehddnjs245/* ]] || die "path outside /data/dlehddnjs245: $p"
done
[[ -x "$PYTHON_BIN" ]] || die "Python not found: $PYTHON_BIN"
[[ -f "$REF_DIR/partial.jsonl" ]] || die "reference partial.jsonl not found in $REF_DIR"
[[ -f "$DEV_LIST" ]] || die "video list not found: $DEV_LIST"
[[ ! -e "$RUN_DIR" ]] || die "$RUN_DIR exists; it would resume from its partial.jsonl. Pick another EXP_TAG"
# One GPU like the reference (device_map=auto would split the model over several)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || die "use one GPU (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"

source scripts/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/smoke-keep-match-$$
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

mkdir -p "$RUN_DIR/logs"
echo "commit $(git log --oneline -1)  MODEL_PATH=$MODEL_PATH  run dir: $RUN_DIR  reference: $REF_DIR"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

"$PYTHON_BIN" qwen_inference_ovu.py \
    --dataset videomme --output_dir "$OUTPUT_DIR" --exp_tag "$EXP_TAG" \
    --model_path "$MODEL_PATH" --use_block_processing --block_size 23 \
    --compress_frame_num 17 --compression_method infinipot-v \
    --max_frames_num 768 --load_dumped \
    --num_shards 1 --shard_index 0 \
    --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 \
    --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 \
    --video_list "$DEV_LIST" --adaptive_pooling --match_keep_from "$REF_DIR/partial.jsonl" \
    --max_samples "$N" 2>&1 | tee "$RUN_DIR/logs/smoke.log"

"$PYTHON_BIN" - "$RUN_DIR/efficiency.json" <<'EOF'
import json, sys
eff = json.load(open(sys.argv[1]))["overall"]
print({k: v for k, v in eff.items() if k.startswith("decode")})
EOF
"$PYTHON_BIN" scripts/check_keep_match.py --new "$RUN_DIR/partial.jsonl" --ref "$REF_DIR/partial.jsonl" --n "$N"
