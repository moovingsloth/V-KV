#!/usr/bin/env bash
# Decode speed smoke check: rerun the first 20 questions of results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_pool
# (Video-MME dev subset, INT4 KIVI g64, 3k budget, adaptive pooling) with exactly its settings into a new run directory,
# then compare the predicted answers with the reference partial.jsonl (scripts/analysis/compare_preds.py --n 20) and print the
# new decode speed fields. Needs one GPU: run it on a GPU node / inside a 1-GPU allocation; it submits nothing.
#
#   bash scripts/eval/smoke_decode_tps.sh
#   PYTHON_BIN=... REF_DIR=... EXP_TAG=... N=20 bash scripts/eval/smoke_decode_tps.sh
#
# Exit code: compare_preds.py's (1 if any predicted_answer differs, an id is in one file only or fewer than N
# questions were compared), or non-zero if the run fails.
#
# Where the settings come from (reference = ../kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/
# dev_int4_kivi_g64_3k_pool, Slurm job 114763, finished 2026-10-19):
# - Code: results.json experiment_config git_commit 0923788 (git_dirty false), the base of this branch; this run adds
#   only the decode speed logging and --max_samples.
# - Launcher: scripts/eval/submit_dev_queue.sh -> scripts/eval/eval_ovu_slurm.sbatch (both identical in kivi-layer-stats and
#   here). EXP_TAG dev_int4_kivi_g64_3k_pool = run int4_kivi_g64_3k + TAG_SUFFIX _pool. The sbatch fixed args below
#   (--dataset ... --load_dumped --num_shards --shard_index) are copied from its srun line, in its order.
# - Run int4_kivi_g64_3k (submit_dev_queue.sh): BLOCK_SIZE 23, COMPRESS_FRAMES 17, METHOD infinipot-v, MAX_FRAMES 768,
#   OUTPUT_DIR results/ovu, MODEL Qwen/Qwen2-VL-7B-Instruct; --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64;
#   PAPER args --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125;
#   --video_list = submit_dev_queue.sh's default DEV_LIST (the .out log prints the same path). All match
#   experiment_config (block_size, compress_frame_num, compression_method, max_frames, kv_bits, kv_quantizer,
#   kivi_group_size 64, kivi_residual 128 = default, recent_fp16_frames 2 = default int(0.125 x 23), tar_ratio,
#   query_ratio, video_max_pixels, video_total_pixels, load_dumped, low_mem_prefill true = auto with kv_bits 4,
#   tar / van on, uniform_select false, no equal_bytes).
# - --adaptive_pooling: experiment_config adaptive_pooling true (selection tar+van+pool), the only arg beyond the run's;
#   assumed passed as EXTRA_ARGS (appended last).
# - Shards: logs/slurm-114763_0.out "shards 0..0 of 1" -> --num_shards 1 --shard_index 0 (NTASKS=1, one GPU).
# - MODEL_PATH: scripts/setup/resolve_model.sh, as the sbatch; the reference resolved it to
#   /data/dlehddnjs245/datasets/InfiniPot-V/models/Qwen2-VL-7B-Instruct (experiment_config, .out log).
# - Data: dataset_utils default INFINIPOT_DATA (env.sh) videomme; partial.jsonl video_path matches. Dumped inputs
#   (--load_dumped) are read from videomme/video_sampled_qwen_768_maxpx0_totpx19267584.
# - PYTHON_BIN: the dev-queue venv; the reference's worker .err log shows its transformers under
#   InfiniPot-V-wt/dev-queue/.venv (transformers 4.57.3, torch 2.6.0+cu124, flash_attn 2.7.4.post1, installed 09-30).
# - Environment as the sbatch: env.sh, HF offline, PYTHONUNBUFFERED=1, OMP_NUM_THREADS=8 (--cpus-per-task=8),
#   TOKENIZERS_PARALLELISM=false, TMPDIR under /data/dlehddnjs245/tmp, one GPU (--gpu-bind=single:1).
# - Seed: vkv/qwen_inference_ovu.py has no seed or sampling (greedy decoding); "seed0" names the dev subset list only.
# - First 20 questions: --max_samples 20 keeps the first 20 after --video_list (dataset order). The reference ran in
#   dataset order without resuming (no "Resuming" line in its .out), so these are its first 20 partial.jsonl rows
#   (checked on CPU: its 540 question_ids equal the filtered dataset order).
# Not confirmed:
# - The literal submit command (EXTRA_ARGS="--adaptive_pooling" TAG_SUFFIX=_pool NTASKS=1) was not found in any log;
#   it is reconstructed from experiment_config, the tag and the shard count above.
# - --attn_q_chunk / --attn_k_tile / --dump_positions / --no_compress_timer are not in experiment_config: defaults
#   assumed (1024 / 4096 / 0 / timer on; compress_time_s is in its rows and it has no positions/ directory).
# - Hardware: the reference ran on aurora-g3 (RTX 3090). Another GPU, or GPU kernel nondeterminism, can flip a close
#   answer even with identical settings.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)  # not ROOT: env.sh sets ROOT=/data/dlehddnjs245
die() { echo "smoke_decode_tps: $*" >&2; exit 1; }
# Reject an unsupported checkout before env.sh creates any cluster cache directories.
[[ "$REPO_DIR" == /data/dlehddnjs245/* ]] || die "path outside /data/dlehddnjs245: $REPO_DIR"
cd "$REPO_DIR"
source env.sh

PYTHON_BIN=${PYTHON_BIN:-/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python}
REF_DIR=${REF_DIR:-/data/dlehddnjs245/projects/InfiniPot-V-wt/kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_pool}
DEV_LIST=/data/dlehddnjs245/projects/InfiniPot-V/results/dev_subset/videomme_dev20_seed0.txt
N=${N:-20}
OUTPUT_DIR=results/ovu
EXP_TAG=${EXP_TAG:-smoke_decode_tps_dev_int4_kivi_g64_3k_pool_$(date +%Y%m%d_%H%M%S)}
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

source scripts/setup/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/smoke-decode-tps-$$
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

mkdir -p "$RUN_DIR/logs"
echo "commit $(git log --oneline -1)  MODEL_PATH=$MODEL_PATH  run dir: $RUN_DIR  reference: $REF_DIR"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

"$PYTHON_BIN" -m vkv.qwen_inference_ovu \
    --dataset videomme --output_dir "$OUTPUT_DIR" --exp_tag "$EXP_TAG" \
    --model_path "$MODEL_PATH" --use_block_processing --block_size 23 \
    --compress_frame_num 17 --compression_method infinipot-v \
    --max_frames_num 768 --load_dumped \
    --num_shards 1 --shard_index 0 \
    --kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 \
    --video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 \
    --video_list "$DEV_LIST" --adaptive_pooling \
    --max_samples "$N" 2>&1 | tee "$RUN_DIR/logs/smoke.log"

"$PYTHON_BIN" - "$RUN_DIR/efficiency.json" <<'EOF'
import json, sys
eff = json.load(open(sys.argv[1]))["overall"]
print({k: v for k, v in eff.items() if k.startswith("decode")})
EOF
"$PYTHON_BIN" scripts/analysis/compare_preds.py --new "$RUN_DIR/partial.jsonl" --ref "$REF_DIR/partial.jsonl" --n "$N"
