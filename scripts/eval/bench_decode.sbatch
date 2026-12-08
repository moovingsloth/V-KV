#!/usr/bin/env bash
#SBATCH -J ipv-bench-decode
#SBATCH -p batch_ugrad
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH -t 05:00:00
#SBATCH -o logs/slurm-%j.out
#
# Decode throughput of FP16 / INT4 KIVI g64 / INT2 OSCAR at the 3k and 12k budgets on one GPU (scripts/eval/bench_decode.py:
# 10 dev-list videos, first one warmup, 256 tokens with EOS masked). Results: results/bench_decode/<BENCH_TAG>.
# Submit from the repository root:
#   sbatch scripts/eval/bench_decode.sbatch [extra bench_decode.py args]
# Environment: PYTHON_BIN (default .venv/bin/python), BENCH_TAG (default <short commit>_<job id>), DEV_LIST, ROT_DIR.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch}"
[[ -f scripts/eval/bench_decode.py ]] || { echo "Submit from the InfiniPot-V repository root." >&2; exit 1; }
source env.sh
export PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }

source scripts/setup/resolve_model.sh Qwen/Qwen2-VL-7B-Instruct
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR=/data/dlehddnjs245/tmp/slurm-${SLURM_JOB_ID:?}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false

BENCH_TAG="${BENCH_TAG:-$(git rev-parse --short HEAD)_${SLURM_JOB_ID}}"
echo "Job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse HEAD), tag $BENCH_TAG"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true

args=(--model_path "$MODEL_PATH" --out_dir "results/bench_decode/$BENCH_TAG")
[[ -n "${DEV_LIST:-}" ]] && args+=(--video_list "$DEV_LIST")
[[ -n "${ROT_DIR:-}" ]] && args+=(--rot_dir "$ROT_DIR")
"$PYTHON_BIN" scripts/eval/bench_decode.py "${args[@]}" "$@"
