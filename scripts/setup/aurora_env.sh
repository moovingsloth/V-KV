# Source from the repository root inside a Slurm job:  source scripts/setup/aurora_env.sh
# Keeps the interpreter, caches, temp files and inputs under /data/dlehddnjs245 and runs Hugging Face offline
# (compute nodes cannot read /home and must not download).
ROOT=/data/dlehddnjs245

export XDG_CACHE_HOME=$ROOT/cache XDG_CONFIG_HOME=$ROOT/config XDG_DATA_HOME=$ROOT/cache/xdg-data
export PIP_CACHE_DIR=$ROOT/cache/pip UV_CACHE_DIR=$ROOT/cache/uv
export HF_HOME=$ROOT/datasets/.cache/huggingface HF_DATASETS_CACHE=$ROOT/datasets/.cache/huggingface/datasets
export HF_HUB_CACHE=$ROOT/datasets/hub HUGGINGFACE_HUB_CACHE=$ROOT/datasets/hub TRANSFORMERS_CACHE=$ROOT/datasets/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME=$ROOT/cache/torch TRITON_CACHE_DIR=$ROOT/cache/triton MPLCONFIGDIR=$ROOT/cache/matplotlib
export WANDB_DIR=$ROOT/cache/wandb WANDB_MODE=disabled
export TMPDIR=$ROOT/tmp/slurm-${SLURM_JOB_ID:-local-$$}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# torch 2.6 + cu124, flash-attn 2.7.4.post1, transformers 4.57.3 (built in the environment-setup worktree)
export PYTHON_BIN=${PYTHON_BIN:-$ROOT/projects/InfiniPot-V/.claude/worktrees/rtx3090-environment-setup-f63390/.venv/bin/python}
export MODEL_PATH=${MODEL_PATH:-$ROOT/datasets/InfiniPot-V/models/Qwen2.5-VL-7B-Instruct}
export VIDEOMME_PATH=${VIDEOMME_PATH:-$ROOT/datasets/InfiniPot-V/videomme}

for _path in "$PYTHON_BIN" "$MODEL_PATH" "$VIDEOMME_PATH" "$PWD"; do
    _real=$(readlink -f "$_path")
    if [[ ! -e "$_real" || "$_real" != "$ROOT"/* ]]; then
        echo "Missing or outside $ROOT: $_path -> $_real" >&2
        exit 1
    fi
done
unset _path _real
mkdir -p "$TMPDIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$HF_DATASETS_CACHE"
trap 'rm -rf "$TMPDIR"' EXIT
