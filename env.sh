# Source from anywhere: keeps packages, caches, and temp files under V_KV_DATA_ROOT (or ~/.cache/v-kv).
#   source env.sh
ROOT="${V_KV_DATA_ROOT:-${INFINIPOT_DATA_ROOT:-$HOME/.cache/v-kv}}"
export INFINIPOT_ROOT="${INFINIPOT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# Benchmarks re-laid out for vkv/dataset_utils.py by scripts/setup/prepare_data.py (videos are symlinks).
export INFINIPOT_DATA="${INFINIPOT_DATA:-$INFINIPOT_ROOT/datasets}"

export UV_CACHE_DIR=$ROOT/cache/uv
export UV_PYTHON_INSTALL_DIR=$ROOT/cache/uv-python
export UV_PYTHON_PREFERENCE=only-managed
export UV_LINK_MODE=copy
export PIP_CACHE_DIR=$ROOT/cache/pip
export XDG_CACHE_HOME=$ROOT/cache
export XDG_CONFIG_HOME=$ROOT/config
export XDG_DATA_HOME=$ROOT/cache/xdg-data

# Qwen2.5-VL-7B lives in datasets/hub; scripts/setup/resolve_model.sh points HF_HUB_CACHE at the cache holding a model.
export HF_HOME=$ROOT/datasets/.cache/huggingface
export HF_HUB_CACHE="${HF_HUB_CACHE:-$ROOT/datasets/hub}"
export HUGGINGFACE_HUB_CACHE=$HF_HUB_CACHE
export TRANSFORMERS_CACHE=$HF_HUB_CACHE
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_XET_CACHE=$ROOT/cache/hf-xet-infinipot
export HF_HUB_DISABLE_TELEMETRY=1

export TORCH_HOME=$ROOT/cache/torch
export TRITON_CACHE_DIR=$ROOT/cache/triton
export MPLCONFIGDIR=$ROOT/cache/matplotlib
export WANDB_DIR=$ROOT/cache/wandb
export WANDB_MODE=disabled
export TMPDIR="${TMPDIR_OVERRIDE:-$ROOT/cache/tmp}"

export PATH=$INFINIPOT_ROOT/.venv/bin:$ROOT/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
    "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$WANDB_DIR" "$TMPDIR"
