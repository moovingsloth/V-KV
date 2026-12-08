#!/usr/bin/env bash
# Download Qwen-VL checkpoints into HF_HUB_CACHE (default: ~/.cache/huggingface/hub).
#   bash scripts/setup/download_models.sh [repo id ...]   (default: Qwen2-VL-7B and Qwen2.5-VL-7B Instruct)
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0

models=("$@")
((${#models[@]})) || models=(Qwen/Qwen2-VL-7B-Instruct Qwen/Qwen2.5-VL-7B-Instruct)
for repo in "${models[@]}"; do
    if (source scripts/setup/resolve_model.sh "$repo" 2>/dev/null); then
        echo "[skip] $repo already cached"
        continue
    fi
    echo "[$(date '+%F %T')] download $repo"
    .venv/bin/hf download "$repo" --cache-dir "$HF_HUB_CACHE" \
        --exclude '*.pt' '*.bin' '*.pth' '*.msgpack' '*.h5' '*.onnx*' > /dev/null
done
rm -rf "$HF_XET_CACHE"
