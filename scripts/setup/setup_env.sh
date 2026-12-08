#!/usr/bin/env bash
# Build .venv for RTX 3090 (sm_86) nodes: Python 3.11, torch 2.6 + CUDA 12.4, flash-attn 2.7.4.post1 prebuilt wheel.
# Run on the login node from the repository root:  bash scripts/setup/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh

TORCH_INDEX=https://download.pytorch.org/whl/cu124
FLASH_ATTN_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

[[ -x .venv/bin/python ]] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" torch==2.6.0 torchvision==0.21.0
uv pip install --python .venv/bin/python -r requirements.txt accelerate pandas pyarrow \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
    --override <(echo "flash_attn @ $FLASH_ATTN_WHEEL")
uv pip freeze --python .venv/bin/python > requirements.lock.txt

# The login node has no GPU: this only checks that the CUDA extension links against this torch.
.venv/bin/python - <<'EOF'
import torch, transformers, flash_attn, flash_attn_2_cuda, decord, qwen_vl_utils
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__, "flash_attn", flash_attn.__version__)
EOF
