# Source after env.sh / scripts/aurora_env.sh: toolchain for the fused KV kernel (fused_kv.py, JIT build).
# Everything the build writes stays under /data/dlehddnjs245; CUDA 12.3's nvcc is the system toolkit (read only).
ROOT=/data/dlehddnjs245
export PYTHON_BIN=${PYTHON_BIN:-$ROOT/projects/InfiniPot-V/.claude/worktrees/rtx3090-environment-setup-f63390/.venv/bin/python}
export CUDA_HOME=/usr/local/cuda-12.3
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=${FUSED_EXT_DIR:-$ROOT/cache/kivi-build/ext}
# setuptools and ninja for torch.utils.cpp_extension, without touching the venv
export PYTHONPATH=$ROOT/cache/kivi-build/pylib${PYTHONPATH:+:$PYTHONPATH}
export PATH=$ROOT/cache/kivi-build/pylib/bin:$CUDA_HOME/bin:$PATH
export TMPDIR=${TMPDIR:-$ROOT/cache/tmp}
case "$TMPDIR" in $ROOT/*) ;; *) export TMPDIR=$ROOT/cache/tmp ;; esac
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TMPDIR"
