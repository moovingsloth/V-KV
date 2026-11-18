# Repository Guidelines

## Project Structure & Module Organization

InfiniPot-V is a Python research implementation of memory-constrained KV-cache compression for Qwen video-language models.

- `qwen_inference_ovu.py`: inference CLI and block-wise video evaluation.
- `kvcache_utils.py`, `quant_kv.py`: token selection, FP16 eviction, INT4/INT2 storage, and OSCAR quantization.
- `dataset_utils.py`: benchmark loading and answer extraction.
- `scripts/`: environment setup, evaluation, Slurm jobs, analysis, and plotting.
- `tests/`: unit and synthetic integration tests; `sample/`: example video and annotations.
- `docs/`, `images/`: experiment reports and figures; `legacy/`: historical implementation.
- `third_party/OSCAR/`: Git submodule used for rotation calibration.

## Build, Test, and Development Commands

Run commands from the repository root. There is no separate application build.

- `git submodule update --init third_party/OSCAR`: fetch the calibration dependency required by OSCAR tests; nested submodules are unnecessary.
- `bash scripts/setup_env.sh`: use `uv` to create the Python 3.11 `.venv`, install PyTorch 2.6/CUDA 12.4 and FlashAttention, and regenerate `requirements.lock.txt`. Review lockfile changes.
- `source env.sh`: configure the local interpreter, dataset paths, caches, and temporary storage.
- `.venv/bin/python -m unittest discover -s tests -v`: run the test suite.
- `bash scripts/run_sample.sh 0`: run sample inference on GPU 0 with Qwen2.5-VL-7B.
- `bash scripts/run_ovu.sh 0 7 32 24 infinipot-v mlvu 768`: evaluate MLVU using prepared data and preprocessing dumps.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` functions/modules, `PascalCase` classes, and `UPPER_CASE` constants. Follow surrounding code; no formatter or linter is configured. Add type hints and concise docstrings for nontrivial helpers. Document tensor shapes, dtypes, byte accounting, and token ordering when modifying cache operations. Preserve default FP16 behavior when extending quantization.

## Testing Guidelines

Use `unittest.TestCase`, `tests/test_*.py`, and `test_*` methods. Prefer seeded synthetic tensors and tiny randomly initialized models. Cover numerical accuracy, byte budgets, selection invariants, and invalid configurations. CPU tests are supported; FlashAttention checks require CUDA. No coverage threshold is configured. For inference changes, also report a GPU smoke run when available.

## Commit & Pull Request Guidelines

History uses descriptive imperative subjects such as “Add OSCAR INT2 KV quantization”; no mandatory prefix is evident. Keep commits focused. PRs should explain behavior changes, link relevant issues, list validation commands/results, and identify model, dataset, compression settings, accuracy, and memory effects for experiment changes. Include figure previews when changing plots.

## Environment & Outputs

On aurora, keep dependencies, models, data, caches, and temporary files under `/data/dlehddnjs245`; compute nodes run offline. Check `env.sh` and `scripts/aurora_env.sh` before execution. Keep generated `results/`, `logs/`, `.tmp/`, and `.venv/` untracked.
