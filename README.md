<div align="center">

# Hybrid KV Cache

**More video context within the same KV memory budget.**

Streaming token eviction + low-bit KV quantization for long-video understanding.

[![Backbone: InfiniPot-V](https://img.shields.io/badge/Backbone-InfiniPot--V-2563eb?style=flat-square)](https://openreview.net/forum?id=hFxOZjHyTg)
![KV precision: FP16 / INT4 / INT2](https://img.shields.io/badge/KV-FP16%20%2F%20INT4%20%2F%20INT2-7c3aed?style=flat-square)
![Model: Qwen2-VL](https://img.shields.io/badge/Model-Qwen2--VL-0f766e?style=flat-square)

[Overview](#overview) · [Method](#method) · [Quick Start](#quick-start) · [Evaluation](#evaluation) · [Acknowledgments](#acknowledgments)

</div>

---

![Hybrid KV compression: fixed-budget token storage and illustrative question–video attention.](images/research-overview.png)

<sub>Ideal KV payload capacity, excluding metadata and FP16-protected context. Attention maps are illustrative.</sub>

## Overview

Long videos produce large KV caches. Eviction bounds memory by discarding tokens, which can remove spatial and temporal context needed by later questions.

We extend **[InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg)** with **4-bit KIVI** and **2-bit OSCAR** quantization. Storing retained past tokens at lower precision lets more video tokens fit within the same KV memory budget. Recent frames, question tokens, and generated tokens remain FP16.

> **Results:** Benchmark results will be added. Accuracy and efficiency gains are not yet reported.

### Our Contributions

- **Hybrid compression:** Combine InfiniPot-V token eviction with low-bit storage of retained KV entries.
- **Mixed precision:** Assign bits per KV head or decoder layer using sensitivity, entropy, or attention distance, with budget-matched random controls.
- **Analysis:** Inspect attention distance, question-to-video attention, and V-norm-weighted contributions. Replay identical retained tokens to isolate quantization effects.
- **Efficiency measurement:** Measure decode latency, peak GPU memory, and throughput alongside accuracy.

## Method

| Component | Approach |
| :--- | :--- |
| Token selection | InfiniPot-V streaming eviction with temporal-axis redundancy (**TaR**) and value-norm ranking (**VaN**) |
| Past KV storage | **4-bit KIVI:** per-channel keys, per-token values · **2-bit OSCAR:** calibrated rotations |
| Protected context | Recent frames, question tokens, and generated tokens stay **FP16** |
| Precision allocation | Uniform bits, per-head `--head_bits`, or per-layer `--layer_bits` |
| Budget comparison | Low-bit runs use FP16-equivalent byte budgets to retain more tokens |

**Model:** Qwen2-VL-7B-Instruct. The backbone also supports Qwen2.5-VL.

## Quick Start

Run from the repository root:

```bash
git submodule update --init --recursive
pip install -r requirements.txt
bash scripts/download_models.sh Qwen/Qwen2-VL-7B-Instruct
python scripts/prepare_data.py --datasets videomme
```

### 1. FP16 Baseline

Run the original InfiniPot-V eviction pipeline:

```bash
# GPU_ID MODEL_SIZE BLOCK_SIZE COMPRESS_FRAMES METHOD DATASET MAX_FRAMES
bash scripts/run_ovu.sh 0 7 32 24 infinipot-v videomme 768
```

### 2. Hybrid Compression · 4-bit KIVI

```bash
python qwen_inference_ovu.py \
  --dataset videomme \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --use_block_processing --compression_method infinipot-v \
  --block_size 32 --compress_frame_num 24 \
  --kv_bits 4 --kv_quantizer kivi --kivi_group_size 32 \
  --output_dir results/ovu --exp_tag int4_kivi
```

<details>
<summary><strong>2-bit OSCAR & mixed precision</strong></summary>

For **2-bit OSCAR**, calibrate rotations with `scripts/oscar_calibrate.py` and replace the KIVI options above with:

```bash
--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <ROT_DIR>
```

For **mixed precision**, generate assignments with `scripts/headmix_assign.py` using `--rule sensitivity`, `entropy`, `longdist`, or `random`, then pass:

```bash
--kv_bits mixed --head_bits <ASSIGNMENT.json> --oscar_rotation_dir <ROT_DIR>
```

Use `--layer_bits <CONFIG.json>` for layer-wise assignments. See [`docs/`](docs/) for calibration, assignment, and reproduction notes.

</details>

## Evaluation

| What | Tools / datasets |
| :--- | :--- |
| Video understanding | **MLVU**, **Video-MME** |
| Quantization-only comparison | `force_keep.py` replays identical retained token indices |
| Latency, peak GPU memory & throughput | `scripts/bench_decode.py` |
| SLURM experiments | `scripts/eval_ovu_slurm.sbatch`, `scripts/submit_*_eval.sh` |
| Unit & regression tests | `python -m pytest -q tests` |

## Repository Map

```text
qwen_inference_ovu.py   Streaming evaluation entry point
quant_kv.py            KV quantizers and integer KV pool
kvcache_utils.py       InfiniPot-V cache compression
force_keep.py          Token-matched replay
scripts/               Calibration, assignments, analysis, and benchmarks
configs/layermix/      Layer-wise precision configurations
data/headmix/          Per-head analysis tables
docs/                  Method and reproduction notes
third_party/OSCAR/     OSCAR submodule
```

## Acknowledgments

- **[InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg):** Backbone from the authors’ research re-implementation. Streaming, block-wise vision encoding, and TaR/VaN token selection are inherited; the original commits are preserved in this repository’s history.
- **KIVI:** Asymmetric KV quantization with per-channel keys and per-token values.
- **[OSCAR](https://github.com/FutureMLS-Lab/OSCAR):** Rotation-based low-bit KV quantization, included as a submodule.
