<div align="center">

# Hybrid KV Cache Compression for Long-Video QA

**More spatiotemporal context within the same KV memory budget.**

Streaming query-agnostic token eviction + low-bit KV quantization for memory-constrained long-video understanding.

[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](#)
[![CPU Tests](https://github.com/moovingsloth/V-KV/actions/workflows/tests.yml/badge.svg)](https://github.com/moovingsloth/V-KV/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Model](https://img.shields.io/badge/HuggingFace-Qwen2--VL--7B-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

[Key Findings](#key-findings) · [Results](#results) · [Method](#method) · [Quick Start](#quick-start) · [Repo Map](#repository-map)

</div>

---

![Streaming hybrid KV cache compression pipeline: block-wise prefill, query-agnostic eviction, and 4-bit KIVI / 2-bit OSCAR quantization under a fixed byte budget.](images/Pipeline.png)

<sub>**Overview:** System tokens and recent frames remain FP16, while evicted-survivor history tokens are stored in 4-bit (KIVI) or 2-bit (OSCAR) under a fixed KV byte cap.</sub>

---

## Key Findings

**Core Thesis:** Under a strict KV byte budget, storing retained visual history at lower precision trades negligible quantization noise for **substantially higher spatiotemporal token coverage**—recovering near-Full-KV accuracy before future questions are known.

- **4-bit KIVI closes the gap to Full KV:** Under a 3K equal-byte budget on `Qwen2-VL-7B-Instruct`, **+ KIVI (4-bit)** outperforms FP16 eviction by **+2.04%p** on Video-MME (`63.04%`) and **+1.73%p** on MLVU (`65.70%`), within **0.37%p / 0.34%p** of Full KV while using less KV memory (`211.9` vs. `223.8 MiB`; **-90%** vs. `2,084.8 MiB` Full KV).
- **Why it works (Coverage > Bit Precision at 4-bit):** Stage-wise error and token-matched analyses confirm 4-bit quantization is nearly lossless ([`docs/quant_error_stages.md`](docs/quant_error_stages.md), [`docs/int4_vs_fp16_eviction.md`](docs/int4_vs_fp16_eviction.md)), proving the accuracy gain comes from **retaining more spatiotemporal tokens** in the same memory cap.
- **2-bit Precision–Coverage Trade-off:** **+ OSCAR (2-bit)** (with per-channel key centering for Qwen2-VL's `k_proj` bias; [`docs/oscar_int2.md`](docs/oscar_int2.md)) leads on Short videos (`74.33%`) and beats FP16 eviction overall (`+1.15%p` Video-MME), but degrades on Long videos (`51.33%` vs. `53.78%` for 4-bit) as quantization noise accumulates—motivating adaptive mixed precision.
- **Selection + Pooling Synergy:** Combining adaptive pooling with Temporal Redundancy (**TaR**) and Value Norm (**VaN**) achieves the strongest 4-bit accuracy (`62.04%`, **+2.41%p** over FP16 eviction on the 540-question ablation).

---

## Results

![Accuracy and ablation summary on Video-MME and MLVU under a 3K equal KV byte budget.](images/results_summary.png)

Evaluated on **Qwen2-VL-7B-Instruct** across **Video-MME** (2,700 questions) and **MLVU dev** (2,174 questions) on RTX 3090 GPUs under a **3K equal KV memory budget**.

### Main Benchmarks & Memory

| Method | Short | Medium | Long | **Video-MME Avg.** | **MLVU Avg.** | KV Memory *(540-Q)* | Peak GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full KV (FP16, ref.) | 74.78 | 62.11 | 53.33 | 63.41 | 66.04 | 2,084.8 MiB | — |
| KV Eviction (FP16) | 73.00 | 57.89 | 52.11 | 61.00 | 63.97 | 223.8 MiB | 18.88 GiB |
| **+ KIVI (4-bit)** | 73.78 | **61.56** | **53.78** | **63.04** *(+2.04)* | **65.70** *(+1.73)* | **211.9 MiB** | **18.67 GiB** |
| **+ OSCAR (2-bit)** | **74.33** | 60.78 | 51.33 | 62.15 *(+1.15)* | 64.41 *(+0.44)* | **191.2 MiB** | **18.67 GiB** |

<details>
<summary><strong>Component Ablation (KIVI 4-bit, Video-MME 540-Question Subset, 3K Budget)</strong></summary>

| Adaptive Pooling | Selection Criteria | Short | Medium | Long | Avg. | Δ vs. FP16 Eviction |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Off | KV Eviction (FP16) | 73.86 | 55.56 | 51.32 | 59.26 | — |
| Off | Uniform Compression | 73.20 | 54.04 | 48.15 | 57.41 | −1.85 |
| Off | Value Norm Only | 74.51 | 56.06 | 48.68 | 58.70 | −0.56 |
| Off | Temporal Redundancy Only | **77.12** | 56.06 | 50.26 | 60.00 | +0.74 |
| Off | Redundancy + Value Norm | 74.51 | 58.08 | 49.21 | 59.63 | +0.37 |
| On | KV Eviction (FP16) | 75.16 | 55.56 | 51.32 | 59.63 | — |
| **On** | **Redundancy + Value Norm** | **77.12** | **59.09** | **52.91** | **62.04** | **+2.41** |

</details>

> **Extended Studies:** [`docs/`](docs/) documents follow-up investigations on 6K/12K budgets, per-layer/per-head mixed precision (`--layer_bits`, `--head_bits`, `--layer_bits_adaptive`), token-matched replay (`vkv/force_keep.py`), ablation notes ([`docs/ablation_notes.md`](docs/ablation_notes.md)), and stage-wise quantization error analysis.

---

## Method

| Component | Design | Role |
| :--- | :--- | :--- |
| **Protected FP16 Context** | System tokens, recent frames, question & generated tokens | Preserves local context and query anchors without quantization |
| **Stage 1: Eviction** | [InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg): Adaptive Pooling → **TaR** (cosine similarity) → **VaN** ($\|v_i\|_2$) | Discards redundant frames/patches during block-wise prefill |
| **Stage 2: Quantization** | **4-bit KIVI** (per-channel K, per-token V) · **2-bit OSCAR** (calibrated rotations + key centering) | Compresses retained history tokens to fit more tokens per byte |
| **Equal-Byte Cap ($B$)** | $n^* = \max \{n \mid M_q(n) \le B\}$ ($B = 2{,}775 \cdot \beta_{\text{FP16}}$ at 3K) | Accounts for codes + scale/zero metadata for fair comparison |

<details>
<summary><strong>Implementation Notes: KIVI vs. OSCAR</strong></summary>

- **4-bit KIVI:** Asymmetric group-wise min-max quantization (`kivi_group_size=32`) with recent tokens buffered in FP16 before group quantization.
- **2-bit OSCAR:** Applies offline spectral covariance-aware rotations ($R_K = U_Q H \Pi$, $R_V = U_A H \Pi$) derived from query covariance $C_Q$ and attention-weighted value covariance $C_A$, quantizing to 2-bit in rotated space ($\hat{K} = \text{Quant}_2(K R_K) R_K^T$). On Qwen2-VL, per-channel key centering is enabled by default to absorb `k_proj` bias ([`docs/oscar_int2.md`](docs/oscar_int2.md)).

</details>

---

## Quick Start

```bash
git submodule update --init --recursive
pip install -r requirements.txt
pip install -e . --no-deps
bash scripts/setup/download_models.sh Qwen/Qwen2-VL-7B-Instruct
python scripts/setup/prepare_data.py --datasets videomme
```

**FP16 Eviction Baseline (InfiniPot-V)** vs. **Hybrid 4-bit KIVI (Recommended):**

```bash
# 1. FP16 Baseline (GPU_ID MODEL_SIZE BLOCK_SIZE COMPRESS_FRAMES METHOD DATASET MAX_FRAMES)
bash scripts/eval/run_ovu.sh 0 7 23 17 infinipot-v videomme 768

# 2. Hybrid Compression (4-bit KIVI, 3K budget)
python -m vkv.qwen_inference_ovu \
  --dataset videomme \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --use_block_processing --compression_method infinipot-v \
  --adaptive_pooling --block_size 23 --compress_frame_num 17 \
  --kv_bits 4 --kv_quantizer kivi --kivi_group_size 32 \
  --output_dir results/ovu --exp_tag int4_kivi_3k
```

<details>
<summary><strong>2-bit OSCAR & Mixed-Precision Commands</strong></summary>

For **2-bit OSCAR**, calibrate offline rotation matrices with `scripts/calibration/oscar_calibrate.py`:

```bash
python -m vkv.qwen_inference_ovu \
  --dataset videomme \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --use_block_processing --compression_method infinipot-v \
  --adaptive_pooling --block_size 23 --compress_frame_num 17 \
  --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <ROT_DIR> \
  --output_dir results/ovu --exp_tag int2_oscar_3k
```

For **mixed precision**, generate assignments via `scripts/calibration/headmix_assign.py` or pass `--head_bits`, `--layer_bits`, or `--layer_bits_adaptive`:

```bash
--kv_bits mixed --head_bits <ASSIGNMENT.json> --oscar_rotation_dir <ROT_DIR>
```

See [`docs/`](docs/) for reproduction notes, decode benchmarks (`scripts/eval/bench_decode.py`), and CPU unit tests (`python -m pytest -q tests`).

</details>

---

## Limitations

- **2-bit Accumulation on Long Contexts:** Uniform 2-bit quantization loses accuracy on very long videos, motivating adaptive mixed precision (`4-bit` core + `2-bit` extra tokens).
- **PyTorch Emulation Overhead:** Quantization/dequantization currently uses PyTorch ops rather than fused GPU kernels (limiting peak GPU reduction from `18.88 GiB` to `18.67 GiB`), and 2-bit OSCAR requires offline calibration.
- **Model Scope:** Main paper benchmarks evaluate `Qwen2-VL-7B-Instruct` under a 3K budget; generalization across MLLMs and adaptive bit allocation remain active extensions.

---

## Repository Map

```text
vkv/                        Core Python package
├── qwen_inference_ovu.py   Streaming inference & evaluation entry point (-m vkv.qwen_inference_ovu)
├── quant_kv.py             KIVI (INT4), OSCAR (INT2), min-max quantizers & integer KV pool
├── kvcache_utils.py        InfiniPot-V streaming eviction (TaR, VaN, adaptive pooling)
├── adaptive_bits.py        Adaptive per-video layer bit allocation
├── attn_sparsity.py        Per-decode-step attention sparsity recording
├── force_keep.py           Token-matched replay for isolating quantization effects
└── dataset_utils.py        Video-MME / MLVU dataset loading & answer extraction
scripts/
├── setup/                  Environment, model download & dataset preparation
├── eval/                   Evaluation runners, Slurm launchers & decode benchmarks
├── calibration/            OSCAR rotation calibration & mixed-precision assignment
├── analysis/               Error, attention, coverage & significance diagnostics
└── plotting/               Paper and analysis figure generation
configs/                    Layer-wise & matched head-wise precision configs
data/                       Reference attention-distance metadata tables
docs/                       Ablation notes, reproduction guides, analysis & figures
tests/                      Unit/regression tests & frozen reference baselines (reference/)
third_party/OSCAR/          OSCAR submodule
```

## Acknowledgments

- **[InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg)** ([arXiv:2506.15745](https://arxiv.org/abs/2506.15745)): Streaming block-wise vision encoding and TaR/VaN eviction backbone.
- **KIVI:** Asymmetric KV quantization with per-channel keys and per-token values.
- **[OSCAR](https://github.com/FutureMLS-Lab/OSCAR)** ([arXiv:2605.17757](https://arxiv.org/abs/2605.17757)): Offline spectral covariance-aware rotation for 2-bit KV quantization.
