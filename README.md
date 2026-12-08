<div align="center">

# Hybrid KV Cache Compression for Long-Video QA

**More spatiotemporal context within the same KV memory budget.**

Streaming query-agnostic token eviction + low-bit KV quantization for memory-constrained long-video understanding.

*Dongwon Lee, MyeongAh Cho† — Department of Software Convergence, Kyung Hee University (KSC 2026)*

[![Backbone: InfiniPot-V](https://img.shields.io/badge/Backbone-InfiniPot--V-2563eb?style=flat-square)](https://openreview.net/forum?id=hFxOZjHyTg)
![KV Precision: FP16 / INT4 / INT2](https://img.shields.io/badge/KV-FP16%20%2F%20INT4%20%2F%20INT2-7c3aed?style=flat-square)
![Model: Qwen2-VL-7B](https://img.shields.io/badge/Model-Qwen2--VL--7B-0f766e?style=flat-square)
![Benchmarks: Video-MME · MLVU](https://img.shields.io/badge/Benchmarks-Video--MME%20%C2%B7%20MLVU-b45309?style=flat-square)

[Problem Definition](#problem-definition) · [Main Contributions](#main-contributions) · [Method](#method) · [Observations & Results](#observations--results) · [Quick Start](#quick-start) · [Repository Map](#repository-map)

</div>

---

![Streaming hybrid KV cache compression pipeline: block-wise prefill, query-agnostic eviction, and 4-bit KIVI / 2-bit OSCAR quantization under a fixed byte budget.](images/Pipeline.png)

<sub>Streaming hybrid KV compression pipeline. System tokens and recent frames remain FP16, while retained history tokens are stored in 4-bit (KIVI) or 2-bit (OSCAR) under a fixed KV byte budget.</sub>

---

## Problem Definition

In streaming video environments (smart glasses, mobile devices, robots), Multimodal LLMs (MLLMs) must continuously process incoming video frames and retain past scene context before future questions are known. As video length grows, the KV cache becomes the primary memory bottleneck (`2,084.8 MiB` without compression on our Video-MME 540-question subset).

Existing compression paradigms address only half of the problem:

| Paradigm | Core Mechanism | Fundamental Limitation in Streaming Video QA |
| :--- | :--- | :--- |
| **KV Eviction Alone** | Drops low-importance tokens (attention history or temporal redundancy + value norm) | **Irreversible loss:** Evicted visual tokens cannot be recovered when an unforeseen future question targets discarded frames or regions. |
| **KV Quantization Alone** | Stores all tokens at low precision (e.g., 2–4 bit) | **Text-LLM bias:** Focuses on per-token quantization error without exploiting frame-to-frame temporal redundancy or optimizing spatiotemporal coverage under a strict memory cap. |

**Core Insight:** Under a fixed KV byte budget, storing retained history tokens at lower bit-width lets the cache hold **more visual tokens across diverse timestamps and spatial regions**—trading manageable quantization noise for substantially higher spatiotemporal coverage.

---

## Main Contributions

1. **Hybrid Streaming KV Compression:** Combines query-agnostic streaming token eviction ([InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg)) with low-bit KV quantization (**4-bit KIVI** and **2-bit OSCAR**) during block-wise prefill.
2. **Equal-Byte Budget Evaluation:** Formulates a fair byte-matched constraint accounting for quantization scales and offsets ($M_q(n) \le B$), isolating the trade-off between **token precision** and **spatiotemporal coverage**.
3. **Strong Gains on Long-Video Benchmarks:** On **Qwen2-VL-7B-Instruct** under a 3K KV memory budget, 4-bit KIVI outperforms FP16 eviction by **+2.04%p** on Video-MME (`63.04%`) and **+1.73%p** on MLVU (`65.70%`), approaching uncompressed Full KV within **0.37%p / 0.34%p**.
4. **Empirical Characterization of 2-bit Trade-offs:** Demonstrates that while 2-bit OSCAR improves overall accuracy over FP16 eviction (+1.15%p on Video-MME), accumulated quantization noise degrades long-video performance (`51.33%` vs. `53.78%` for 4-bit), motivating adaptive mixed-precision allocation.

---

## Method

During block-wise prefill, each incoming video clip passes through a two-stage compression pipeline while **system tokens**, **recent frames**, and **question/generated tokens** remain in **FP16**:

1. **Stage 1 — Query-Agnostic Token Eviction (InfiniPot-V)**
   - **Adaptive Pooling (optional):** Averages neighboring patch KV tokens before eviction to compact local redundancy.
   - **Temporal Redundancy:** Compares each past patch key with the same spatial location in recent frames via cosine similarity, retaining tokens with low temporal redundancy.
   - **Semantic Salience (Value Norm):** Ranks remaining tokens by their value vector L2 norm, $g_i = \|v_i\|_2$.
2. **Stage 2 — Low-Bit KV Quantization**
   - **4-bit KIVI:** Asymmetric group-wise min-max quantization—**per-channel keys** across consecutive tokens and **per-token values** along `head_dim`—with recent tokens buffered in FP16 before group quantization.
   - **2-bit OSCAR:** Offline spectral covariance-aware rotations ($R_K = U_Q H \Pi$, $R_V = U_A H \Pi$) derived from query covariance $C_Q$ and attention-weighted value covariance $C_A$, quantized to 2-bit in the rotated space ($\hat{K} = \text{Quant}_2(K R_K) R_K^T$). *(In this codebase, Qwen2-VL also applies per-channel key centering by default to handle `k_proj` bias; see [`docs/oscar_int2.md`](docs/oscar_int2.md).)*
3. **Equal KV Memory Budget ($B$)**
   - Given FP16 per-token cost $\beta_{\text{FP16}} = 2 \times 2 \times L \times h \times d$ and budget $B = N \cdot \beta_{\text{FP16}}$ ($N = 2{,}775$ for 3K), each configuration retains the maximum tokens $n^*$ whose total bytes (codes + scales/offsets) satisfy:
     $$n^* = \max \{n \mid M_q(n) \le B\}$$

---

## Observations & Results

All paper experiments evaluate **Qwen2-VL-7B-Instruct** on **Video-MME** (2,700 questions across Short/Medium/Long) and **MLVU dev** (2,174 questions across 7 multiple-choice tasks) on NVIDIA RTX 3090 (24 GB) GPUs under a **3K equal KV memory budget**.

### Key Observations

- **4-bit precision unlocks near-Full-KV accuracy:** Expanding spatiotemporal token count via 4-bit KIVI recovers almost all accuracy lost to FP16 eviction (`-0.37%p` on Video-MME, `-0.34%p` on MLVU vs. Full KV).
- **2-bit precision hits a precision–coverage trade-off on long videos:** 2-bit OSCAR leads on Video-MME Short (`74.33%`) by retaining the most tokens, but loses to 4-bit on Long videos (`51.33%` vs. `53.78%`) as 2-bit quantization error accumulates across many retained tokens and layers.
- **Pooling + Temporal Redundancy + Value Norm work best together:** In the component ablation, combining adaptive pooling with both temporal redundancy and value norm yields the best accuracy (`62.04%`, **+2.41%p** over FP16 eviction).

### Main Results (3K Equal KV Budget)

| Method | Video-MME Short | Medium | Long | **Video-MME Avg.** | Δ vs. Eviction | **MLVU Avg.** | Δ vs. Eviction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full KV (FP16, reference) | 74.78 | 62.11 | 53.33 | 63.41 | — | 66.04 | — |
| KV Eviction (FP16) | 73.00 | 57.89 | 52.11 | 61.00 | — | 63.97 | — |
| **+ KIVI (4-bit)** | 73.78 | **61.56** | **53.78** | **63.04** | **+2.04** | **65.70** | **+1.73** |
| **+ OSCAR (2-bit)** | **74.33** | 60.78 | 51.33 | 62.15 | +1.15 | 64.41 | +0.44 |

### Memory Usage (Video-MME 540-Question Subset)

| Method | KV Cache Memory (MiB) | Peak GPU Memory (GiB) |
| :--- | :---: | :---: |
| Full KV (FP16) | 2,084.8 | — |
| KV Eviction (FP16) | 223.8 | 18.88 |
| **+ KIVI (4-bit)** | **211.9** | **18.67** |
| **+ OSCAR (2-bit)** | **191.2** | **18.67** |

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

> **Extended Research in This Repo:** Beyond the KSC 2026 paper, [`docs/`](docs/) documents ongoing investigations on 6K budgets, per-layer/per-head mixed precision (`--layer_bits`, `--head_bits`, `--layer_bits_adaptive`), token-matched replay (`force_keep.py`), and layer-wise attention/quantization error analysis.

---

## Quick Start

### Installation

```bash
git submodule update --init --recursive
pip install -r requirements.txt
bash scripts/download_models.sh Qwen/Qwen2-VL-7B-Instruct
python scripts/prepare_data.py --datasets videomme
```

### 1. FP16 Baseline (InfiniPot-V Eviction)

```bash
# GPU_ID MODEL_SIZE BLOCK_SIZE COMPRESS_FRAMES METHOD DATASET MAX_FRAMES
bash scripts/run_ovu.sh 0 7 23 17 infinipot-v videomme 768
```

### 2. Hybrid Compression · 4-bit KIVI

```bash
python qwen_inference_ovu.py \
  --dataset videomme \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --use_block_processing --compression_method infinipot-v \
  --adaptive_pooling --block_size 23 --compress_frame_num 17 \
  --kv_bits 4 --kv_quantizer kivi --kivi_group_size 32 \
  --output_dir results/ovu --exp_tag int4_kivi_3k
```

<details>
<summary><strong>3. 2-bit OSCAR & Mixed Precision</strong></summary>

For **2-bit OSCAR**, calibrate offline rotation matrices with `scripts/oscar_calibrate.py` and run:

```bash
python qwen_inference_ovu.py \
  --dataset videomme \
  --model_path Qwen/Qwen2-VL-7B-Instruct \
  --use_block_processing --compression_method infinipot-v \
  --adaptive_pooling --block_size 23 --compress_frame_num 17 \
  --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <ROT_DIR> \
  --output_dir results/ovu --exp_tag int2_oscar_3k
```

For **mixed precision** (experimental extensions), generate assignments via `scripts/headmix_assign.py` or pass `--head_bits`, `--layer_bits`, or `--layer_bits_adaptive`:

```bash
--kv_bits mixed --head_bits <ASSIGNMENT.json> --oscar_rotation_dir <ROT_DIR>
```

See [`docs/`](docs/) for detailed reproduction, calibration, and benchmark scripts (`scripts/bench_decode.py`, `python -m pytest -q tests`).

</details>

---

## Limitations & Future Work

- **Model & Budget Scope:** Paper benchmarks focus on Qwen2-VL-7B-Instruct under a 3K budget; generalization to other MLLMs and adaptive bit allocation across layers/heads remain active extensions in this repo.
- **2-bit Error vs. Token Count:** Uniform 2-bit quantization suffers accuracy drops on very long videos, motivating adaptive mixed precision (`4-bit` core + `2-bit` extra tokens).
- **Kernel & Calibration Overhead:** Current quantization/dequantization uses PyTorch operations rather than fused GPU kernels (limiting peak memory reduction from `18.88 GiB` to `18.67 GiB`), and 2-bit OSCAR requires offline calibration data.

---

## Repository Map

```text
qwen_inference_ovu.py   Streaming inference & evaluation entry point
quant_kv.py             KIVI (INT4), OSCAR (INT2), min-max quantizers & integer KV pool
kvcache_utils.py        InfiniPot-V streaming eviction (TaR, VaN, adaptive pooling)
adaptive_bits.py        Adaptive per-video layer bit allocation
force_keep.py           Token-matched replay for isolating quantization effects
scripts/                Calibration, mixed-precision assignment, Slurm & decode benchmarks
configs/                Layer-wise and matched head-wise precision configurations
docs/                   Reproduction notes, evidence audits, and quantization analyses
tests/                  Unit and regression tests (python -m pytest -q tests)
third_party/OSCAR/      OSCAR submodule
```

## Acknowledgments

- **[InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg):** Streaming block-wise vision encoding and TaR/VaN eviction backbone.
- **KIVI:** Asymmetric KV quantization with per-channel keys and per-token values.
- **[OSCAR](https://github.com/FutureMLS-Lab/OSCAR):** Offline spectral covariance-aware rotation for 2-bit KV quantization (included as a submodule).
