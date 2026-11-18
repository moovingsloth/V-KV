# V-KV: Hybrid KV Cache Compression for Long-Video Understanding

**Hybrid KV cache compression that preserves spatiotemporal cues for long-video understanding.**
Built on [InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg) (NeurIPS 2025) as the backbone: we keep its
memory-constrained streaming KV eviction and add low-bit KV quantization, so that more video tokens survive under
the same KV memory budget.

> Results: to be added.

---

## Built on InfiniPot-V (backbone)

This repository uses **InfiniPot-V** as its backbone. The streaming pipeline, block-wise vision encoding and the
InfiniPot-V token selection (temporal-axis redundancy, TaR, and value-norm ranking, VaN) come from the research
re-implementation released by the InfiniPot-V authors; their original commits are kept unchanged at the bottom of
this repository's history. Everything below "Our contributions" is built on top of that backbone.

**Our contributions on top of the backbone**

1. **Hybrid compression (eviction + quantization).** InfiniPot-V evicts tokens to stay under a fixed KV memory
   budget. We store the retained past tokens in low-bit form (4-bit KIVI or 2-bit OSCAR), so the same byte budget
   holds more tokens and more spatiotemporal context. Recent frames, the question and the generated tokens stay FP16.
2. **Head-wise / layer-wise mixed precision.** Bit widths are assigned per KV head (`--head_bits`) or per decoder
   layer (`--layer_bits`): sensitivity-based (per-head quantization sensitivity), entropy-based, and attention-distance-based (heads
   that attend far into the past are protected with more bits), with random assignments at the same budget as
   controls.
3. **Analysis tools** that explain *why* quantization helps or hurts: attention distance, question-to-video and
   video-to-video attention, V-norm-weighted output contribution, attention sparsity, and a token-matched
   quantization-only comparison that replays the exact retained tokens to separate the effect of quantization from
   the effect of token selection.
4. **Efficiency measurement**: decode latency, peak GPU memory and throughput.

## Motivation

Long videos produce very long visual contexts, and the KV cache grows linearly with them. Eviction-only compression
keeps memory bounded but throws away tokens, and with them temporal and spatial cues that late questions may need.
Under the same KV memory budget, storing tokens in 4-bit or 2-bit instead of FP16 lets the model keep several times
more tokens. The question is which tokens, layers and heads can afford fewer bits.

## Method

- **Backbone eviction**: InfiniPot-V streaming compression (`--use_block_processing --compression_method infinipot-v`,
  `--tar_ratio`, `--query_ratio`, optional `--kv_budget` / `--compress_ratio`).
- **Low-bit KV storage**: `--kv_bits {16,4,2,mixed}`; with 4 / 2 the block size and compressed frame count become
  FP16-equivalent byte budgets, so low-bit runs keep more tokens at equal memory.
  - 4-bit: KIVI (`--kv_quantizer kivi`, keys per channel / values per token, `--kivi_group_size`, `--kivi_residual`).
  - 2-bit: OSCAR (`--kv_quantizer oscar`, calibrated rotations from `scripts/oscar_calibrate.py`,
    `--oscar_rotation_dir`, `--oscar_clip_k`, `--oscar_clip_v`).
  - Recent frames, question and generated tokens are kept FP16 (`--recent_fp16_frames`, `--sys_fp16_tokens`).
- **Mixed precision**: `--kv_bits mixed` with `--head_bits <json|npy>` (`[layers][kv_heads]`, 4 = KIVI, 2 = OSCAR)
  or `--layer_bits <json>`. Assignments come from `scripts/headmix_assign.py --rule {sensitivity,entropy,random,longdist}`
  using the sensitivity table (`scripts/headmix_sensitivity.py`, `scripts/headmix_aggregate.py`) or the attention
  distance table (`scripts/headmix_dist_table.py`, `data/headmix/`).

## Analysis tools

| Tool | Purpose |
|---|---|
| `scripts/dump_attn_kv_maps.py`, `scripts/attn_kv_math.py` | attention maps, attention distance, question-to-video attention, V-norm-weighted output contribution (`--qt_vdim`) |
| `scripts/dump_v2v_attn.py`, `scripts/v2v_math.py` | video-to-video attention between frames |
| `scripts/headmix_dist_table.py` | per-head average attention distance table |
| `attn_sparsity.py` (`--attn_sparsity_dir`) | attention sparsity of the retained cache |
| `--force_keep_indices_from` + `scripts/submit_quantonly_eval.sh`, `scripts/quantonly_summary.py` | token-matched quantization-only comparison |
| `scripts/dump_kv_analysis.py`, `scripts/analyze_kv_quant.py`, `scripts/analyze_quant_error_stages.py` | quantization error / SQNR per layer and stage |
| `scripts/kl_accuracy_corr.py` | output KL vs accuracy |

## Setup

- Model: Qwen2-VL-7B-Instruct (Qwen2-VL / Qwen2.5-VL supported by the backbone).
- Benchmarks: MLVU, Video-MME (`--dataset {videomme,mlvu,lvb,egoschema,sample}`).
- Metrics: accuracy; decode latency, peak GPU memory and throughput (`scripts/bench_decode.py`).

## Repository layout

```
qwen_inference_ovu.py   main eval entry (InfiniPot-V streaming + low-bit / mixed-precision KV)
quant_kv.py             KV quantizers (minmax, KIVI 4-bit, OSCAR 2-bit) and the INT KV pool
kvcache_utils.py        InfiniPot-V cache compression utilities
force_keep.py           replay of retained token indices (token-matched comparisons)
attn_sparsity.py        attention sparsity measurement
dataset_utils.py        MLVU / Video-MME / LVB / EgoSchema loaders
scripts/                SLURM submit scripts, OSCAR calibration, head/layer assignment, analysis, plots, benchmarks
configs/layermix/       layer-wise bit configs
data/headmix/           per-head tables used by the assignment rules
docs/                   method notes (KIVI, OSCAR, head-mix, layer-mix, quantization-only, reproduction)
tests/                  unit and regression tests
third_party/OSCAR       OSCAR (git submodule)
legacy/, sample/, images/   from the original InfiniPot-V release
```

## Installation

```bash
git clone --recursive <this repo>
pip install -r requirements.txt          # or: bash scripts/setup_env.sh (pinned: requirements.lock.txt)
bash scripts/download_models.sh Qwen/Qwen2-VL-7B-Instruct
python scripts/prepare_data.py --datasets videomme
```

## Usage

Backbone only (FP16 InfiniPot-V, as in the original release):

```bash
# bash scripts/run_ovu.sh [GPU_ID] [MODEL_SIZE] [BLOCK_SIZE] [COMPRESS_FRAMES] [METHOD] [DATASET] [MAX_FRAMES]
bash scripts/run_ovu.sh 0 7 32 24 infinipot-v mlvu 768
```

Hybrid compression (eviction + 2-bit OSCAR at the same byte budget):

```bash
python scripts/oscar_calibrate.py --help             # calibrate rotations once
python qwen_inference_ovu.py --dataset mlvu --model_path Qwen/Qwen2-VL-7B-Instruct \
    --use_block_processing --compression_method infinipot-v --block_size 32 --compress_frame_num 24 \
    --kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <ROT_DIR> --output_dir results/ovu --exp_tag int2_oscar
```

4-bit KIVI: `--kv_bits 4 --kv_quantizer kivi --kivi_group_size 32`.

Head-wise mixed precision (attention-distance rule):

```bash
python scripts/headmix_assign.py --rule longdist --dist_table data/headmix/avg_attn_dist_qheads_20261117.csv --out_dir <DIR>
python qwen_inference_ovu.py ... --kv_bits mixed --head_bits <DIR>/<assignment>.json --oscar_rotation_dir <ROT_DIR>
```

SLURM: `scripts/eval_ovu_slurm.sbatch`, `scripts/submit_headmix_eval.sh`, `scripts/submit_layermix_eval.sh`,
`scripts/submit_quantonly_eval.sh` (each documents its environment variables in the header; `DRY_RUN=1` prints the
sbatch commands). Efficiency: `python scripts/bench_decode.py --model_path ... --modes ... --budgets ...`.

Tests: `python -m pytest -q tests`.

## Results

To be added.

## Acknowledgement

- **InfiniPot-V** (backbone): *InfiniPot-V: Memory-Constrained KV Cache Compression for Streaming Video Understanding*,
  NeurIPS 2025 ([paper](https://openreview.net/forum?id=hFxOZjHyTg)). The base code is the authors' research
  re-implementation; their commits are preserved in this repository's history.
- **KIVI**: tuning-free asymmetric 2/4-bit KV cache quantization (per-channel keys, per-token values).
- **OSCAR**: rotation-based low-bit KV quantization, included as a submodule
  ([FutureMLS-Lab/OSCAR](https://github.com/FutureMLS-Lab/OSCAR)).
- **Qwen2-VL**, **MLVU**, **Video-MME**.
