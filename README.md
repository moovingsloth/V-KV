# InfiniPot-V: Memory-Constrained KV Cache Compression for Streaming Video Understanding [NeurIPS 25]

<p align="center">
  <img src="./images/fig2.png" width="800">
</p>

> **Disclaimer**: This repository is a research-purpose re-implementation for reproducing the results presented in [InfiniPot-V](https://openreview.net/forum?id=hFxOZjHyTg). It does not include all components of the full methodology described in the paper.  
---

(260125) For comparison between code output and reported number in paper, please see `accuracy.json` number in results folder (which is averaged subtask accuracy)

## Installation

```bash
pip install -r requirements.txt
```

Tested with `torch==2.6` and CUDA 12.4 environment.

---

## Quick Start

```bash
bash scripts/run_sample.sh 0  # GPU ID
```
Supported Models: Qwen2-VL, Qwen2.5-VL series

### Example Result (Qwen2.5-VL-7B)
**Setup**: 220 seconds surveillance video (~32K context length) compressed to 4K tokens using InfiniPot-V
(Sample video from [MLVU](https://huggingface.co/datasets/MLVU/MVLU): `samples/video/6_anomaly_reco/surveil_8.mp4`)

**Question**: Is there any abnormality in this surveillance video? If so, what type of abnormality is it? 
    Respond with which option is the correct answer and explain why it is the correct answer.

**Answer**: Robbery

**InfiniPot-V-4K**: The correct answer is that there is an abnormality in the surveillance video. 
    The abnormality is the presence of two individuals entering the room and engaging in what 
    appears to be a **robbery or theft**. This is abnormal because it is not typical for people 
    to enter a room and immediately start causing damage and taking items, especially in a 
    public setting like a bank.

---

## Evaluation

```bash
# bash scripts/run_ovu.sh [GPU_ID] [MODEL_SIZE] [BLOCK_SIZE] [COMPRESS_FRAMES] [METHOD] [DATASET] [VIDEO MAX_FRAMES]
bash scripts/run_ovu.sh 0 7 32 24 infinipot-v mlvu 768
```

### Video-MME on the aurora cluster (RTX 3090 × 16, Slurm)

Everything (venv, caches, data, models) stays under `/data/dlehddnjs245`; compute nodes run offline.

```bash
bash scripts/setup_env.sh                               # .venv: torch 2.6+cu124, flash-attn 2.7.4.post1 (requirements.lock.txt)
.venv/bin/python scripts/prepare_data.py --datasets videomme   # symlinked layout under $INFINIPOT_DATA
bash scripts/download_models.sh Qwen/Qwen2.5-VL-7B-Instruct    # login node only
sbatch scripts/smoke_test.sbatch                        # 1 GPU, debug_ugrad: sample + 9 Video-MME questions
MODEL=Qwen/Qwen2.5-VL-7B-Instruct METHOD=infinipot-v sbatch scripts/eval_ovu_slurm.sbatch   # 4 tasks x 4 GPUs = 16 shards
```

Shards are split by video; the last array task merges them into `results/ovu/<model>/<exp_tag>/accuracy.json`
(`scripts/merge_shards.py`). Resubmitting skips finished shards.

### Supported Long Video Understanding Benchmarks
| Benchmark | Description |
|-----------|-------------|
| `mlvu` | [MLVU](https://github.com/JUNJIE99/MLVU) - Multi-task Long Video Understanding |
| `videomme` | [Video-MME](https://video-mme.github.io/) - Video Multi-Modal Evaluation |
| `lvb` | [LongVideoBench](https://longvideobench.github.io/) - Long-context Interleaved Video-Language Understanding |
| `egoschema` | [EgoSchema](https://egoschema.github.io/) - Egocentric Video QA |

Please download videos from each benchmark's official website and organize them according to the dataset structure. For faster evaluation, use the `--load_dumped` option to load pre-dumped pre-processed video pixel values.

---

## Key Arguments

| Argument | Description |
|----------|-------------|
| `--compression_method` | KV cache compression strategy. `uniform`, `swa`, `infinipot-v` |
| `--block_size` | Block size for continual KV cache compression (KVC). |
| `--compress_frame_num` | Number of frames to compress in the KV cache after each block. |
| `--max_frames_num` | Maximum number of frames to sample from the input video. |
| `--load_dumped` | Load pre-dumped outputs for faster evaluation. |

### Design Choices

- `block_size`: Controls the granularity of block-wise processing. Larger values process more frames at once but require more memory. (ex. block size = 32, token_per_frame = 140 => token budget is ~4K)
- `compress_frame_num`: Determines how aggressively the KV cache is compressed. Higher values lead to more compression but may affect quality.
- `compression_method`: 
  - `uniform`: Uniform frame kv cache selection
  - `swa`: [sliding window attention](https://guangxuanx.com/blog/stacking-swa.htm) (sink + recent tokens)
  - `infinipot-v`: Our proposed method (TaR + VaN method)

---

## Mixed-Precision KV Storage (INT4 / INT2)

`--kv_bits 4` or `--kv_bits 2` keeps the most recent frames in FP16 and stores the past tokens chosen by TaR + VaN
in INT4 / INT2 instead of evicting everything outside the FP16 budget (`--kv_bits 16`, the default, is the original
eviction and is unchanged).

```bash
python3 qwen_inference_ovu.py --dataset videomme --data_path <videomme dir> --load_dumped \
    --model_path Qwen/Qwen2.5-VL-7B-Instruct --use_block_processing --block_size 32 --compress_frame_num 24 \
    --compression_method infinipot-v --max_frames_num 768 --kv_bits 2
```

- **Budgets are bytes.** `block_size` / `compress_frame_num` are the FP16-equivalent KV sizes (system tokens +
  that many frames) right before / after a compression. Before each block the code computes how many frames still
  fit in the actual cache size, compresses first if needed, and raises if not even one frame fits.
- **What stays FP16:** system tokens, question / generated tokens, and the last `--recent_fp16_frames` frames
  (default `int(query_ratio * block_size)`, the query frames the original always keeps; they are also the TaR queries).
- **Selection:** older tokens (already stored ones and FP16 frames that are no longer recent) are ranked per KV head
  with the original TaR / VaN split (`tar_ratio`) and kept until the byte budget is full. Stored tokens are never
  re-quantized, only kept or dropped, and stay in temporal order.
- **Format:** asymmetric min-max quantization in groups of 64 values along `head_dim`, fp16 scale and zero point per
  group, an int32 position per token and head. Keys are normalized per channel (mean / std fixed at the first
  compression) before quantization; `--no_key_channel_norm` turns this off. All of it counts toward the budget:
  one token of one KV head (head_dim 128) takes 512 B in FP16, 148 B in INT4, 84 B in INT2. The overheads and the
  FP16 recent frames make the total gain smaller than 4x / 8x (about 2.6x / 4.4x more vision tokens at 32 / 24).
- **Attention:** `DynamicCache` and FlashAttention cannot read packed INT KV, so these modes use `QuantizedKVCache`
  (`quant_kv.py`): FlashAttention (causal) over the FP16 part plus tiles of `--attn_k_tile` stored tokens that are
  dequantized one at a time, attended and merged by log-sum-exp. The full past is never dequantized at once.
- **Low-memory prefill** (`--low_mem_prefill`, on by default with INT KV): video pixels stay on CPU and are uploaded
  block by block, and prefill computes only the last logit. `--kv_bits 16 --low_mem_prefill on` gives the FP16
  baseline the same non-KV savings, to separate them from the KV savings.
- Each result records the peak `torch.cuda.max_memory_allocated` / `max_memory_reserved` of that question (weights,
  inputs, KV and metadata, temporaries), retained tokens, KV bytes and prefill / decode / compression times;
  `efficiency.json` summarizes them (per duration for Video-MME).
- **Adaptive pooling** (`--adaptive_pooling`) works with INT KV: the VaN scores (value norms of the dequantized
  stored tokens and of the FP16 candidates) are pooled at their positions in the video, evicted positions counting
  as the mean of their kept neighbors, with the same layer-adaptive kernels as the FP16 path. Pooling only changes
  which tokens are kept; stored codes are never re-quantized and new tokens go through the same INT4 / INT2 / OSCAR
  quantizer as without pooling.

Tests (CPU; the FlashAttention check runs when a GPU is present): `python -m unittest discover -s tests -v`

On the aurora cluster (submit from the repository root; see `scripts/aurora_env.sh` for paths):

```bash
sbatch scripts/kv_modes_smoke.sbatch      # 1 GPU: tests + fp16 / fp16_lowmem / int4 / int2 on the sample and 9 Video-MME questions
sbatch scripts/kv_modes_videomme.sbatch   # 3 array tasks (kv_bits 16 / 4 / 2) x 4 GPUs: full Video-MME, merged per mode
python scripts/summarize_kv_modes.py results/kv_modes/Qwen2.5-VL-7B-Instruct/videomme_b32_c24_f768_kv{16,4,2}
```

### OSCAR INT2 (`--kv_quantizer oscar`)

[OSCAR](https://arxiv.org/abs/2605.17757) is vendored as a git submodule in `third_party/OSCAR`
(`git submodule update --init third_party/OSCAR`; the nested `simple_evals` submodule is not needed). Its
`rotation/compute_kv_rotation.py` fits the rotations; the quantizer itself is re-implemented in PyTorch in `quant_kv.py`
(OSCAR's kernels are SGLang/Triton):

- Per layer, keys are rotated by `R_K = U_Q H P_br` (eigenbasis of the GQA-grouped query covariance, Hadamard,
  bit-reversal permutation) and values by `R_V = U_S H P_br` (attention-weighted value covariance), each row is clipped
  at its 96 % (K) / 92 % (V) quantile of |x|, then quantized min-max over the whole head_dim with fp32 scale / zero
  point. 84 B per token and KV head, the same as the default INT2, so token counts at a byte budget are identical.
  Rotations are fixed model constants and are not counted in the KV bytes.
- Calibration: `scripts/oscar_calibrate.py` records post-M-RoPE Q / K / V of 8 MLVU videos (not Video-MME) through
  the FP16 block path and runs `compute_kv_rotation.py --method qqt_sst --composition r_h_pbr`.
- `--fake_quant_bits 2` (with `--kv_bits 16`): equal-token control. FP16 InfiniPot-V eviction runs unchanged, and every
  kept token older than the recent frames is replaced by its quantize -> dequantize image once (simulation;
  `kv_bytes_if_quantized` reports what the INT format would take).

```bash
sbatch scripts/oscar_calibrate.sbatch                      # 1 GPU: rotations + OSCAR attention-error analysis + smoke
bash scripts/submit_oscar_videomme.sh oscar_fq2_6kf oscar_fq2_3kf oscar_int2_6kf oscar_int2_3kf   # 4 GPUs each
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{
kim2025infinipotv,
title={InfiniPot-V: Memory-Constrained {KV} Cache Compression for Streaming Video Understanding},
author={Minsoo Kim and Kyuhong Shim and Jungwook Choi and Simyung Chang},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=hFxOZjHyTg}
}
```

---

Contributions and extensions to this repository are always welcome 🤗
