# Fused low-bit KV decode attention (`--fused_kv_attn`)

A CUDA decode-attention path that reads InfiniPot-V's stored INT4 / INT2 KV codes directly, for the `kivi`,
`oscar` (and `minmax`) quantizers of `QuantizedKVCache`, with per-head eviction. Code: `fused_kv.py`,
`kernels/kivi/fused_decode.cu` (derived from KIVI's `gemv_cuda.cu`, MIT), KIVI's vendored `gemv_cuda.cu` /
`gemv_cuda.h` (unmodified, MIT, `kernels/kivi/LICENSE`; used only as a microbenchmark baseline). Tests:
`tests/test_fused_kernel.py`. Benchmarks: `scripts/bench_fused_decode.py` (+ `.sbatch`), answer agreement:
`scripts/fused_agreement.sbatch` / `.py`. Results: `results/efficiency/fused/` (see the end of this file).

```
source scripts/aurora_env.sh && source scripts/fused_env.sh     # CUDA 12.3 nvcc, sm86, ninja/setuptools via PYTHONPATH
python qwen_inference_ovu.py ... --kv_bits 4 --kv_quantizer kivi --fused_kv_attn     # or --kv_bits 2 --kv_quantizer oscar
```

The extension is JIT-compiled with `torch.utils.cpp_extension.load` on first use (`fused_kv.load_extension`, about
1 min, cached in `TORCH_EXTENSIONS_DIR=/data/dlehddnjs245/cache/kivi-build/ext`). Nothing is installed into a venv:
`scripts/fused_env.sh` puts setuptools and ninja on `PYTHONPATH` / `PATH` from `/data/dlehddnjs245/cache/kivi-build/pylib`.

## What changes and what does not

`--fused_kv_attn` changes only the attention arithmetic of calls with at most `--fused_max_q` (default 512) queries:
the decode steps and the question prefill. Video blocks (thousands of queries) keep the tiled dequantize +
FlashAttention path, where tensor cores win. Which tokens are kept, the stored tensors, `nbytes()` and the byte budget
are unchanged (the INT path with the flag off reproduces the frozen main references: `tests/test_int4_ablation.py`, 58
cases, pass).

Per layer and call, the PyTorch path (`QuantKVLayer.attend`) runs FlashAttention over the FP16 part, then for every
4096-token tile: dequantize K and V to the model dtype (unpack, gather the KIVI group statistics, scale, add), run
FlashAttention without a mask, merge by log-sum-exp (`_merge`): about 15 kernels per tile, and every dequantized tile
goes through global memory. The fused path is two launches (three for OSCAR / minmax):

1. (OSCAR / minmax) `qtransform_kernel`: the query of every row becomes `q @ key_map[h]` (`[D, D + 1]`), see below.
2. `decode_partial_kernel`, grid (split, KV head, row block): split-K flash decoding over the INT codes **and** the
   FP16 part (system tokens, recent frames, text and generated tokens; causal, bottom-right aligned like
   FlashAttention). A block takes 8 query rows (the 7 query heads of a GQA group at decode) and a chunk of one head's
   tokens, computes the scores from the codes, the online softmax and the value sum, and writes an unnormalized
   partial output with its max and sum (log2 domain). Each KV head's codes are read once for its 7 query heads.
3. `combine_kernel`: merges the splits; for OSCAR it rotates the quantized splits' sum back (`o @ R_v^T`) before
   adding the FP16 splits; writes `[1, Sq, Hq, D]` in the model dtype.

Kernel internals: 128 threads; score phase 8 lanes per token x 16 channels per lane (KIVI-style unpack of one or two
int32 words, `scale * code + zero` in fp32 registers, query rows in shared memory in a bank-conflict-free permuted
layout), xor-shuffle reduction; value phase one thread per channel with the tile's codes and statistics (or FP16
values) staged in shared memory by 16-byte loads. Tiles of 64 tokens; the split size is chosen so that a call has about
256 blocks (`FUSED_KV_TARGET_BLOCKS`; 256 was fastest of 128-2048 at 4K-26K tokens). All arithmetic is fp32 (the
PyTorch path rounds the dequantized K / V to bf16 first).

## Format (task 1)

`quant_kv.pack_codes` stores value `i` of a byte at bits `[i * bits, (i + 1) * bits)` along head_dim. Read as
little-endian int32 (`fused_kv.as_int32_pack`, `tensor.view(torch.int32)`, zero-copy), value `j` of a word sits at
bits `[j * bits, (j + 1) * bits)`: exactly KIVI's int32 pack (`new_pack.pack_tensor`, 8 values per word for INT4, 16
for INT2) along head_dim, which is KIVI's value-cache layout. `test_int32_view_is_kivi_pack` checks the identity
against KIVI's packing rule. So the stored tensors are already in KIVI's int32 format: there is no conversion pass at
compression or decode time and no second copy.

| quantizer | keys | key statistics | values | value statistics |
| --- | --- | --- | --- | --- |
| `kivi` | int32 `[H, N, D*b/32]` (along D) | fp16 `[H, G, D]` per live key group (32 positions) + `lut` | int32 `[H, N, D*b/32]` | fp16 `[H, N, 4]` (groups of 32) |
| `oscar` | int32 (rotated, clipped rows) | fp32 `[H, N, 1]` per token | int32 (rotated rows) | fp32 `[H, N, 1]` |
| `minmax` | int32 (normalized keys) | fp16 `[H, N, 2]` (groups of 64) | int32 | fp16 `[H, N, 2]` |

KIVI packs its **keys along tokens** (`[T / per, D]`), because a key group of 32 consecutive tokens shares one scale /
zero point per channel and KIVI keeps every token. With per-head eviction the tokens of a key group are scattered
and every head keeps a different subset, so token-packed words would mix groups and heads; the keys stay packed along
head_dim (like KIVI's values) and each token finds its group's statistics row through
`row = lut[(pos - sys_len) >> 5]`, where `lut` (int32, one entry per key group id up to the largest live one) is built
from `k_groups` once after each compression (`fused_kv.layer_view`, cached on `QuantKVLayer.n_compress`). The kernel
stages the tile's rows in shared memory. `lut` is the only extra memory of the fused path: ~0.15 MB for a 384-frame
video (28 layers), reported as `fused_aux_bytes` and not counted in `nbytes()` so that the budget, and therefore the
kept tokens, are identical with and without the flag. For the no-eviction case `fused_kv.kivi_token_pack` converts
codes to KIVI's token-packed key layout; the microbenchmark uses it to run KIVI's own two GEMVs
(`gemv_forward_cuda_outer_dim`, as `cuda_bmm_fA_qB_outer` calls it) as a reference point, and
`test_vendored_kivi_gemv` checks that path against a dequantized reference.

## OSCAR (task 2)

The rotations are fixed model constants: `load_oscar_rotations` loads one `[D, D]` fp32 matrix per layer from the
calibration checkpoint (`k_rotation_qqt_r_h_pbr.pt`, `v_rotation_sst_r_h_pbr.pt`), shared by all KV heads of the layer
and by every token, and checks `max |R R^T - I| <= 1e-3` at load (the Qwen2-VL-7B rotations used here: 5.4e-7 / 6.0e-7).
Nothing about them depends on the data at decode. The key mean `mu` (`oscar_center_keys`, default on) is fixed per
layer and head at the first compression. Clipping (per-row quantile of |x|) happens before quantization and needs no
decode-time handling. With `r_t = clip((k_t - mu) R_k)` stored as codes `c_t` with scale `s_t` and zero `z_t`
(`r_hat_t = s_t c_t + z_t`):

```
q . k_hat_t = q . (r_hat_t R_k^T + mu) = (q R_k) . r_hat_t + q . mu
            = s_t ((q R_k) . c_t) + z_t sum(q R_k) + q . mu          (the kernel dequantizes r_hat in registers)
sum_t p_t v_hat_t = sum_t p_t (r_hat^v_t R_v^T) = (sum_t p_t r_hat^v_t) R_v^T
```

So the kernel scores the rotated codes with `q R_k` and sums the rotated values, and the combine kernel applies `R_v^T`
once per output row (on the quantized splits only; the FP16 part is not rotated). `q . mu` is the same for every
quantized token of a query row, so the softmax over the quantized tokens alone does not depend on it, but it shifts
that part's log-sum-exp by `q . mu * scale` and therefore its weight against the FP16 part (and Qwen2's k_proj bias
makes `mu` large). It is **added explicitly**: `key_map[h] = [R_k | mu_h]` (`[D, D + 1]`), so one small kernel gives
`q R_k` and the bias `q . mu` (column D) for every row. `test_key_mean_bias` shows both facts: without the bias column
the quantized-only output is unchanged and its lse shifts by exactly `q . mu * scale`, while the merged output is
wrong. minmax uses the same mechanism with `key_map[h] = [diag(std_h) | mean_h]` (keys are quantized as
`(k - mean) / std`). Folding `R_v^T` into `o_proj` (per head) would save the combine's 128 x 128 matvec per row; it
is not done (the combine is 6-11 us per layer).

## Per-head eviction (task 3)

`QuantKVLayer` keeps the same number of tokens in every head of a layer, at different positions (`pos [1, H, N]`).
Positions do not matter for the attention itself: RoPE is applied before caching and every stored token precedes the
queries, so the quantized part needs no mask. The kernel nevertheless takes per-head lengths (`lens [H]`) with the
arrays padded to `Nmax` (per-head kernel calls would cost a launch per head): splits beyond a head's length write an
empty partial (max `-inf`, sum 0) and padding rows are never read. The tests fill the padding with random codes and
NaN statistics, use one empty head and lengths that are not multiples of the 64-token tile. The FP16 part
(identical length in every head) is attended in the same launch as extra splits, and all splits are merged by
log-sum-exp in the combine kernel (equivalent to `_merge`).

## Tolerances and test results (task 4)

RESULTS_TESTS

## Efficiency (task 5)

RESULTS_BENCH

## Limitations

- head_dim 128 only (Qwen2-VL / Qwen2.5-VL); fp16 / bf16 queries; batch 1 (the cache is batch 1).
- Calls with more than `--fused_max_q` queries (video blocks of thousands of tokens) use the PyTorch path; the fused
  kernel has no tensor-core path. The question prefill (~100 tokens = ~700 rows per KV head) runs on the fused kernel
  with one split per block (each block streams a whole head), which is slower per token than decode.
- The memory saving is the KV cache's; the decode step at batch 1 is dominated by reading the 15.5 GiB of weights,
  so equal-budget INT decode can at best match FP16 decode speed (the INT path keeps more tokens).
- KIVI's original kernels assume no eviction (keys packed along tokens with one statistics row per 32 stored tokens);
  they are vendored only as a microbenchmark reference on synthetic no-eviction data.
- `fused_aux_bytes` (the KIVI group lookup table) is not part of the budgeted bytes.
