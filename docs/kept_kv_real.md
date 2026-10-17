# Equal-token INT storage of FP16 eviction's kept tokens (`--kept_kv_bits` with real storage)

Ablation "Kept tokens를 INT2, KIVI INT4": InfiniPot-V's FP16 eviction runs as in the FP16 run (`--kv_bits 16`: same
`block_size`, `compress_frame_num`, budget and `kvcache_utils.process_kv_cache` TaR + VaN + pooling selection), and
only the kept vision tokens are stored quantized, as INT codes + scales / zero points in memory. The kept token count
per head equals the FP16 run's; `kv_bytes` drops.

```
--kv_bits 16 --kept_kv_bits 4 --kv_quantizer kivi --kivi_group_size 64             KIVI INT4, groups of 64
--kv_bits 16 --kept_kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir DIR       OSCAR INT2
```

`--kept_kv_storage auto` (default) picks `real` (`quant_kv.KeptKVCache`) for kivi / oscar and `simulated`
(`quant_kv.KeptKVQuantizer`, unchanged) for minmax, so earlier `--kept_kv_bits` minmax results stay reproducible.
`--kept_kv_storage real` also works with minmax (after a compression it holds exactly what the simulation holds).
Dev queue modes: `kept_int4_kivi_g64_<b>`, `kept_int2_oscar_<b>` (`scripts/submit_dev_queue.sh`).

## How it works

`KeptKVCache` is a `QuantizedKVCache` (the INT path's storage and attention): the model appends to its FP16 part and
attends through `QuantKVLayer.attend` (FP16 part causal, quantized part dequantized tile by tile, merged by
log-sum-exp). Per head the cache is `[system | quantized kept vision tokens | FP16 tokens]`, in temporal order like
the FP16 run's DynamicCache, so no positions are stored.

At each compression of `_block_wise_prefill`:

1. `fp16_view()` gives `process_kv_cache` a DynamicCache stand-in: per layer `[system | stored tokens dequantized to
   the model dtype | FP16 vision tokens]`, built on first access and dropped after (one layer alive at a time, at most
   the FP16 run's cache size).
2. `process_kv_cache` runs unchanged and returns the kept indices per layer and head.
3. `keep()`: kept stored tokens are only gathered (never re-quantized), newly kept FP16 tokens are quantized once and
   appended, the others are dropped. The most recent frames' kept tokens stay FP16 at that compression.

The residual uses the INT path's `QuantizedKVCache.fp16_recent_frames` rule. Let
`recent_fp16_frames` default to `int(query_ratio * block_size)`. OSCAR uses that many recent frames; KIVI uses
`max(recent_fp16_frames, ceil(kivi_residual / tokens_per_frame))`. Both options work with `--kv_bits 16
--kept_kv_bits 4|2` and real storage. KIVI's default `kivi_residual` is 128 tokens. These settings are recorded in
the run config (`kivi_residual` only for KIVI); configs of other modes retain their existing fields.

`finalize()` quantizes the last block's older vision tokens before the question, leaving its last R frames FP16
at decode. System and text tokens stay FP16. The residual changes precision only: selection and the retained
token count per head follow FP16 eviction. Set `--recent_fp16_frames 0 --kivi_residual 0` to disable the residual
(OSCAR needs only `--recent_fp16_frames 0`).

When a shared FP16 suffix cannot cover all selected recent tokens in every head, that layer switches to
per-head storage and attention. This preserves every selected recent token in FP16 without padding or changing
the total token count per head. Existing INT codes and group statistics are gathered unchanged. In this case
`fp16_tokens` and `quant_tokens_per_head` report means over heads; `kv_bytes` counts all actual tensors.

Differences from the FP16 run. Both come from the quantization error, as in the `KeptKVQuantizer` simulation:
- Later compressions score stored tokens on their dequantized values, because the FP16 originals are gone.
- Blocks after the first are computed while attending to the INT cache, so their keys and values differ slightly.

The first compression's indices equal the FP16 run's exactly, and the counts are always equal. On the random tiny
test model, later compressions keep a noticeably different set (its scores are nearly flat). Measure the overlap on
real videos before reading the accuracy as "same tokens, lower precision".

## KIVI (`--kivi_group_size 64`)

Keys: per channel over groups of G = 64 consecutive tokens of each head's kept sequence, with an fp16 scale / zero
point per channel. Values: per token in groups of 64 values (2 groups at head_dim 128). Groups never include evicted
tokens: they are formed after selection, over the kept tokens only.

- Ragged heads. Heads keep different numbers of already-stored tokens, so they quantize different numbers of new
  tokens. The tokens a compression quantizes in a head form groups from its first one, and its last group can be
  shorter than G (statistics over that group's tokens only). There is no group-alignment FP16 carry at compressions: an equal token
  count per head with every head ending on whole groups is impossible, and a per-head FP16 carry would make the FP16
  part ragged.
- Finalize. After reserving the recent FP16 frames, whole groups are quantized; the leftover (< G tokens)
  stays FP16, like KIVI's not-yet-full group, and is counted as FP16 bytes (`kivi_fp16_leftover_tokens`).
- Eviction of stored tokens. A group's statistics stay while any of its tokens is live in that head. Storage is flat
  over the heads: `k_scale` / `k_zero` [live groups, D] fp16 and `k_glen` [live groups] int32 (live tokens per
  group; a group's tokens are consecutive in its head's sequence, so this maps tokens to groups). Partly evicted
  groups keep their full statistics cost, so the per-token overhead grows with fragmentation. It is all counted.

## OSCAR (`--kv_quantizer oscar`)

The INT path's `oscar_quantize`: per-token rotation by the calibrated per-layer matrices, clipping (0.96 / 0.92) and
min-max over the row with fp32 scale / zero point. Key centering (`oscar_center_keys`, default on): the per-channel
key mean of each layer and head, fixed at the first compression from all of its FP16 vision candidates (as the INT
path does), is subtracted before rotation and counted in `kv_bytes`. There is no grouping across tokens, so no ragged
issue.

## Bytes (`kv_bytes`, per question and in efficiency.json)

`kv_bytes` = `KeptKVCache.nbytes()`, the real tensor sizes after prefill (before the question):
- FP16 part: 2 · H · D · 2 bytes per token.
- Codes: 2 · H · N · D · bits / 8.
- KIVI: value scale / zero 2 · H · N · (D / 64) · 2, plus per live key group 2 · D · 2 + 4 (`k_glen`).
- OSCAR: 2 · H · N · 2 · 4 for the fp32 scale / zero, plus the key mean H · D · 2 per layer.
- minmax: 2 · H · N · (D / 64) · 2 · 2, plus the key mean / std.

No positions are stored. `kv_bytes_if_fp16` is what the same tokens take in FP16 (equal to the FP16 run's
`kv_bytes`). The record also has `kept_kv_bits`, `kept_kv_storage: "real"`, `kv_quantizer`,
`quant_tokens_per_head`, `fp16_tokens` (system + residual + KIVI leftover), `fp16_recent_frames`,
`fp16_residual_tokens` and `retained_vision_tokens_per_head` (equal to
the FP16 run's for the same video and budget). KIVI also records `kivi_key_groups_per_layer` and `kivi_group_size`.
Per token and head at D = 128: FP16 512 B, KIVI INT4 g64 136 B + ≥ 8 B of key group statistics, OSCAR INT2 80 B.

Efficiency is recorded by default for FP16, INT byte-budget and kept storage runs in `partial.jsonl`,
`results.json` and the existing `efficiency.json` summaries. `kv_bytes` measures storage at the decode boundary
(before question/text appends). `max_kv_bytes_before_compress` is the largest real cache size after a block insert,
including the final uncompressed block; `max_kv_bytes_after_compress` is the largest size immediately after a
compression, or null if none occurred. `kv_mb` and `kv_mb_peak` divide these byte counts by `2**20`.
These are cache storage sizes, not temporary dequantization allocations.

Each question also records `inference_time`, `prefill_time`, `decode_time`, `decode_tokens` (generated IDs including
EOS, excluding prompt IDs), `decode_tok_per_s`, `retained_vision_tokens_per_head`, and `git_commit`.
For block processing, decode time includes the question forward, token generation, synchronization and text decode.
Standard `model.generate()` measures prefill through its first prompt forward and decode from that forward's end
through text decode; its KV boundary includes the full prompt, including the question.
`peak_mem_allocated_gib` and `peak_mem_reserved_gib` are PyTorch GPU peaks reset before preparing each question;
CPU runs record zero. Aggregates use sample means except GPU peaks (maximum), with
`decode_tok_per_s_total` also reporting total generated tokens divided by total decode time. Resumed legacy rows
without a field are excluded from that field's aggregate.
Summaries include `git_commit` when available (null for mixed commits).

## Tests

`tests/test_kept_kv_real.py` (CPU):
- `--kept_kv_bits 16`, simulated minmax and fake quant are bit-identical to 0923788
  (`tests/ref_qwen_inference_ovu_0923788.py`).
- Kept indices equal FP16's at the first compression (every layer of the tiny model) and at every compression when
  the ranking is robust to the quantization error; the counts are always equal.
- uint8 codes, hand-computed bytes, KIVI ragged groups, groups live while a token is, and an evicted outlier not
  widening the kept tokens' key scale.
- OSCAR codes, minmax real = simulated.
- Attention and three decoding steps over the real cache match a DynamicCache of its dequantized tensors.
- Residual values remain FP16 at each compression and at decode; hand-computed bytes include the residual and
  KIVI leftover; CLI/config coverage includes both residual options and rejects negative values.
- Ragged residuals preserve all selected recent tokens, existing codes, attention results and token counts through
  append, finalize and later compressions; per-head tensor bytes are counted without padding.
- `tests/test_efficiency.py`: tiny CPU evaluations save all efficiency fields for FP16, INT4/INT2 and real kept
  KIVI/OSCAR; JSON summaries include inference time, token counts and both throughput aggregations.
