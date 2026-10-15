# KIVI INT4 in the InfiniPot-V INT path (`--kv_quantizer kivi`)

KIVI (Liu et al., arXiv 2402.02750) as a third INT format next to `minmax` and `oscar`, with the paper's defaults:

| | KIVI | this repo |
| --- | --- | --- |
| keys | per channel, asymmetric min-max over groups of 32 consecutive tokens | same (`quant_kv.kivi_quantize_keys`) |
| values | per token, asymmetric min-max over groups of 32 values along head_dim | same (`quantize_groups(v, bits, 32)`) |
| scale / zero point | fp16 | fp16 |
| residual | the 128 most recent tokens FP16 | at least 128 most recent tokens FP16 (below) |

Use it with `--kv_bits 4 --kv_quantizer kivi`, with or without `--adaptive_pooling`. `--kivi_residual` (default
128) changes the residual, `--kivi_group_size` (default 32, must divide head_dim, e.g. 64) the key group length and the
value group size together; the byte formula below holds with 32 replaced by it (a key group's statistics do not
depend on its length, the value statistics per token do). `oscar` is a separate `--kv_quantizer` choice and cannot
be combined with kivi. `minmax` and `oscar` behave exactly as before. `--kept_kv_bits` and `--fake_quant_bits`
(the FP16-path simulations) do not support kivi.

## How it fits the eviction cache

- Key groups are formed in time, before selection: at a compression the old FP16 tokens (older than the recent
  frames) are cut into groups of 32 consecutive positions, quantized, and then ranked together with the stored INT
  tokens by InfiniPot-V (TaR + VaN, pooled with `--adaptive_pooling`). A kept token therefore has exactly the codes
  KIVI gives it on the whole stream; eviction only drops tokens, nothing is re-quantized. Group `g` holds positions
  `sys_len + 32 g ... sys_len + 32 g + 31` in every layer and head.
- A key group's scale / zero point (`[1, H, G, D]` per layer) stay stored while any head of the layer keeps one of its
  tokens; `k_groups` lists the live group ids. Groups no head uses are dropped at the next compression.
- Different heads keep different tokens, but each head of a layer keeps the same number; the number can differ
  between layers, because their groups fragment differently.

## Residual vs the recent FP16 frames

InfiniPot-V's INT path already keeps the most recent `recent_fp16_frames` frames (default
`int(query_ratio * block_size)`, 5 frames at block 46 / query ratio 0.125) in FP16 as TaR queries. KIVI's residual
is the same idea, so it is **subsumed** rather than added: the FP16 recent region is
`max(recent_fp16_frames, ceil(kivi_residual / tokens_per_frame))` frames. With the paper sampling a frame has at
least 112 tokens (cmp_int4_6kf: 119-252, mostly 120; gen_mlvu_int4_b46: 112 and up, mostly 130), so the 5 recent
frames hold >= 560 tokens and the residual changes nothing in these runs. It only grows the region for frames of
fewer than 26 tokens. The TaR allocation (`tar_share_of_past`, recent frames included) uses the same raised count
(`QuantizedKVCache.fp16_recent_frames`), since those are the frames TaR takes its queries from. If the raised count
reaches `compress_frame_num`, the INT prefill refuses to start (ValueError).

Old tokens that do not fill a whole key group also stay FP16, as KIVI keeps a partial group in its residual: after
quantizing `floor(n_old / 32)` groups, the remaining `n_old mod 32` tokens (at most 31, right before the recent
frames, `QuantKVLayer.fp_carry`) stay FP16. They cannot be evicted by that compression and become the first tokens
of the next one's groups. Tokens appended after the last compression (the last block, the question, the answer)
stay FP16 as in the other formats.

The system tokens, the carry and the recent frames are the floor of a compression: none of them can be evicted. If
that FP16 part alone exceeds a layer's target, `compress` raises ValueError before any layer changes, instead of
keeping zero INT tokens and ending above the target (`QuantKVLayer.kivi_plan`; e.g. frames of fewer than 31
tokens with the recent frames one short of `compress_frame_num`: a carry of more than one frame does not fit). The
target is not enlarged: an equal-byte comparison with FP16 needs the same targets.

## Bytes

Budgets are bytes, as for every INT format (`block_size` / `compress_frame_num` are FP16-equivalent budgets).
For one layer with H KV heads, head_dim D, `b` bits, model-dtype element size `e` (2 for fp16 / bf16):

```
bytes_layer = 2 H D e * N_fp                                   FP16 K and V: system, carry, recent frames, appended
            + H * N_q * (2 D b / 8 + 2 * 2 * D / 32 + 4)       per stored INT token and head: K and V codes,
                                                               fp16 V scale + zero per 32 values, int32 position
            + G * (2 * 2 * H * D + 4)                          per live key group: fp16 K scale + zero per channel
                                                               and head, int32 group id
```

`N_fp` = FP16 tokens, `N_q` = INT tokens per head, `G` = live key groups. `QuantKVLayer.nbytes()` sums the sizes of
the stored tensors, which equals this formula (tests/test_kivi.py `test_nbytes_accounting`). Per token and head:

| Qwen2-VL-7B (H=4, D=128) | bytes per token and head |
| --- | --- |
| FP16 | 2 * 128 * 2 = 512 |
| KIVI INT4 token | 64 + 64 + 16 + 4 = 148 |
| KIVI INT4 key group, per head | 2 * 128 * 2 = 512 (+ 4 B per layer), i.e. 16 per token when all 32 are kept |
| KIVI INT4, full groups | 148 + 16 = 164 (3.1x fewer than FP16) |
| minmax INT4 (for comparison) | 148, plus 2 * 128 * 2 B of key channel statistics per head and layer once |

With evictions a group keeps fewer than 32 tokens, so a kept token's share of its group grows. Compression fits the
token count to the budget with the group bytes included (`QuantKVLayer._kivi_fit`): it selects `keep` tokens,
finds the longest prefix of each head's ranking whose tokens plus live groups fit, selects again with that count,
and after `KIVI_FIT_ATTEMPTS` (4) selections keeps the prefix that fits. So KIVI INT4 and FP16 use the same bytes
(`kv_budget_ok` in the results checks `bytes_after_compress <= target_bytes` and `bytes_after_insert <= budget_pre`;
the INT prefill raises if either is exceeded).

## Runs

`scripts/submit_int4_kivi{,_pool}_vmme6k.sh` (Video-MME, budget 6kf) and
`scripts/submit_int4_kivi{,_pool}_mlvu_b46.sh` (MLVU dev, b46): 768 frames, `BLOCK_SIZE=46 COMPRESS_FRAMES=34`,
`--tar_ratio 0.5 --query_ratio 0.125 --kv_bits 4 --kv_quantizer kivi` (+ `--adaptive_pooling`). `DRY_RUN=1` prints
the sbatch command without submitting.
