# INT4 KV storage vs FP16 eviction at the paper's budgets (Video-MME, Qwen2-VL-7B)

Question: at the same KV bytes, is it better to keep N tokens in FP16 (InfiniPot-V eviction) or about 3.5 N tokens in
INT4 (`--kv_bits 4`, same TaR + VaN selection)? Earlier evidence (PR #1, Qwen2.5-VL-7B, repository setting, block
32 / 24): INT4 65.0 vs FP16 60.8 (+4.2, McNemar p = 3e-11), INT2 59.8. That setting is not in the paper, so the
comparison is repeated in the paper-matched setting reproduced in `docs/reproduction_videomme.md`.

## Setup
- Qwen2-VL-7B-Instruct, Video-MME without subtitles (2700 questions), paper sampling
  (`--video_max_pixels 0 --video_total_pixels $((24576*28*28))`), α = 0.5, r = 0.125.
- Budgets are the paper's 6K / 3K read as frames at 130 tokens per frame: 46 / 34 and 23 / 17 frames. For INT4 these
  are FP16-equivalent byte budgets, so both modes hold the same KV bytes.
- No adaptive pooling in either mode: the INT path keeps tokens per head by bytes, not whole frames, so the frame-grid
  pooling cannot be applied without changing the method.
- Byte cost per token and KV head: FP16 512 B (K + V, 128 dims), INT4 148 B (4-bit codes, fp16 scale / zero per
  64 values, int32 position), so one FP16 token buys about 3.5 INT4 tokens. The most recent 5 frames (TaR queries)
  stay FP16 in both modes.

## Selection in the INT path
Same scores as the FP16 path: TaR (negative cosine to the same patch of the recent frames) and VaN (value norm).
The TaR share of the past budget is the original α converted to past tokens (6K: (0.5·34 − 5) / (34 − 5) = 41 %),
the rest is filled by VaN. Differences: more tokens are kept (byte budget), and already stored tokens are re-scored
from their dequantized values. New tokens are quantized once and never re-quantized.

## Results (4 × RTX 3090 per run, 4 shards)
| Run | Budget | Short | Medium | Long | Avg |
|---|---|---|---|---|---|
| Paper InfiniPot-V (pooling) | 6K | 74.1 | 60.8 | 53.4 | 62.8 |
| Reproduced (pooling, frame budget) | 6K | 74.6 | 61.4 | 52.4 | 62.8 |
| A: FP16 eviction, no pooling (job 110136) | 46 / 34 | 74.4 | 60.7 | 51.4 | 62.2 |
| **B: INT4, no pooling** (job 110137) | 46 / 34 FP16 bytes | 74.4 | 62.4 | 52.7 | **63.2** |
| Paper InfiniPot-V (pooling) | 3K | 73.9 | 57.8 | 51.8 | 61.2 |
| FP16 eviction, no pooling (job 110138) | 23 / 17 | 72.7 | 57.8 | 51.1 | 60.5 |
| **INT4, no pooling** (job 110139) | 23 / 17 FP16 bytes | 74.2 | 60.3 | 53.0 | **62.5** |

B − A = +1.0 (paired: 119 questions fixed, 92 broken, McNemar p = 0.07). Short +0.0 (most short videos fit in one
block and are never compressed), medium +1.8, long +1.2. At the same KV bytes INT4 is 0.4 above the paper's 6K row
(which uses adaptive pooling) and 0.2 below this repository's Full KV (63.4). Mean over questions (short videos that fit in
one block keep everything in both modes): vision tokens kept per head 17.1K (13.7K INT4 + 3.4K FP16) vs 8.3K,
KV 421 MB vs 474 MB, prefill 18.1 s vs 14.5 s, decode 0.22 s vs 0.08 s, peak GPU memory 20.2 vs 20.4 GiB.

At 3K the gain is larger: INT4 − FP16 = +2.0 (158 fixed, 104 broken, McNemar p = 0.001; short +1.6, medium +2.6,
long +1.9). INT4 at 3K is 1.3 above the paper's 3K row and statistically tied with FP16 at 6K (+0.3, p = 0.52), i.e.
the same accuracy with half the KV memory (230 MB vs 474 MB mean). Cost at 3K: 10.5K vs 4.3K vision tokens per head,
prefill 19.0 s vs 15.5 s, decode 0.17 s vs 0.07 s, peak GPU memory 18.7 vs 18.9 GiB.

## Follow-up controls (B > A)

| Run | Short | Medium | Long | Avg | KV (mean) |
|---|---|---|---|---|---|
| B: INT4 6K | 74.4 | 62.4 | 52.7 | 63.2 | 421 MB |
| FP16 with INT4's token count (job 110210) | 74.7 | 62.1 | 52.6 | 63.1 | 966 MB |
| INT4 6K, InfiniPot-V core + random extras (job 110211) | 74.4 | 61.9 | 52.8 | 63.0 | 421 MB |

**Quantization costs nothing measurable.** With the token count matched (16.8K vs 17.1K vision tokens per head),
INT4 and FP16 answer differently on only 62 of 2700 questions (32 vs 30, +0.1, McNemar p = 0.90), while INT4 uses
2.3× less KV memory. The INT4 gain over FP16 eviction comes from keeping more tokens, not from anything else.

**The extra tokens do not need to be chosen by score.** Keeping the InfiniPot-V core (what FP16 eviction keeps) and
filling the rest of the byte budget with random tokens gives 63.0 vs 63.2 with score-ranked extras (61 vs 65
questions, −0.1, p = 0.79); short videos are identical because their candidates fit in the INT4 budget.

## INT2 at the same budgets (jobs 110265, 110266)
| Budget | Mode | KV (mean) | Tokens / head | Short | Medium | Long | Avg |
|---|---|---|---|---|---|---|---|
| 6K | FP16 | 474 MB | 8.3K | 74.4 | 60.7 | 51.4 | 62.2 |
| 6K | INT4 | 421 MB | 17.1K | 74.4 | 62.4 | 52.7 | 63.2 |
| 6K | INT2 | 394 MB | 23.7K | 72.8 | 55.9 | 47.7 | 58.8 |
| 3K | FP16 | 246 MB | 4.3K | 72.7 | 57.8 | 51.1 | 60.5 |
| 3K | INT4 | 230 MB | 10.5K | 74.2 | 60.3 | 53.0 | 62.5 |
| 3K | INT2 | 216 MB | 15.6K | 67.8 | 50.2 | 43.4 | 53.8 |

INT2 keeps about 6.1 tokens per FP16 token (84 B per token and head) but loses badly: −3.4 vs FP16 at 6K
(177 fixed, 269 broken, p = 2e-5) and −6.7 at 3K (p = 1e-12); against INT4 −4.4 and −8.7. Short videos drop too
(their tokens beyond the first block are stored in 2 bits), and 3 of 2700 answers at 3K contain no option letter.
Unlike INT4, 2-bit quantization error outweighs the extra tokens, and more so at the smaller budget, where a larger
share of the cache is quantized.

## Conclusion
At the paper's budgets, storing InfiniPot-V's evicted cache in INT4 instead of FP16 raises Video-MME accuracy at the
same KV bytes (+1.0 at 6K, +2.0 at 3K, the latter p = 0.001), reaches FP16-6K accuracy with the 3K budget, and beats
the paper's pooled InfiniPot-V rows (6K 63.2 vs 62.8, 3K 62.5 vs 61.2). The gain is the larger number of tokens kept:
quantization error is negligible at an equal token count, and which extra tokens are kept beyond InfiniPot-V's own
selection hardly matters. INT2 goes too far: 2-bit error costs more than its extra tokens recover (−3.4 / −6.7 vs
FP16), so 4 bits is the useful precision. Costs: prefill +20–25 %, decode about 2.5× slower (dequantization), peak GPU memory unchanged.

Design of the controls:

| Run | What it separates |
|---|---|
| FP16 with INT4's token count: block 117 / compress 105, 5 recent query frames (`--query_ratio 0.045`) | quantization cost at an equal token set (≈ B − this) |
| INT4 `--compression_method infinipot-v-randextra`: the tokens FP16 eviction keeps, plus random extras | whether the extra 2.5× tokens need to be chosen by score |
