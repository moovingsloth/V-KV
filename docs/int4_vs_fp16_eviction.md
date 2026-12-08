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

## Same tokens as FP16, stored in INT4 (`--kept_kv_bits 4`, jobs 110350–110353)
Question: what happens if InfiniPot-V is left exactly as it is (same blocks, budget, TaR + VaN, adaptive pooling, so
the same tokens are kept) and the kept FP16 tokens are simply stored in INT4? Each kept vision token is quantized
once, when a compression first keeps it (same quantizer as above: groups of 64, fp16 scale / zero, per-channel key
normalization), and the last block is quantized before the question, so the whole video KV is INT4 at decode;
system and text tokens stay FP16. Later compressions score the dequantized values. Simulated: the DynamicCache holds
the dequantized values that the attention over a real INT4 cache would see; KV MB counts 144 B per token and head.

| Run | Budget | Short | Medium | Long | Avg | Δ vs FP16 | fixed / broken | p | KV (mean) |
|---|---|---|---|---|---|---|---|---|---|
| FP16, pooling (paper setting, 110007) | 6K | 74.6 | 61.4 | 52.4 | 62.8 | | | | 474 MB |
| **INT4 kept tokens, pooling** (110350) | 6K | 74.7 | 60.8 | 53.8 | **63.1** | +0.3 | 47 / 40 | 0.52 | 134 MB |
| FP16, pooling (109532) | 3K | 72.9 | 57.9 | 52.1 | 61.0 | | | | 246 MB |
| **INT4 kept tokens, pooling** (110351) | 3K | 73.4 | 58.4 | 53.2 | **61.7** | +0.7 | 63 / 43 | 0.06 | 70 MB |
| A: FP16, no pooling (110136) | 6K | 74.4 | 60.7 | 51.4 | 62.2 | | | | 474 MB |
| **INT4 kept tokens, no pooling** (110352) | 6K | 74.2 | 60.4 | 51.3 | **62.0** | −0.2 | 40 / 45 | 0.66 | 134 MB |
| FP16, no pooling (110138) | 3K | 72.7 | 57.8 | 51.1 | 60.5 | | | | 246 MB |
| **INT4 kept tokens, no pooling** (110353) | 3K | 72.6 | 58.8 | 50.4 | **60.6** | +0.1 | 45 / 43 | 0.92 | 70 MB |

**Quantizing InfiniPot-V's kept tokens to INT4 costs no accuracy** at either budget, with or without pooling
(Δ −0.2 to +0.7, no p below 0.05; 85–106 of 2700 answers change, in both directions), and cuts the KV cache to
0.28× (474 → 134 MB at 6K, 246 → 70 MB at 3K). Prefill +0.5–1.4 s, decode unchanged, peak GPU memory unchanged
(20.4 / 18.9 GiB, weights dominate). The pooling gain carries over (+1.1 over INT4 without pooling at both budgets).

The same bytes spent on more INT4 tokens (B above) remain better: against INT4 with the kept tokens and no pooling,
B is +1.2 at 6K (122 vs 90, p = 0.03) and +1.9 at 3K (167 vs 115, p = 0.002), at 3.1–3.3× the KV bytes. So INT4
offers two uses of the saved memory: keep InfiniPot-V's accuracy at 0.28× the KV, or keep the KV and gain 1–2 points.

## 12K budget (jobs 111182–111184)
Twice the 6K frame budget: block 92 / compress 68 frames, no pooling, otherwise the setting above. Peak GPU memory
20.4 GiB, as at 6K (weights and one block's activations dominate).

| Run | Short | Medium | Long | Avg | Δ vs FP16 | fixed / broken | p | Vision tok/head | KV (mean) |
|---|---|---|---|---|---|---|---|---|---|
| FP16 | 74.7 | 61.3 | 52.1 | 62.7 | | | | 14.4K | 828 MB |
| INT4 (same tokens, `--kept_kv_bits 4`) | 74.4 | 60.8 | 52.1 | 62.4 | −0.3 | 29 / 36 | 0.46 | 14.4K | 234 MB |
| INT4 (FP16 budget, `--kv_bits 4`) | 74.4 | 62.0 | 52.6 | 63.0 | +0.3 | 71 / 63 | 0.55 | 26.7K | 755 MB |

INT4 with FP16's tokens is again lossless at 0.28× the KV. The gain from spending FP16's budget on more INT4 tokens
shrinks with the budget (3K +2.0, 6K +1.0, 12K +0.3): at 12K FP16 already keeps 14.4K tokens per head and is 0.7
below Full KV (63.4).

## Figures
`scripts/plotting/plot_fp16_vs_int4.py` (PNG and PDF). Memory is the KV cache. FP16 and INT4 use the paper setting with
adaptive pooling, the better of the two settings. INT4 (FP16 budget) gets the same KV memory budget as FP16 and
therefore keeps more tokens; it runs without pooling, which the INT path does not support. INT4 memory is computed
from its INT4 storage size. Table deltas are paired against FP16 with pooling (INT4 (FP16 budget): 3K +1.6,
p = 0.02; 6K +0.4, p = 0.59). The figure also shows INT2 (FP16 budget), no pooling (3K 53.8, 6K 58.8; see above).
Second figure: INT4 (FP16 budget) at 3K (230 MB) with the tokens beyond the InfiniPot-V core chosen by InfiniPot-V
(TaR + VaN) or at random (run in the eviction-int4-int2-quantization worktree), below the FP16 3K baseline. Paired vs FP16 with
pooling: InfiniPot-V +1.6 (p = 0.02), random +0.8 (p = 0.26).

Memory figures (`fp16_vs_int4_memory_3k`, `_6k`), one per budget with one point per method (only 3K and 6K were
measured, so the budgets are not joined by lines): every method without adaptive pooling, the one setting all of
them were run in. Color = quantizer; square = FP16's tokens (moves left of FP16), triangle = FP16's memory budget
(stays at FP16's memory, moves up or down).
INT2 + OSCAR is key-centered OSCAR from the 2bit-quantization-submodule worktree (`cmp_oscar_fq2_*`: FP16's tokens
in INT2, memory counted with every vision token in INT2 (39 / 75 MB); `cmp_oscar_int2_*`: FP16 budget). Paired vs FP16 without
pooling: INT4 3K +0.1 / 6K −0.2; INT2 + OSCAR 3K −0.5 (p = 0.44) / 6K −1.4 (p = 0.01); INT2 + OSCAR (FP16 budget)
3K +0.8 (p = 0.29) / 6K +0.2 (p = 0.81); INT4 (FP16 budget) +2.0 / +1.0; INT2 (FP16 budget) −6.7 / −3.4.

![Accuracy vs KV memory, 3K and 6K joined](figures/fp16_vs_int4_memory.png)
![Accuracy vs KV memory, 3K](figures/fp16_vs_int4_memory_3k.png)
![Accuracy vs KV memory, 6K](figures/fp16_vs_int4_memory_6k.png)
![Accuracy vs KV memory, 12K](figures/fp16_vs_int4_memory_12k.png)

Efficiency figure (`fp16_vs_int4_efficiency`): the same runs in one chart, quantized methods on the x axis, FP16 = 1 as the red dashed baseline, one bar per
metric relative to FP16 (the mean
of the 3K and 6K ratios; ↓ / ↑ = lower / higher is better); every INT run here has FP16's memory budget. Per budget
the ratios agree within 0.06 except decode (INT4 2.31 / 2.79, INT2 4.01 / 3.44, INT2 + OSCAR 2.89 / 3.53 at 3K / 6K).
Compression ratio = FP16 size of the cached tokens (57344 B per token over all layers, K and V) / actual KV bytes,
with the recent FP16 frames, the system tokens and the quantization metadata counted: INT4 2.63 / 2.33, INT2 and
INT2 + OSCAR 4.16 / 3.46 (3K / 6K; nominal 3.5× and 6.1× per quantized token).
Mean prefill time (vision encoder, block prefill and compressions) or decode time (the whole
answer) per question. INT4 and INT2 + OSCAR with FP16's tokens are left out: their quantization is simulated on an FP16 cache, so their
latency is FP16 latency, not that of INT storage. The FP16-budget runs store INT4 / INT2 and dequantize tile by tile in PyTorch without a fused kernel,
which makes decode 2.2–4× slower than FP16 (3K: FP16 74 ms, INT4 171, INT2 + OSCAR 214, INT2 297; 6K: 78, 218, 275,
268) and prefill 3–6 s longer. Throughput is questions per minute on one RTX 3090
(total inference time, video loading excluded; answers are one option letter, so tokens per second would say nothing):
FP16 3.85 / 4.11 (3K / 6K), INT4 3.13 / 3.28, INT2 2.92 / 2.98, INT2 + OSCAR 2.86 / 2.92. Peak GPU memory
(max over questions) is nearly the same for all (3K 18.9 vs 18.7 GiB, 6K 20.4 vs 20.1):
15.45 GiB are weights, and the peak comes while the first block is prefilled, before any compression, at the same
FP16 block budget for every method. The INT runs also upload the video pixels block by block (low-memory prefill)
while FP16 holds them on the GPU, which accounts for part of the 0.2 GiB.

![Efficiency: prefill, decode, throughput, peak GPU memory](figures/fp16_vs_int4_efficiency.png)

Projected efficiency with a fused dequantize-attention kernel (`fp16_vs_int4_efficiency_projected`, table
`fp16_vs_int4_efficiency_projected_table`; an estimate from a naive model in `project_fused`, not a measurement):
- Decode is memory bound. Per step it reads the weights (16.6 GB) and the KV cache; a fused kernel reads the INT KV
  directly, so only the KV share (2–3 % of the bytes) changes, by the INT / FP16 KV bytes with +25 % for in-kernel
  dequantization. Decode returns to 1.00× FP16 (measured 2.6–3.7×, which is the unfused tile-by-tile dequantization).
- Prefill keeps the cost of attending to 2.5–3.7× more tokens: the LLM share of FP16 prefill is scaled by its FLOPs
  (14 GFLOP per token for the linear layers, 4 · 3584 · 28 FLOP per token and attended token; the vision encoder,
  5.4 GFLOP per token, is unchanged), plus the quantization cost measured by the simulated same-token runs
  (+0.5–2.1 s). Prefill stays at 1.20–1.38× and throughput at 0.73–0.83×: at the FP16 memory budget the slowdown
  comes from the extra tokens, not from dequantization.
- Compression ratio and peak GPU memory are set by the format and the budget and stay as measured.
With FP16's tokens instead (INT4 at 0.28× the KV), the same model gives decode 0.98–0.99× and prefill 1.03–1.09×
(the simulated runs' quantization cost).

![Projected efficiency with a fused INT kernel](figures/fp16_vs_int4_efficiency_projected.png)
![Measured vs projected efficiency](figures/fp16_vs_int4_efficiency_projected_table.png)
![INT4 (FP16 budget) at 3K: InfiniPot-V vs random extra tokens](figures/fp16_vs_int4_extra.png)
![FP16 vs INT4: table](figures/fp16_vs_int4_table.png)

Per video length, every method without pooling (the runs of the memory figures; best average per budget in bold):

![Accuracy by video length](figures/fp16_vs_int4_duration_table.png)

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
