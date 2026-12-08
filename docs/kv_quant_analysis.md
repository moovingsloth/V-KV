# Why INT4 KV storage helps and INT2 hurts: quantization error on real Video-MME caches

Measured on Qwen2-VL-7B, paper sampling, 9 Video-MME videos (3 short, 3 medium, 3 long; 22K–46K vision tokens), all
28 layers. After a full-KV prefill, the question tokens attend once while a hook compares their attention against the
FP16 cache (`scripts/analysis/analyze_kv_quant.py`, figures by `scripts/plotting/plot_kv_quant.py`, job 110338). Quantization uses the
exact `quant_kv` routines: asymmetric min-max in groups of 64, keys normalized per channel first.

## 1. Keys have outlier channels; channel normalization removes them
![distributions](figures/kv_quant/distributions_06_long.png)

Raw keys have a few channels up to 30–400 in magnitude (kurtosis 19 in layer 1, 66 in layer 27), so a min-max group
spends most of its levels on the outliers. Per-channel normalization makes keys near-Gaussian (kurtosis ≈ 3).
Values have no outlier channels (kurtosis 3.5–5.3).

## 2. Two fewer bits cost about 12–14 dB of SQNR
![sqnr](figures/kv_quant/sqnr_by_layer.png)

| SQNR (dB, mean over layers) | key raw | key normalized | value |
|---|---|---|---|
| INT4 | 17.7 | **27.5** | **20.3** |
| INT2 | 4.1 | 13.5 | 6.3 |

Normalization adds about 10 dB to keys at either width. At INT4 the noise power is 0.2 % (keys) and 0.9 % (values)
of the signal; at INT2 it is 4.5 % and 23 %.

## 3. Key error is what breaks attention
![attention](figures/kv_quant/attention_error.png)

With every token kept, quantization changes the attention output by:

| | K only | V only | K + V | KL(p‖p̂) | top-64 attended tokens unchanged |
|---|---|---|---|---|---|
| INT4 | 1.0 % | 0.36 % | **1.1 %** | 0.0049 | 84 % |
| INT2 | 24 % | 3.1 % | **26 %** | 0.16 | 41 % |

Value noise averages out over the many attended tokens. Key noise enters the logits `q·k` and is amplified by the
softmax, so attention moves to the wrong tokens: at INT2 more than half of the 64 most attended vision tokens change,
KL is 33× INT4's, and the error grows in the last layers (≈ 1.0 relative error at layer 26).

## 4. At equal bytes, INT4 trades almost no noise for 2.8× attention coverage; INT2 does not
![equal bytes](figures/kv_quant/equal_bytes.png)

Same KV bytes as the paper's budgets. FP16 keeps N vision tokens, INT4 3.46 N and INT2 6.10 N, ranked by value norm
(the VaN half of InfiniPot-V). The hatched part of each bar is the error of the same tokens kept in FP16 (pure
eviction error); the rest is quantization noise.

| Budget | Mode | Output error vs full KV | eviction part | added by quantization | full-cache attention on kept tokens |
|---|---|---|---|---|---|
| 6K | FP16 N | 0.285 | 0.285 | – | 20 % |
| 6K | INT4 3.5N | **0.146** | 0.143 | **0.003** | 56 % |
| 6K | INT2 6.1N | 0.275 | 0.090 | 0.185 | 70 % |
| 3K | FP16 N | 0.333 | 0.333 | – | 11 % |
| 3K | INT4 3.5N | **0.232** | 0.232 | **0.000** | 32 % |
| 3K | INT2 6.1N | 0.294 | 0.159 | 0.135 | 52 % |

- INT4: keeping 3.5× the tokens almost triples the attention mass that survives eviction, and quantization adds
  nothing measurable. This is the equal-token result of the full runs (63.2 vs 63.1) seen from inside the model.
- INT2: it keeps even more tokens and has the smallest eviction error, but 2-bit noise adds back 0.14–0.19, so the
  total is no better than FP16.
- Short videos: at 6K INT4 keeps every token (error 0.01), whereas INT2 stores them in 2 bits and has a larger error
  than FP16 (0.27 vs 0.20). This matches short accuracy: INT4 = FP16 (74.4), INT2 below (72.8).

## 5. Error size alone does not explain INT2's accuracy
![accuracy vs error](figures/kv_quant/accuracy_vs_error.png)

FP16 and INT4 line up with the equal-byte error, but INT2 lies far below the trend: at 6K its error is close to FP16's
(0.275 vs 0.285) yet accuracy is 3.4 points lower, and at 3K it is 6.7 lower. The two errors differ in kind.
Eviction removes low-attention tokens, and the model still attends correctly to what remains. INT2 key noise moves the
attention itself (41 % top-64 overlap, KL 0.16) in every layer, so later layers receive corrupted inputs. This analysis
measures each layer on clean inputs, so it is a lower bound on INT2's damage in a real forward pass, where errors
compound over 28 layers.

## Caveats
- 9 videos and the first question of each; per-layer measurements with clean inputs.
- Equal-byte selection uses value norm only (no TaR); the full runs use TaR + VaN.
- The recent-frame FP16 part and quantization-statistics overhead of the real INT path are not modelled here.
