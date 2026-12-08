# OSCAR INT2 KV storage at the paper's budgets (Video-MME, Qwen2-VL-7B)

Question: can [OSCAR](https://arxiv.org/abs/2605.17757) (offline spectral covariance-aware rotation, `third_party/OSCAR`)
make 2-bit KV storage work in InfiniPot-V, where the default INT2 (min-max in groups of 64, key channel
normalization) lost 3.4 / 6.7 points to FP16 eviction (`docs/int4_vs_fp16_eviction.md`)?
1. Equal tokens: FP16 InfiniPot-V eviction with the kept past tokens quantized by OSCAR (what does 2-bit cost?).
2. Equal bytes: INT2 storage with OSCAR, about 6.1 tokens per FP16 token (does the token count pay for it?).

## Setup
Same as the `cmp_*` runs of `docs/int4_vs_fp16_eviction.md`: Qwen2-VL-7B-Instruct, Video-MME without subtitles
(2700 questions), paper sampling, α = 0.5, r = 0.125, no pooling, budgets 46 / 34 (6K) and 23 / 17 (3K) frames,
5 / 2 recent frames in FP16, 4 × RTX 3090 per run.

- **Rotations**: `scripts/calibration/oscar_calibrate.py` records post-M-RoPE Q / K / V of 8 MLVU videos (one per task; not
  Video-MME), about 4.4K tokens per video and layer (34.9K in total), and runs the submodule's
  `compute_kv_rotation.py --method qqt_sst --composition r_h_pbr`: keys `R_K = U_Q H P_br` (query covariance),
  values `R_V = U_S H P_br` (attention-weighted value covariance), per layer.
- **Quantizer** (`quant_kv.oscar_quantize`, a PyTorch port of OSCAR's SGLang kernels): rotate, clip each row at its
  96 % (K) / 92 % (V) quantile of |x|, min-max INT2 over the whole head_dim with fp32 scale / zero point.
  84 B per token and KV head, the same as the default INT2, so equal-byte runs keep the same number of tokens.
- **Equal tokens** (`--kv_bits 16 --fake_quant_bits 2`): `kvcache_utils.process_kv_cache` unchanged; after every
  compression the kept tokens older than the recent frames go through quantize -> dequantize once (simulation;
  later scores see the dequantized values, as in the INT path).

## OSCAR as published collapses on Qwen2-VL; centering the keys fixes it
Attention error of the question tokens over real caches (`scripts/analysis/analyze_kv_quant.py --oscar_rotation_dir`, 9 Video-MME
videos, all 28 layers, each layer measured on clean FP16 inputs):

| | INT4 | INT2 (default) | OSCAR | **OSCAR + key centering** |
|---|---|---|---|---|
| key SQNR (dB) | 27.5 | 13.5 | 8.1 | **14.4** |
| value SQNR (dB) | 20.3 | 6.3 | 9.0 | **9.0** |
| attention output error (K + V) | 0.011 | 0.264 | 0.369 | **0.104** |
| KL(p‖p̂) | 0.005 | 0.162 | 0.790 | **0.096** |
| top-64 attended tokens unchanged | 84 % | 41 % | 27 % | **43 %** |
| equal bytes 6K: total error (FP16 0.285) | 0.146 | 0.275 | 0.359 | **0.139** |
| equal bytes 3K: total error (FP16 0.333) | 0.232 | 0.294 | 0.361 | **0.188** |

Qwen2's `k_proj` has a bias, so every key carries the same large per-channel offset: the mean holds 94 % (layer 1)
to 100 % (layer 27) of the key energy. OSCAR quantizes each token row on its own 2-bit grid, which this shared
offset fills, so the token-specific part is lost. On a 9-question smoke run, OSCAR as published answered nothing (empty or
garbage output). The models OSCAR was validated on (Qwen3, with QK-norm and no k bias) do not have this offset.
Subtracting the per-channel key mean before the rotation (one fp16 vector per layer and head, fixed at the first
compression and counted in the KV bytes, like the default INT2's key statistics) brings the key SQNR from 8 to 14 dB
and the KL from 0.79 to 0.10. This is the default of `--kv_quantizer oscar` (`--no_oscar_center_keys` turns it off);
all runs below use it. On key samples, centered OSCAR and a centered plain Hadamard rotation have the same SQNR
(20.2 vs 20.8 dB in layer 1); the calibrated rotation is not what fixes the keys.

## Results (Video-MME, 2700 questions)
| Budget | Run | Short | Medium | Long | Avg | Vision tokens / head | KV (mean) |
|---|---|---|---|---|---|---|---|
| 6K | FP16 eviction (110136) | 74.4 | 60.7 | 51.4 | 62.2 | 8.3K | 452 MB |
| 6K | INT4 (110137) | 74.4 | 62.4 | 52.7 | **63.2** | 17.1K | 401 MB |
| 6K | INT2 default (110265) | 72.8 | 55.9 | 47.7 | 58.8 | 23.7K | 375 MB |
| 6K | OSCAR, equal tokens (110660) | 74.1 | 56.3 | 51.8 | 60.7 | 8.3K | 181 MB if stored |
| 6K | **OSCAR INT2, equal bytes** (110662) | 73.6 | 60.6 | 53.0 | **62.4** | 23.7K | 375 MB |
| 3K | FP16 eviction (110138) | 72.7 | 57.8 | 51.1 | 60.5 | 4.3K | 234 MB |
| 3K | INT4 (110139) | 74.2 | 60.3 | 53.0 | **62.5** | 10.5K | 219 MB |
| 3K | INT2 default (110266) | 67.8 | 50.2 | 43.4 | 53.8 | 15.6K | 206 MB |
| 3K | OSCAR, equal tokens (110661) | 72.4 | 57.9 | 49.8 | 60.0 | 4.3K | 80 MB if stored |
| 3K | **OSCAR INT2, equal bytes** (110663) | 74.4 | 58.6 | 50.9 | **61.3** | 15.6K | 206 MB |

Paired differences (questions fixed / broken, exact McNemar):

| Comparison | 6K | 3K |
|---|---|---|
| OSCAR equal tokens − FP16 | −1.4 (90 / 129, p = 0.010) | −0.5 (112 / 125, p = 0.44) |
| OSCAR equal bytes − FP16 | +0.2 (148 / 143, p = 0.82) | +0.8 (192 / 171, p = 0.29) |
| OSCAR equal bytes − INT2 default | **+3.6** (235 / 138, p = 6e-7) | **+7.5** (406 / 204, p = 2e-16) |
| OSCAR equal bytes − INT4 | −0.8 (95 / 117, p = 0.15) | −1.2 (105 / 138, p = 0.040) |

- **Equal tokens:** 2-bit OSCAR is not free like INT4 (INT4 at an equal token count: +0.1, p = 0.90). At 6K it
  costs 1.4 points (p = 0.01, mostly medium −4.4); at 3K −0.5 is within noise. The cache would take 2.5–2.9× less
  memory (181 vs 452 MB, 80 vs 234 MB).
- **Equal bytes:** OSCAR fixes INT2 (+3.6 / +7.5 over the default INT2, no answers without an option letter) and is
  on par with FP16 eviction (+0.2 / +0.8, not significant): about 2.9× / 3.7× the vision tokens make up for the
  2-bit error. It does not beat INT4, which stays the best use of the same bytes (−0.8 n.s. at 6K, −1.2 p = 0.04 at
  3K).
- The layer-wise analysis put centered OSCAR slightly below INT4 in error at equal bytes (0.139 vs 0.146, 0.188 vs
  0.232). Accuracy does not follow, as with the default INT2 in `docs/kv_quant_analysis.md`: 2-bit key noise
  shifts attention in every layer (KL 0.10 vs 0.005 for INT4), and the errors compound over 28 layers, which the
  per-layer measurement on clean inputs does not capture.
- Cost: prefill 20.3 / 20.8 s (FP16 14.5 / 15.5 s, INT4 18.1 / 19.0 s), decode 0.28 / 0.21 s per answer, close to the
  default INT2. Each full run took 4 h on 4 RTX 3090s (equal-token runs 3.3–3.6 h).

## Conclusion
OSCAR as published does not transfer to Qwen2-VL: per-row INT2 after rotation is dominated by the shared key offset
from `k_proj`'s bias, and the model stops answering. With per-channel key centering added, OSCAR is the first INT2
variant here that works. At equal bytes it reaches FP16-eviction accuracy with 2.9–3.7× the tokens, 3.6–7.5 points
above the default INT2, but it stays 0.8–1.2 points below INT4, so 4 bits remain the better use of the same bytes.
The remaining gap is 2-bit key error, not the token count. Directions it suggests: mixed precision (INT4 for the
InfiniPot-V core, centered OSCAR INT2 for extra tokens) or OSCAR's Lloyd-Max variant for keys.

## Reproduce
```bash
sbatch scripts/calibration/oscar_calibrate.sbatch     # rotations -> results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096, analysis, smoke
bash scripts/eval/submit_oscar_videomme.sh oscar_fq2_6kf oscar_fq2_3kf oscar_int2_6kf oscar_int2_3kf
```
