# KV activations under rotation and quantization (Qwen2-VL-7B, Video-MME)

![rotations](figures/oscar_kv3d/rotations_06_long_L1_H0.png)

**Figure 1.** Key and value activations of Qwen2-VL-7B (layer 1, KV head 0, 256 vision tokens of a long Video-MME
video). Left: raw. Middle: Hadamard rotated. Right: OSCAR rotated (per-channel key centering, calibrated rotation,
per-token clipping). The `k_proj` bias adds a shared offset to every key (outlier channels up to 42). Hadamard
rotation spreads this offset over the channels but does not remove it. Centering removes it, and OSCAR's rotation
makes the keys uniform (max 2.8).

![quantized](figures/oscar_kv3d/quantized_06_long_L27_H0.png)

**Figure 2.** Dequantized keys and values and their absolute error (layer 27). INT4 and INT2 use per-group min-max
quantization (group 64, per-channel key normalization). OSCAR uses one group per token after rotation. INT2 key
error is concentrated in the outlier channels. OSCAR spreads it evenly over channels.

| SQNR (dB) | K L1 | K L14 | K L27 | V L1 | V L14 | V L27 |
|---|---|---|---|---|---|---|
| INT4 | 41.4 | 24.2 | 24.5 | 20.3 | 19.5 | 20.8 |
| INT2 | 27.4 | 10.2 | 10.5 | 6.2 | 5.5 | 6.8 |
| OSCAR INT2 | 27.8 | 11.1 | 11.5 | 9.0 | 9.2 | 8.9 |
| OSCAR INT4 | 38.3 | 21.2 | 21.6 | 16.0 | 16.6 | 15.6 |

At 2 bits, OSCAR improves value SQNR by 2–4 dB and key SQNR by up to 1 dB over INT2. At 4 bits it is 3–4 dB below
INT4.

Notes: SQNR is the mean over 3 videos (short, medium, long), head 0, 4000 sampled tokens. OSCAR INT4 was computed
offline only; it was not run end to end. Other layers and videos: `docs/figures/oscar_kv3d`, `results/oscar_kv3d`.

```bash
python scripts/plotting/plot_kv_3d.py --samples results/kv_quant_analysis_oscar \
    --rotations results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096 --out docs/figures/oscar_kv3d
```
