# Quantization error at every stage: FP16, INT4, INT2, OSCAR INT2

OSCAR (arXiv 2605.17757) Figure 2 redone for this repository's setting: Qwen2-VL-7B, the 9 Video-MME videos of
`docs/kv_quant_analysis.md` (22K–46K vision tokens), full KV after prefill, all 28 layers
(`scripts/analysis/analyze_quant_error_stages.py`, figure by `scripts/plotting/plot_quant_error_stages.py`, job 110717, 5 min on one
RTX 3090). Only the vision tokens are quantized; system and question tokens stay FP16.

![quantization error by stage](figures/kv_quant/quant_error_stages.png)

The figure compares the 2-bit variants (FP16 is the reference, error 0; INT4 is in the table below):
- **Baseline INT2**: the default INT path, min-max in groups of 64, keys channel-normalized (INT4 is the same at 4
  bits).
- **Hadamard only**: plain Hadamard rotation (OSCAR's data-free `--method hadamard`), no clipping, per-row INT2 over
  head_dim, key mean subtracted. Added to the analysis after job 110717 and not measured yet; the plot shows it once
  `metrics.json` has the `had2` columns.
- **OSCAR**: `quant_kv.oscar_quantize` with the MLVU-calibrated rotations of `docs/oscar_int2.md`
  (`R_K = U_Q H P_br`, `R_V = U_S H P_br`), per-row clip at 0.96 / 0.92, per-channel key mean subtracted first
  (the default `--kv_quantizer oscar`, the variant that ran the Video-MME evaluations).

Panels: (a) relative MSE `||x̂ − x||² / ||x||²` of the vision keys (solid) and values (dashed); (b) KL(p_FP16 ‖ p_q)
of the question tokens' attention over the whole cache; (c) relative MSE of the attention-block output (AV)W_O. (a)–(c) use each layer's clean FP16 inputs. (d) relative MSE of the question tokens' hidden states after each
decoder layer, with the quantized cache used in every layer of one forward pass, so errors propagate. Points are means
over the 9 videos.

| Mean over layers | INT4 | INT2 | OSCAR INT2 | INT2 / OSCAR |
|---|---|---|---|---|
| (a) key relative MSE | 0.0029 | 0.072 | 0.059 | 1.2× |
| (a) value relative MSE | 0.0094 | 0.238 | 0.126 | 1.9× |
| (b) KL(p_FP16 ‖ p_q) | 0.0049 | 0.162 | 0.096 | 1.7× |
| (c) post-W_O relative MSE | 0.00029 | 0.077 | 0.014 | 5.6× |
| (d) hidden-state relative MSE | 0.00027 | 0.025 | 0.011 | 2.4× |

- OSCAR's gain grows along the chain. At the cache it barely helps the keys (0.059 vs 0.072) and halves the value
  error. The attention scores differ little in layers 0–13 (KL 0.080 vs 0.087) but OSCAR halves the KL in layers
  14–27 (0.11 vs 0.24), where INT2's key noise blows up. At the block output OSCAR stays near 0.013–0.015 in both
  halves while INT2 rises from 0.027 to 0.128 (≈ 0.5 in layers 25–26).
- Propagated through the network, INT2's hidden-state error ends at 0.064 after the last layer, OSCAR's at 0.011.
- INT4 is 1–2 orders of magnitude below both 2-bit variants at every stage (hidden-state error 0.0003–0.0005), which
  is why INT4 matches FP16 at equal tokens while OSCAR INT2 still costs 0.5–1.4 points (`docs/oscar_int2.md`).
- Key relative MSE is close to 0 in layers 0 and 27 for every mode because the shared key offset from `k_proj`'s
  bias holds almost all the key energy there; the attention metrics (b)–(c) are what show the damage.

Differences from OSCAR's figure: Qwen2-VL-7B on Video-MME instead of Qwen3-4B-Thinking on AIME; the comparison is
baseline INT2 / Hadamard only / OSCAR (no clip-only curve); one question
per video, the prefill itself unquantized (only the question tokens see the quantized cache).

```bash
sbatch scripts/analysis/analyze_quant_error_stages.sbatch   # ROT_DIR defaults to results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096
```
