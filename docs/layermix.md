# Layer-wise mixed-precision KV (layermix)

Question (캡스톤 연구, 2026-11-17): with the same mean of 3 bits per KV element, does giving 4 bits to the layers that
attend farther than a linear fit predicts ("red") and 2 bits to the others ("blue") raise long-video accuracy?

## What the code does

`--kv_bits mixed --layer_bits <json> --kivi_group_size 64 --oscar_rotation_dir <dir>` (or `--high_bit_layers
1,2,... --high_bits 4 --low_bits 2`) gives every KV head of a decoder layer the layer's bit width and expands it to the
`[layers, kv heads]` matrix of head-wise mixed precision (`quant_kv.HeadMixKVCache`, docs/headmix.md). Formats follow
the project rule "2-bit is OSCAR" (캡스톤 연구, 2026-11-17): 4-bit layers KIVI g64 (residual 128), 2-bit layers OSCAR
with the rotations / clip (0.96 / 0.92) / centered keys of the INT2 OSCAR baseline 117433 and of headmix. This is the
default of `--mixed_2bit_quantizer` (`oscar`); `scripts/submit_layermix_eval.sh` does not pass that flag. The option
`--mixed_2bit_quantizer kivi` (2-bit layers in KIVI too) stays in the code for ablations but is not used by layermix.

Since every layer has one width, each layer is the plain `QuantKVLayer` of a uniform INT4 KIVI or INT2 OSCAR cache.
Budgets are those of the uniform INT runs: the FP16-equivalent byte cap (`BLOCK_SIZE=46 / COMPRESS_FRAMES=34`, "6K") is
split evenly over the 28 layers, so a 2-bit layer keeps about twice as many tokens as a 4-bit layer in the same bytes,
and all-4 / all-2 layer bits reproduce `--kv_bits 4 --kv_quantizer kivi` / `--kv_bits 2 --kv_quantizer oscar` exactly
(tests/test_layermix.py).

`--durations long` (Video-MME) keeps only those durations before sharding; accuracy.json then reports only them.

## Conditions (configs/layermix/*.json; 14 layers at 4 bits, mean 3.0)

| file | 4-bit layers |
|---|---|
| red4_blue2.json | 1 2 3 4 5 6 7 8 9 10 11 14 22 24 (red) |
| blue4_red2.json | 0 12 13 15 16 17 18 19 20 21 23 25 26 27 (blue; reverse control) |
| rand4_seed0.json | 0 1 4 5 8 10 12 13 16 19 21 22 23 27 (`numpy.random.default_rng(0).choice(28, 14, replace=False)`) |
| rand4lo_seed0.json | 2-bit OSCAR layers 7 13 16 21 (`sorted(numpy.random.default_rng(0).choice(28, 4, replace=False))`), other 24 layers 4-bit KIVI g64, mean 3.7143 bits (2026-11-19, random control of long4lo/short4lo/first4lo/last4lo, long only) |

Source of red / blue: box `/workspace/infinipot-v/figures/attn_tokenpos_20261117/avg_attn_dist_heads_slot01_mlvu.npy`
(MLVU needle video, [28 layers, 28 heads, 256 bins]): head mean, per-layer curve minus its linear fit, bin mean; top 14
= red. Selected on MLVU, evaluated on Video-MME.

Baselines: all-4 INT4 KIVI g64 6K pooling-on = job 117397
(`/data/dlehddnjs245/projects/InfiniPot-V-wt/kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/vmmefull_q2_int4_kivi_g64_6k_pool_0923788_m`,
commit 0923788; short 0.7433, long 0.5356). All-2 INT2 OSCAR 6K pooling-on = job 117433
(`/data/dlehddnjs245/projects/InfiniPot-V-wt/kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/vmmefull_q2_int2_oscar_6k_pool_0923788_m`,
commit 0923788, same rotations / clip; short 0.7356, medium 0.6211, long 0.5156, mean 0.6241). Both are reused, not
rerun; `CONDS=all2` (INT2 OSCAR, 6 jobs) and `CONDS=all4` exist only to rerun them on this commit if ever needed.

Adaptive selection (2026-11-24): instead of a fixed list, `--layer_bits_adaptive probe_topk|probe_cap|dist_topk
--adaptive_budget_low_layers K` picks the 2-bit layers per video at its first compression (docs/adaptive_layer_bits.md;
conditions `ada_<method>_lo<K>` of scripts/submit_layermix_eval.sh).

## Running on seraph

```
EXPECTED_SHA=<sha> DRY_RUN=1 bash scripts/submit_layermix_eval.sh      # shard table + commands
EXPECTED_SHA=<sha> TEST_ONLY=1 bash scripts/submit_layermix_eval.sh    # sbatch --test-only per shard
EXPECTED_SHA=<sha> bash scripts/submit_layermix_eval.sh                # main set: 3 conds x (4 long + 2 short) = 18 1-GPU jobs
EXPECTED_SHA=<sha> CONDS=all2 bash scripts/submit_layermix_eval.sh     # uniform INT2 OSCAR (6 jobs; not needed, = 117433)
$PYTHON_BIN scripts/layermix_shards.py                                 # which videos / questions each shard has
$PYTHON_BIN scripts/layermix_summary.py <OUTPUT_DIR> --baseline all4=<117397 run dir> --baseline all2=<117433 run dir>
```

Job names are `lmix-<sha>-<cond>-<split>-<i>of<N>`: a queued job of the same name is skipped, jobs of another commit
are not (the d7dcf11 jobs 123525-123527 were submitted with 2-bit KIVI and must be cancelled, not released).

Each shard is an independent 1-GPU job (`--array=<i>` of `scripts/eval_ovu_slurm.sbatch`, `TOTAL_SHARDS=N`) writing
`<OUTPUT_DIR>/Qwen2-VL-7B-Instruct/layermix_<cond>_vmme<split>_6k_pool_<sha>/shards/shard_XX_of_NN/results.json`; the
last shard of a run merges it, and `layermix_summary.py` merges any complete run left. Metrics per (condition, split):
accuracy, latency (mean `inference_time` = prefill + decode per question), mean prefill, peak GPU memory (max
allocated / reserved), decode tokens/s and questions per GPU-hour.

Runtime estimate (from 117397, same settings, INT4 KIVI, 1 GPU per shard): summed `inference_time` long 6.68 h,
short 2.47 h per 900 questions; wall / inference = 1.044 over its 4 shards (16.03 h / 15.36 h). So a long shard of
225 questions ~1.75 h, a short shard of 450 questions ~1.3 h, before the 2-bit layers' larger token count
(about 2x tokens in half of the layers; expect up to ~+25 %). Time limit 6 h.
