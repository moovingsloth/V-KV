# Quantization only, conditions A and B (equal tokens)

Two more conditions on top of the equal-token quantization-only runs (docs/quantonly.md, commit c86fd3a / 35f927c,
branch exp/quantonly-tokmatch-1117, PR #60), proposed by 캡스톤 연구 from the MLVU needle attention maps
(2026-11-18: system tokens take 23-73 % of the question heads' attention probability from layer 4 on, the values of
late layers carry most of the output contribution). Approved for submission by Dongwon 2026-11-18 10:47 KST
("제출 허용한다.").

Everything else is the c86fd3a setting: Video-MME long and short, Qwen2-VL-7B, exactly the tokens the FP16
InfiniPot-V 6K pooling-on reference keeps (job 121800, replayed with `--force_keep_indices_from`), question / answer KV
FP16, `--answer_mode reason --max_new_tokens 512 --min_new_tokens 128`, attention sparsity on, 6 long + 4 short shards
per condition, one GPU per shard, 8 h limit.

| condition | keys | values | system tokens (positions 0 .. sys_len-1) |
|---|---|---|---|
| tok-all2 (baseline, c86fd3a, not rerun) | INT2 OSCAR | INT2 OSCAR | all FP16 |
| tok-all4 (baseline, c86fd3a, not rerun) | INT4 KIVI g64 | INT4 KIVI g64 | all FP16 |
| **A: tok-all2-sys0fp16** | INT2 OSCAR | INT2 OSCAR | **position 0 FP16, 1 .. sys_len-1 INT2 OSCAR** |
| **B: tok-all2-v4l14to27** | INT2 OSCAR | **layers 14-27 INT4 KIVI g64**, layers 0-13 INT2 OSCAR | all FP16 |

## Important: what A changes relative to tok-all2

In the existing INT caches (quant_kv.py, every condition of docs/quantonly.md) **all system tokens are already FP16**
(the layout is `[system tokens FP16 | stored INT past | recent frames + question FP16]`). So "all INT2 + the first
system token FP16" is not "tok-all2 plus something": it is tok-all2 with the system tokens 1 .. sys_len-1 *also*
quantized to INT2. A vs tok-all2 measures the cost of quantizing the rest of the system prompt while the first token
(the attention sink, `<|im_start|>`) stays FP16. sys_len = the tokens up to and including `<|vision_start|>`
(qwen_inference_ovu.py `system_size`; 15 here: `system_tokens` is 15 in all 900 rows of the c86fd3a tok-all2 long run). To isolate the effect of the sink
token itself, the matching control is `--sys_fp16_tokens 0` (every system token INT2), which is supported but not
submitted (not in the approved scope).

## Implementation

`QuantizedKVCache(..., sys_fp16_tokens=None, value_bits_per_layer=None)` (2-bit OSCAR caches only; both None = the
old behavior, bit for bit):

- `sys_fp16_tokens=n` (`--sys_fp16_tokens n`): at a layer's first compression, right after its OSCAR key mean is
  fixed (the same moment the first vision tokens are quantized), system tokens n .. sys_len-1 are replaced by their
  OSCAR INT2 round trip (the layer's rotation, clip ratios and key mean, exactly the quantizer of the stored vision
  tokens). They are quantized once and never again. Before the first compression they are FP16, like every vision
  token before its first compression. Storage is simulated (the dequantized values stay in the FP16 part so the
  attention code is unchanged); `nbytes()` / `kv_bytes` count them as INT2 tokens (codes, fp32 scale / zero,
  position, 84 B per token and KV head at head_dim 128) instead of FP16 (512 B): 14 tokens x 28 layers x 4 KV heads
  x 428 B = 0.64 MiB less than tok-all2 (93087232 B = 88.8 MiB per question there, so about 0.7 %). The peak GPU
  memory does not see that 0.64 MiB (simulated storage), a negligible difference.
- `value_bits_per_layer` (`--value_4bit_layers 14-27`, with `--kivi_group_size 64`): in those layers the stored
  values are KIVI INT4 (per token, groups of 64 values along head_dim, fp16 scale / zero: `quantize_groups`, the
  value path of the KIVI quantizer of tok-all4); keys stay OSCAR INT2 (rotation, centering) in every layer. Real
  storage: `nbytes()` counts the real tensors. `QuantizedKVCache.layer_quant_token_bytes(l)` gives the per-token
  bytes of each layer.
- Both need `--kv_bits 2 --kv_quantizer oscar --force_keep_indices_from` (the byte-budget compression paths would
  need the per-layer bytes in their budget formulas; they are refused instead).
- Recorded: `experiment_config` gets `sys_fp16_tokens` or `value_4bit_layers`, `value_bits_per_layer`,
  `value_4bit_format: kivi`, `value_kivi_group_size` (only when set); per question `sys_fp16_tokens`,
  `sys_quant_tokens` or `value_bits_per_layer` next to `kv_bytes`.

The metrics are those of scripts/quantonly_summary.py (accuracy, latency, peak GPU memory, questions per GPU-hour,
decode tok/s, `kv_mib` = mean `kv_bytes`). `kv_bytes` includes the INT system tokens of A and the INT4 values of B.
The summary's run-name pattern now also accepts `_reasonmin<N>` (and `_smoke`), so long and short of a condition are
pooled into a `long_short` row (before, a `_reasonmin128` folder fell back to its directory name).

## Commands (seraph login node)

```bash
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly-ab                 # this branch, clean tree
EXPECTED_SHA=$(git rev-parse --short HEAD) DRY_RUN=1 bash scripts/submit_quantonly_ab.sh      # 20 commands
EXPECTED_SHA=$(git rev-parse --short HEAD) TEST_ONLY=1 bash scripts/submit_quantonly_ab.sh    # sbatch --test-only
EXPECTED_SHA=$(git rev-parse --short HEAD) SMOKE=1 bash scripts/submit_quantonly_ab.sh        # smoke: 2 x 2 (cond, split), 2 questions
EXPECTED_SHA=$(git rev-parse --short HEAD) SMOKE=1 CONDS=tok-all2-v4l14to27 SPLITS=long \
    bash scripts/submit_quantonly_ab.sh                                                      # smoke: 1 job
EXPECTED_SHA=$(git rev-parse --short HEAD) bash scripts/submit_quantonly_ab.sh                # the 20 jobs

# tables, with the c86fd3a baselines (run dirs of the 30 c86fd3a jobs, under the quantonly worktree)
B=/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct
$PYTHON_BIN scripts/quantonly_summary.py results/quantonly_ab_20261118 \
    --baseline tok-all4=$B/quantonly_tok-all4_vmmelong_6k_pool_reasonmin128_c86fd3a \
    --baseline tok-all4=$B/quantonly_tok-all4_vmmeshort_6k_pool_reasonmin128_c86fd3a \
    --baseline tok-all2=$B/quantonly_tok-all2_vmmelong_6k_pool_reasonmin128_c86fd3a \
    --baseline tok-all2=$B/quantonly_tok-all2_vmmeshort_6k_pool_reasonmin128_c86fd3a
```

Results: `results/quantonly_ab_20261118/Qwen2-VL-7B-Instruct/quantonly_<cond>_vmme<split>_6k_pool_reasonmin128_<sha>/`,
manifest `results/quantonly_ab_20261118/submitted_<sha>.tsv`, job names `qo-<sha>-<cond>-reasonmin128-<split>-<i>of<N>`.

## Runtime estimate

c86fd3a tok-all2 (same path, `sacct`): long shards 1:32-1:44 h, short shards 2:09-2:21 h (tok-all4 1:39-1:45 /
2:16-2:26 h). A is the tok-all2 path plus a one-off round trip of ~14 tokens per layer: the same. B dequantizes the
values of half the layers with the KIVI group path instead of the OSCAR rotation: the same order (the KIVI tok-all4
shards were within ~5 % of tok-all2). Per condition ~6 x 1.65 h + 4 x 2.25 h = ~19 GPU-hours, 20 jobs ~38 GPU-hours;
with 16 GPUs free about 2.5 h wall time (one round of 16 shards, then the 4 left), plus queueing.
