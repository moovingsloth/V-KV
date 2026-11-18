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

## Optional kept-token overlap diagnostic

`--kept_overlap_diag` measures composition drift from a true FP16 eviction run, rather than just comparing equal
token counts. It is off by default and valid only with `--kv_bits 16 --kept_kv_bits 4|2` and real kept storage
(`auto` resolves to real for KIVI / OSCAR). It rejects `--adaptive_pooling` because merged tokens have no unique
index identity, and rejects `--compression_method none`.

For each question, a separate FP16 `DynamicCache` receives the same block embeddings and position IDs as the main
kept-INT stream. Vision encoding runs once. Both streams use the same block schedule and dynamic compression
target; the reference calls `process_kv_cache` with `quantizer=None`. Each stream tracks absolute vision-token IDs
per layer and head by appending each block's IDs and gathering its own selections. `KeptKVCache.fp16_view()` keeps
the selected order across INT storage, FP16 residuals, ragged heads and KIVI leftovers. The logger computes set
Jaccard per head, then averages over heads and layers. Round 1 is ~1.0 on GPU (exactly 1.0 on CPU tests); any
shortfall in round 1 is attention-kernel numerics (flash_attn in QuantKVLayer.attend vs HF flash_attention_2), not
quantization. Later rounds can drift because the kept-INT stream scores dequantized candidates and attends to its
quantized history. All questions of one video share the same prefill, so their overlap values are identical.

Only diagnostic runs add these fields to each question's `last_stats`, `partial.jsonl` and `results.json`:

- `kept_overlap_jaccard_rounds`: mean Jaccard per compression, in order.
- `kept_overlap_jaccard_final`, `kept_overlap_rounds`, `kept_overlap_jaccard_final_per_layer`: last-round mean,
  number of rounds and last-round means over heads for each layer. With no compression: null, 0 and `[]`.
- `kept_overlap_ref_time_s`: synchronized reference forwards + selection time, excluded from `compress_time_s`.
- `kept_overlap_prefill_time_excl_ref_s`: `prefill_time - kept_overlap_ref_time_s` (ON only).
- `kept_overlap_ref_kv_bytes`, `kept_overlap_retained_vision_tokens_per_head_ref`: reference cache bytes and kept
  count immediately after its last compression (both null if none). Compare the count to that round's main
  selection count; the final main cache additionally includes the last uncompressed block.

`kept_overlap.json`, next to `efficiency.json`, contains `kept_overlap_diag`, `n_questions`, `n_videos`,
`mean_jaccard_final`, `min_jaccard_final`, `mean_jaccard_per_round`, `n_questions_per_round`,
`per_video_mean_jaccard_final`, `mean_jaccard_final_per_video_mean`, `mean_jaccard_per_round_by_video` and `note`.
The existing means weight questions; the two new means weight videos equally by averaging per-video means.
Null final values are excluded from means/minima, and each round index uses only questions/videos that reached
it. Resume and `scripts/merge_shards.py` rebuild this sidecar from saved question
records. The existing `efficiency.json` format is unchanged. The config adds `kept_overlap_diag: true` only when on;
flag-off configs, resume identities and saved record fields stay unchanged.

Efficiency is always measured. `kv_bytes` and KV byte peaks still count only the main kept-INT cache, and
`compress_time_s` excludes reference work. Reference forwards and selection add compute and an FP16 cache, so
prefill time and GPU peak memory include both streams. `compress_overhead_pct` is skewed in diagnostic runs
because its `prefill_time` denominator includes reference work. The sidecar note records these timing caveats,
round-1 kernel numerics and identical overlap values for questions of one video. Diagnostic efficiency numbers
are not comparable to the eight main runs.

The diagnostic list contains only Video-MME 592 (`InHaW59CmDw`) and 605 (`xKiRmesHWIA`). The existing queue script
supports `DEV_LIST`, `EXTRA_ARGS`, `TAG_SUFFIX`, `NTASKS` and `JOB_PREFIX`; no script behavior changes are needed.
Use the dedicated diagnostic worktree below, checked out at the commit that contains this change; it must NOT be
the main-run worktree `kept-kv-quant`. Keep its existing `env.sh` cache/tmp settings and submit after the main jobs
have started. Agents never run sbatch/srun; only the operator (Spark) submits the command below.

```bash
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/kept-kv-overlap
export PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
DEV_LIST=scripts/kept_overlap_videos.txt EXTRA_ARGS="--kept_overlap_diag" TAG_SUFFIX=_overlap NTASKS=1 JOB_PREFIX=ipv-ovl1g bash scripts/submit_dev_queue.sh kept_int4_kivi_g64_3k kept_int4_kivi_g64_12k kept_int2_oscar_3k kept_int2_oscar_12k
```

The command above is an operator handoff; the diagnostic implementation does not submit jobs. `NTASKS=1` with
the queue's `--array=0` produces one shard and flat output files. Read
`results/ovu/Qwen2-VL-7B-Instruct/dev_<run>_overlap/partial.jsonl` for per-question details and
`results/ovu/Qwen2-VL-7B-Instruct/dev_<run>_overlap/kept_overlap.json` for the summary. For example:

```bash
"$PYTHON_BIN" -c 'import json; from pathlib import Path; [print(p.parent.name, r.get("video_name"), r.get("question_id"), r.get("kept_overlap_jaccard_final")) for p in Path("results/ovu/Qwen2-VL-7B-Instruct").glob("dev_*_overlap/partial.jsonl") for r in map(json.loads, p.open())]'
```

`tests/test_kept_overlap.py` covers the frozen e77b975 flag-off paths, on/off main-cache and answer equality,
first-round and robust-ranking overlap, absolute-ID ordering through residuals / KIVI leftovers, hand-checked
Jaccard, per-question JSON / sidecar / resume behavior, validation and CLI defaults. `tests/test_dev_queue.py`
checks all four diagnostic commands with `DRY_RUN=1`.

## Selecting questions (`--question_ids`)

`--question_ids 592-1,605-1` evaluates only the samples whose `question_id` is listed (comma-separated; Video-MME
ids look like `592-1`). It filters after `--video_list` and before sharding, like the video list. It warns about
listed ids without a sample and exits if none matches. The default `None` does not filter. `experiment_config`
records `question_ids` only when it is given. `scripts/submit_dev_queue.sh` appends `--question_ids "$QUESTION_IDS"`
after `EXTRA_ARGS` when `QUESTION_IDS` is set and non-empty. Without it, the sbatch commands are unchanged.
Use a new `TAG_SUFFIX` so the run does not resume into the `partial.jsonl` of an earlier run on all questions:

```bash
DEV_LIST=scripts/kept_overlap_videos.txt QUESTION_IDS=592-1,605-1 EXTRA_ARGS="--kept_overlap_diag" TAG_SUFFIX=_overlap_q NTASKS=1 JOB_PREFIX=ipv-ovl1g bash scripts/submit_dev_queue.sh kept_int4_kivi_g64_3k kept_int4_kivi_g64_12k kept_int2_oscar_3k kept_int2_oscar_12k
```

## Decode throughput micro-benchmark (`--decode_bench_tokens N`)

`--decode_bench_tokens N` (default 0 = off) times decode on each question's final cache. It works for FP16
(`DynamicCache`), kept INT (`KeptKVCache`) and the INT path (`QuantizedKVCache`), and only on the block path
(rejected without `block_size` / `compress_frame_num` or `kv_budget`). It runs after the question is scored and
its `decode_time` is measured. The answer, `decode_time`, `decode_tokens`, `decode_tok_per_s` and `kv_bytes` stay
as without it. The benchmark then runs N more forced greedy steps on the same `past_key_values`. It starts from
the answer's last token, one token per step, and ignores EOS. Each step uses the same `self.model(...)` call as
`_generation_stage`, so the same attention kernel runs. Steps run under `torch.inference_mode()`, with GPU
synchronization before and after each step. The generated tokens are discarded.

Only runs with N > 0 add these fields to each question's `last_stats`, `partial.jsonl` and `results.json`:

- `decode_bench_tokens`: the number of steps run (always N).
- `decode_bench_time_s`, `decode_bench_tok_per_s`: total time of all N steps and N divided by that time.
- `decode_bench_step_ms_first`: the first step, a warm-up after the answer.
- `decode_bench_step_ms_mean`, `decode_bench_step_ms_p50`, `decode_bench_step_ms_p90`: steps 2 to N (only the
  first when N = 1). Percentiles interpolate linearly, as numpy's default does.

`efficiency.json` adds the mean of each field over the questions that have it, plus
`decode_bench_tok_per_s_total` (all benchmark tokens divided by all benchmark time). These keys are separate from
`EFFICIENCY_KEYS`, so the `efficiency.json` of runs without the flag does not change. `experiment_config` records
`decode_bench_tokens` only when N > 0.

The extra steps grow the cache by N tokens. Step i attends to the answer's cache plus i - 1 benchmark tokens.
The benchmark runs after `inference_time` and the question's GPU peaks are read. `peak_mem_allocated_gib`,
`peak_mem_reserved_gib` and `inference_time` therefore exclude it, and no field records the benchmark's own
memory. The cache is freed after the benchmark. Example (operator handoff; agents do not submit):

```bash
EXTRA_ARGS="--decode_bench_tokens 64" TAG_SUFFIX=_bench64 bash scripts/submit_dev_queue.sh fp16_3k kept_int4_kivi_g64_3k kept_int2_oscar_3k int4_kivi_g64_3k
```

`tests/test_decode_bench.py` covers both flags. With both off, it checks bit-identity with the frozen 4a33a21 copy
(`tests/ref_qwen_inference_ovu_4a33a21.py`) for FP16, kept KIVI, kept OSCAR and INT4 KIVI. For N = 3, it checks the
fields, unchanged answers and cache types. It also checks that N steps run when every step produces EOS, the
`decode_bench_stats` arithmetic and question id parsing. Further checks cover `main()` filtering, warnings and
exits. `tests/test_dev_queue.py` checks `QUESTION_IDS` with `DRY_RUN=1`.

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
