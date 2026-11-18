# Head-wise mixed-precision KV (4 / 2 bit per KV head) for InfiniPot-V

**검토 필요** — no GPU run has used this code yet. Every number below that is not a test result is an estimate
or a placeholder and is marked as such.

## Purpose

The 6K pooling-on InfiniPot-V baselines store the selected past tokens of every KV head in one format: INT4 KIVI
(group 64) or INT2 OSCAR. INT2 keeps about 1.6x more tokens in the same bytes (6K: INT4 keeps about 13.4–15.8K vision
tokens per head, INT2 about 23.7–25.7K) but every head pays its error. Head-wise mixed precision gives each of
the 112 KV heads of Qwen2-VL-7B (28 layers x 4) its own bit width: heads whose INT2 error hurts the answer stay
4-bit, the others drop to 2-bit and keep more tokens.

The experiment has three stages:

1. **Sensitivity** (`scripts/headmix_sensitivity.py`, 16 GPU tasks): for each KV head `h`, how much the answer
   changes when only `h` is 2-bit OSCAR and the other 111 heads are 4-bit KIVI, on the 8 MLVU OSCAR calibration
   videos. The baseline pass also measures every head's video attention share and temporal entropy on those videos
   and dumps the InfiniPot-V eviction score of every video token for all 28 layers. Every run records its wall
   time and peak GPU memory.
2. **Assignment** (`scripts/headmix_aggregate.py`, `scripts/headmix_assign.py`, CPU): one row per head, then
   six `--head_bits` files: the 25 / 50 / 75 % most sensitive heads 4-bit (`top25/50/75`) and the same counts
   at random (`rand25/50/75`); for the next step also `entropy25` (all 112 heads ranked by temporal entropy, no
   video share filter).
3. **Evaluation** (`scripts/submit_headmix_eval.sh`) in three 16-GPU waves, top50 → top25 → top75, each the
   selected file and its random control on Video-MME (2,700 questions) and MLVU (2,156 = 2,174 without the 8
   calibration videos), with the baseline arguments plus `--kv_bits mixed --head_bits <file>`; then entropy25.

Comparisons are at the **same stored KV bytes** as the uniform 6K runs (not the same average bits): every run's
cache is capped at the FP16 bytes of system + 46 frames, and the mixed runs fill that cap with more tokens in their
2-bit heads (see "Same memory").

## CLI

```
python qwen_inference_ovu.py ... --kv_bits mixed --head_bits headmix_top50.json \
    --kivi_group_size 64 --oscar_rotation_dir <mlvu_v8_t4096>
```

- `--kv_bits mixed` selects the INT path with a bit width per KV head. `--kv_bits 4` was not reused: the cache is
  not INT4, and results.json must not say so.
- `--head_bits` is a `.json` file (a `[28][4]` nested list, or an object with a `"head_bits"` key plus any metadata,
  as `headmix_assign.py` writes) or a `.npy` array. Values must be 4 or 2; the shape is checked against the model's
  `[num_hidden_layers, num_key_value_heads]`. Anything else fails before the first video.
- 4-bit heads are KIVI with `--kivi_group_size` / `--kivi_residual`; 2-bit heads are OSCAR with
  `--oscar_rotation_dir` (required if any head is 2-bit), `--oscar_clip_k/v`, key centering
  (`--no_oscar_center_keys`). The quantizer is fixed by the bit width, so `--kv_quantizer` is rejected with
  `--kv_bits mixed` (its default is now `None`, which still means `minmax` everywhere else).
- Not supported with `mixed` (error): `--equal_bytes`, `--dump_positions`, `--kv_budget`, `--kept_kv_bits`,
  `--fake_quant_bits`. Everything else (budgets, `--adaptive_pooling`, TaR / VaN ablations, `--uniform_select`,
  coverage methods) works per head group.
- Without `--kv_bits mixed` every flag combination behaves and writes exactly as before (the existing tests,
  including the bit-for-bit comparisons with `main`, pass unchanged).
- `--exclude_calibration_videos N` (default 0 = off; any `--kv_bits`) leaves out the questions of the first `N`
  OSCAR calibration videos: `oscar_calibrate.pick_videos(dataset, N)` over the whole dataset (one video per MLVU
  task in turn, tasks sorted by name; the code now lives in `qwen_inference_ovu.calibration_items`), checked against
  `calibration.json` of `--oscar_rotation_dir` if it lists videos (an error if they differ). Videos are matched by
  `<task dir>/<file name>`, so data roots may differ. It is applied **after** `--num_shards` sharding, so every
  other video stays in the shard and order it had in the baselines. MLVU with `N = 8`: 2,174 → 2,156 questions
  (18 questions on the videos `1_plotQA/movie101_66.mp4`, `2_needle/needle_32.mp4`, `3_ego/ego_35.mp4`,
  `4_count/count_126.mp4`, `5_order/order_126.mp4`, `6_anomaly_reco/surveil_20.mp4`,
  `6_anomaly_reco/surveil_24.mp4`, `7_topic_reasoning/AWA-6.mp4`, the set the 11/13 aggregation excluded).

Recorded outputs (with `mixed` only, so other configs are unchanged):

| where | fields |
| --- | --- |
| `results.json` `experiment_config` (kept by `merge_shards.py`) | `kv_bits: "mixed"`, `kv_quantizer: "kivi+oscar"`, `head_bits` (the matrix), `head_bits_path`, `head_bits_sha256`, `avg_kv_bits` (mean over the 112 heads), `n_heads_4bit`, `n_heads_2bit`, the KIVI fields (`kivi_group_size`, `kivi_residual`) if a head is 4-bit and the OSCAR fields if a head is 2-bit |
| `accuracy.json` | `avg_kv_bits`, `n_heads_4bit`, `n_heads_2bit`, `head_bits_path`, `head_bits_sha256` |
| every result row (`partial.jsonl`, `results.json`) | `kv_bytes` (all heads), `kv_bytes_4bit`, `kv_bytes_2bit`; `effective_kv_bits` (and `_4bit` / `_2bit`, see "Same memory"); `retained_vision_tokens_per_head`, `quant_tokens_per_head`, `fp16_tokens` as means over the 112 heads; `retained_vision_tokens_per_head_4bit` / `_2bit` (mean over the heads of that width); `retained_vision_tokens_per_kv_head` (`[28][4]`); `max_kv_bytes_before_compress`, `kv_budget_before_compress` (the cap), `kv_budget_ok`; peak memory, `inference_time`, `prefill_time`, `decode_tok_per_s` as for every run |
| `results.json` / `efficiency.json` `efficiency.overall` (per duration for Video-MME) | means over the questions of `effective_kv_bits(_4bit/_2bit)`, `kv_bytes_4bit/_2bit`, `retained_vision_tokens_per_head_4bit/_2bit`, `max_kv_bytes_before_compress`, `kv_budget_before_compress`; `max_kv_bytes_over_budget` (max over questions of the largest cache / cap, ≤ 1), `kv_budget_ok_all`, `retained_vision_tokens_per_kv_head` (`[28][4]`, mean kept tokens per KV head), next to the usual `kv_bytes` mean |

With `--exclude_calibration_videos` (any `--kv_bits`), `experiment_config` and `accuracy.json` also hold
`exclude_calibration_videos` (N), `excluded_videos` (sorted `<task dir>/<file>` keys) and `excluded_questions`
(questions on them in the whole dataset; the same in every shard, so `merge_shards.py` accepts the shards).

## Storage design: what is real INT and what is not

`quant_kv.HeadMixKVCache` (the cache) and `quant_kv.MixedKVLayer` (a layer with both widths).

- **Real packed storage for both widths.** The cache builds one `QuantizedKVCache` per (bit width, heads per
  group): KIVI 4-bit and OSCAR 2-bit. A layer whose 4 heads have one width *is* that format's `QuantKVLayer`,
  unchanged: with all-4 (all-2) `head_bits` the cache is the uniform `--kv_bits 4 --kv_quantizer kivi`
  (`--kv_bits 2 --kv_quantizer oscar`) cache bit for bit (tested: codes, scales, positions, bytes, block log,
  kept tokens and logits). A layer with both widths is a `MixedKVLayer` of two groups; each group is a
  `QuantKVLayer` holding only its heads (in head order) in its own format. Bytes are the real tensor sizes, as
  before.
- **Budget split.** The cache's byte target is split evenly over the layers (as before), and within a mixed layer
  over the groups by head count: group target = layer target x heads in group / 4 (floor). The FP16 part (system
  tokens, recent frames, KIVI carry) scales with the head count, so a 2-bit head gets the same bytes as in a
  uniform INT2 layer and keeps about as many tokens; 4-bit heads likewise. Within a group every head keeps the
  same number of tokens (as within a uniform layer); the two groups keep different numbers.
- **Selection** runs per group, exactly the uniform code path on the group's heads: TaR + VaN, adaptive pooling,
  the KIVI fit to live key groups (over the group's heads), the TaR share of the past from the group's own recent
  FP16 frames (KIVI's residual can raise them; at the 6K settings both are 5 frames). Each compression checks that
  every KIVI part's FP16 tokens fit before any layer compresses, as before.
- **Attention** runs per group: the query heads of a group's KV heads (GQA: query head `i` reads KV head
  `i // 7`) are gathered, attend over that group's FP16 part (FlashAttention) and its INT part (tile by tile
  dequantization, log-sum-exp merge) exactly as the uniform path, and are written back in head order before
  `o_proj`. New tokens are split into the groups with `index_select`.

What is not a single fused path, and why:

- **No mixed-width kernel.** There is no fused kernel here for any width (the INT attention dequantizes tiles in
  PyTorch and calls FlashAttention per tile), so a mixed layer issues the uniform path twice, once per group, on
  fewer heads. Latency and throughput of mixed layers therefore include two sets of launches plus a query gather
  and an output scatter per layer per forward. This is the real cost of this implementation, not of an optimized
  mixed-width kernel; it is not hidden or simulated.
- **Two metadata copies.** Each group keeps its own positions and (KIVI) its own live key-group ids; a key group's
  int32 id is stored once per group (4 bytes per live group). These are counted in the bytes.
- **Pooling boundary.** `pool_scores_at_positions` rescales edge tokens using the first / last frame of the
  positions it is given; in a mixed layer that span is the group's, not the layer's. It only touches tokens at
  the video edges and is a property of grouping, not an approximation of something else.
- `equal_bytes` (`fill_recent_frames`) and `dump_positions` (`positions()`) assume one token count per layer and
  are not implemented for mixed caches.

## Same memory = same stored bytes

The cap of every INT run (uniform or mixed) is the FP16 cache of the original setting right before a compression:

    cap = (system tokens + block_size x tokens per frame) x 28 layers x 2 (K, V) x 4 KV heads x 128 x 2 bytes

`_block_wise_prefill_quant` computes it as `(system_size + block_size x T) x cache.fp16_token_bytes`, and
`HeadMixKVCache.fp16_token_bytes` equals `QuantizedKVCache`'s, so a mixed run has exactly the cap of the INT4 / INT2 /
FP16 6K runs (FP16 keeps at most that many tokens). The prefill raises if the cache ever exceeds it, and every
compression must end at or below its target. The bytes compared with the cap are the real tensor sizes of
everything the cache stores: 2- / 4-bit codes, scales and zeros (per token, per KIVI key group), the OSCAR key
means (key centering), the KIVI live key-group ids, int32 positions, and the FP16 system, recent and KIVI-carry
tokens. Not counted, in mixed and uniform runs alike: the OSCAR rotation matrices (model constants), selection
bookkeeping of the last compression, and in mixed layers the constant head map (int64 head ids and their device
copies: 4 x 8 B x (4 + 7) per mixed layer, at most 9.6 KiB per run next to ~300 MiB of KV).
`tests/test_headmix_bytes.py` checks the cap against uniform INT4 / INT2 runs and that every tensor attribute of a
mixed cache is either counted or in that list.

`effective_kv_bits` = 8 x stored bytes / (2 x 128 x tokens stored, summed over layers and KV heads): the byte-weighted
bits per K / V element, statistics and FP16 part included (FP16 = 16; uniform INT4 KIVI g64 and INT2 OSCAR come out
above 4 and 2). `avg_kv_bits` is only the mean nominal width over the 112 heads.

`scripts/headmix_check_bytes.py <run dir | results.json> [--baseline <run>]` recomputes the cap of every question
from the model shape and the run's `block_size`, and exits 1 if the recorded cap differs, the largest prefill cache
(`max_kv_bytes_before_compress`) or the final cache exceeds it, `kv_budget_ok` is false, 4-bit + 2-bit bytes ≠ total,
a `--baseline` run (uniform INT, or FP16 through the same formula) has another cap for the same question, or there
is nothing to check. Run it on every mixed run against its INT4 baseline (commands below).

## Stage 1: sensitivity

`scripts/headmix_sensitivity.py` (CPU test: `tests/test_headmix_sensitivity.py`).

- Model Qwen2-VL-7B-Instruct; InfiniPot-V 6K pooling on: block 46, compress 34, `max_frames` 768,
  `video_total_pixels` 19267584, `video_max_pixels` 0, `query_ratio` 0.125, `tar_ratio` 0.5, adaptive pooling,
  `--load_dumped` video caches. Baseline: all 112 heads 4-bit KIVI g64. Variant `h` (flat index
  `layer * 4 + kv_head`): head `h` 2-bit OSCAR (`mlvu_v8_t4096`), the rest 4-bit.
- Videos: the 8 MLVU videos of the OSCAR calibration, read from `calibration.json` in the rotation directory
  (matched by file name and task); if it is missing, `oscar_calibrate.pick_videos(dataset, 8)` (one video per MLVU
  task in turn, first questions first), which is how the calibration chose them; `--video_list` overrides both.
  The source is recorded in every shard's `.json`.
- One question per video: the first question of that video in dataset order (what `pick_videos` takes). Running
  all of a video's questions would multiply the cost by the questions per video; one answer forward per prefill is
  what makes 8 prefills per video affordable.
- Per video and configuration: one full streaming prefill (the evaluation's `_block_wise_prefill_quant`), then one
  forward over every token after the video (`<|vision_end|>`, the question, the assistant prefix) against the
  compressed cache, i.e. the first forward of `_generation_stage`. No generation.

Metrics per (video, head), baseline vs variant:

| field | definition |
| --- | --- |
| `attn_out_mse` | mean over tokens and the 3584 hidden units of the squared difference of the attention module output of layer `h // 4` (after `o_proj`: the term added to the residual stream), over the answer-prefix tokens |
| `attn_out_rel` | the same squared difference summed, / the baseline output's squared norm |
| `attn_head_mse` | the same before `o_proj`, over the 7 query heads `7 kv_head .. 7 kv_head + 6` of KV head `h` |
| `last_hidden_mse` | the same for the last layer's hidden state after the final norm |
| `kl_full` | KL(p_base ‖ p_var) over the full vocabulary at the first answer position (float64 log-softmax) |
| `kl_options` | the same over the option letters A, B, ... of the question only (softmax of their logits) |
| `argmax_changed`, `answer_changed` | the full-vocabulary argmax changed; the best option letter changed (`answer_base`, `answer_var`) |
| `kept_tokens_head`, `kept_tokens_base`, `kept_tokens_layer_others_mean` | retained vision tokens of head `h` in the variant and in the baseline; mean of the other 3 heads of its layer in the variant. Taken from the cache right after the prefill, before the answer-prefix forward appends the question tokens (which `cache.stats()` would count as vision) |
| `kv_bytes`, `kv_bytes_2bit`, `kv_bytes_base` | cache bytes after the prefill (also before the answer-prefix forward) |

Measured cost, in the baseline row and in every variant row (each row's own run):

| field | definition |
| --- | --- |
| `prefill_s` | wall time of the streaming prefill |
| `total_s` | wall time of the whole run of that configuration: prefill + answer-prefix forward (the answer logits); for the baseline it includes the video attention pass of that forward |
| `peak_mem_alloc_bytes`, `peak_mem_reserved_bytes` | `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` after the run, with `torch.cuda.reset_peak_memory_stats()` at its start; `null` without CUDA |

Wall times are read after `torch.cuda.synchronize()`. These are measurements, not settings: they are not in the
experiment fingerprint, so they do not affect resume. A shard produced by older code has no such fields.

Layers before `h // 4` see identical caches in both runs (same inputs, same compressions), so `attn_out_mse` is
the effect of head `h`'s cache alone; later layers also see the changed hidden states.

### Video attention share and temporal entropy (baseline pass)

In the baseline (all-4-bit) answer-prefix forward, the compressed cache of each layer is read once more for the
question tokens (`VideoAttention`, `frame_attention_mass`), with the definitions of the 11/16 full-KV dump
(`scripts/dump_attn_kv_maps.py` at attn-kv-maps `b9040df`, `attn.npz` `query_mean`, used for
`data/headmix/vis_share_kvhead_1116.csv` and the 11/17 offline analysis):

| quantity | definition |
| --- | --- |
| question tokens | every token after the last video token: `<|vision_end|>`, the question with options, the assistant prefix (the tokens of the answer-prefix forward) |
| weights | per query head, softmax(q kᵀ x scaling) of each question token over the whole cache after that forward (system, kept video tokens dequantized, question tokens), **without a causal mask** as in the dump; mean over the question tokens, rounded to float16 per key as `query_mean` is stored |
| video share | sum of the weights over the video tokens |
| normalized temporal entropy | entropy in bits of the per-frame video weight divided by the video share, / log2(frames of the video) (every temporal frame of the input, 384 for 768 sampled frames, also frames the cache no longer holds); undefined if the video share is 0 |
| KV head | mean of its 7 query heads; the entropy is undefined (None) if any of them is |

Cost: two passes over the key tiles per layer (log-sum-exp, then the weights binned per frame) for the few dozen
question tokens, a few dequantizations of a cache that already sits on the GPU; no attention matrix is kept. The
baseline row of each video stores `video_attention`: `vis_share_kv`, `entropy_kv` ([28][4]), the same per query head
([28][28]), `frames`, `question_tokens`, undefined counts. Unlike the 11/16 numbers (full KV, FP16) these are on the
evaluated cache (6K, INT4 KIVI after InfiniPot-V selection).

Sharding and resume: `--shard_index i --num_shards 16` takes heads `7i .. 7i + 6` (`--head_start/--head_end`
also works). Every task recomputes the all-4 baseline of each video (deterministic; the baselines of the 16 tasks
must agree, which `headmix_aggregate.py` checks), so the tasks are independent. The baseline row records the
option-letter probabilities (`option_probs`) and the full-vocabulary top-10 (`topk_ids`, `topk_probs`) for that
check. Rows go to `<OUT_DIR>/shards/shard_XX_of_16.jsonl` (one JSON line per baseline and per variant, flushed) and
`shard_XX_of_16.json` (heads, videos and their source, settings, git commit, progress); a rerun skips finished
(video, head) pairs and videos whose pairs are all done.

Provenance of a resume. Before its first row, a task writes the meta with an **experiment fingerprint**: the
evaluator settings (model path, block size, compress frames, max frames, pixels, query / TaR ratios, pooling, KIVI
group and residual, OSCAR rotation dir, clips and key centering, git commit and dirty flag), the sha256 of the OSCAR
rotation files and `calibration.json`, the model shape, every video and question (name, path, task, question id,
answer, sha256 of the prompt), plus the head range. Every row carries the fingerprint's sha256
(`fingerprint`). A rerun computes the fingerprint again and:

- resumes only if it equals the stored one; otherwise it exits 1 before any prefill and lists the differing fields
  (e.g. `experiment.settings.block_size: 46 (stored) != 99 (now)`). Use another `OUT_DIR` or move the shard away;
- refuses rows without a meta, a meta without a fingerprint (older script) and rows with another fingerprint;
- never rewrites the stored meta: only `finished_pairs` and `runs` (start, pairs at start, git state, elapsed per
  run) are updated.

A task killed while appending leaves an incomplete last line. The next run drops it with a warning and rewrites the
file without it (and with a final newline) before appending; an invalid line anywhere else is an error.

`<OUT_DIR>` = `$OUT_DIR` or `--out_dir`, default
`/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity/`.

### Submission, log and time limit

`scripts/submit_headmix_sensitivity.sh` (`EXPECTED_SHA`, `DRY_RUN`, `TEST_ONLY` as the eval submitter) creates
`logs/` in the worktree and submits `scripts/headmix_sensitivity.sbatch`; it prints the job id for `STAGE1_JOB`. The
log is `logs/headmix-sens-<job>_<task>.out`, relative to the submit directory as in `eval_ovu_slurm.sbatch`. SLURM
opens it before the script runs, and `logs/` is gitignored (a fresh checkout has none), hence the `mkdir -p logs` in
the wrapper; submitting the sbatch by hand needs the same `mkdir -p logs` first.

Time limit `-t 02:00:00`, from a measured rate: each task runs 64 prefills (8 videos x (1 baseline + 7 variants)).
The MLVU INT4 KIVI 6K pooling-on run 117403 averaged 26.33 s per question (`inference_time`, from
`eqtok_agg_6k_pool_1113.md`), which covers the block-wise prefill (vision encoding included) and the generation but
not the video load. Stage 1 needs only one answer-prefix forward per prefill, so 26.33 s per prefill is an upper
bound: 64 x 26.33 s = 28 min, plus ~10 min for the model load, 8 video loads, the video-attention pass and task 0's
eight eviction dumps ≈ 38 min. 2 h is a 3.2x margin, which also covers calibration videos up to ~1.5x slower than the MLVU mean. The 16
tasks run in parallel (16 GPUs), so stage 1 takes ~40 min wall time once it starts.

### Eviction-score dump (`--dump_evict_scores`)

Off by default. In the stage-1 sbatch only array task 0 turns it on, and only for the baseline (all-4) pass, once
per video: `<OUT_DIR>/evict_dump/<video>.npz` (`numpy.savez_compressed`, written to a temporary name first). It is
recorded by `quant_kv.EvictionRecorder` during the real prefill; it copies scores and changes no selection (tested).

| array | dtype, shape | content |
| --- | --- | --- |
| `score` | float16 [28, 4, N] | InfiniPot-V ranking score at the last compression step that ranked the token (the step that evicted it, or the last step before the end if kept): pooled VaN, `+inf` if TaR picked it. NaN if never ranked |
| `van`, `tar` | float16 [28, 4, N] | the pooled VaN and the TaR score (−cos to the recent frames' mean key at its patch) of that step |
| `tar_pick` | bool [28, 4, N] | TaR picked it at that step |
| `score_step` | int16 [28, 4, N] | that step (−1 never ranked: every candidate fit, or still FP16 at the end) |
| `evict_step` | int16 [28, 4, N] | the step that evicted it, −1 if in the cache at the end |
| `kept` | bool [28, 4, N] | in the cache at the end (= `evict_step < 0`) |
| `frame`, `row`, `col` | int16 [N] | frame index, row and column in the frame's token grid |
| `global_pos` | int32 [N] | stream index (`sys_len + i`) |
| `cand_count`, `kept_count` | int32 [steps, 28, 4] | candidates and kept candidates per compression step, layer and head |
| `kept_matches_cache` | bool | `kept` equals the tokens the cache holds at the end (checked when written) |
| `meta` | JSON string | `sys_len`, `token_per_frame`, `frame_grid`, `n_vision`, `num_steps`, video, question, frames |

Steps count the cache's `compress()` calls from 0. A compression that keeps every candidate (early, while the INT
budget still holds all past tokens) ranks nothing, so its candidates keep the score of a later step.

**Size estimate** (placeholder until the first dump): N = vision tokens of the video. The 11/16 full-KV dump of an
MLVU video at 384 frames had `cache_len` 49,990, i.e. about 384 x 130 = 49,920 vision tokens (768 sampled frames,
temporal patch 2); the 8 calibration videos are long MLVU videos with the full 768 frames, so N ≈ 50K each. Per
token and head the arrays take 12 bytes (3 x float16, 2 x int16, 2 x bool), so 112 x 50K x 12 B ≈ 64 MiB raw per
video. `savez_compressed` on synthetic data with the same dtypes gave 56 % (random scores and steps, the worst
case): about 36 MiB per video, about 0.3 GiB for the 8 videos. `headmix_sensitivity.py` prints the raw and file
size of each dump and stores them in the baseline row (`evict_dump_raw_bytes`, `evict_dump_file_bytes`).

## Stage 2: assignment

`scripts/headmix_aggregate.py --sens_dir <OUT_DIR>` writes into `<OUT_DIR>`:

- `sensitivity_long.csv`: one row per (video, head) with every metric.
- `sensitivity_table.csv`: one row per KV head: `layer, kv_head, flat_head, n_videos`, `<metric>_mean` and
  `<metric>_median` over the 8 videos, and the per-KV-head video attention share of the 11/16 full-KV dump joined
  on (layer, kv_head): `vis_share_mean`, `vis_share_slot00_mlvu`, `vis_share_slot01_mlvu`,
  `vis_share_slot02_videomme`, `vis_share_slot03_videomme` from `data/headmix/vis_share_kvhead_1116.csv` (Qwen2-VL-7B,
  4 videos; mean of the 7 query heads of each KV head of `attn.npz` `query_mean`, from
  `/workspace/infinipot-v/figures/headbudget_20261117/scores_kvhead.csv`).
  Then the same measured in stage 1 on the 8 calibration videos (baseline `video_attention`): `cal_vis_share_mean`,
  `cal_vis_share_min` (over the videos), `cal_entropy_mean` (over the videos where it is defined),
  `cal_entropy_n_defined`, `cal_n_videos`, and per video `cal_vis_share_<video>`, `cal_entropy_<video>` (empty =
  undefined). `sensitivity_long.csv` has them per (video, head) as `cal_vis_share`, `cal_entropy`.
  Last, the measured cost of the head's variant runs, mean over the videos: `variant_prefill_s_mean`,
  `variant_total_s_mean`, `variant_peak_mem_alloc_mean`, `variant_peak_mem_reserved_mean` (bytes); empty for rows
  without the fields (older code) and for the memory on CPU. `sensitivity_long.csv` has the per-run `prefill_s`,
  `total_s`, `peak_mem_alloc_bytes`, `peak_mem_reserved_bytes`.
- `sensitivity_table.json`: the rows plus meta: shards, videos, expected / found / missing pairs, the vis_share
  path and sha256, baseline answer per video with the largest difference between the shards' copies of its option
  and top-10 probabilities (`max_option_prob_diff`, `max_topk_prob_diff`), `baseline_tolerance`, git commits, and
  `calibration_video_attention` (definition, videos with / without it, frames, question tokens, the largest
  difference between the shards' copies, which should be 0), and `baseline_cost`: the baseline runs' `prefill_s`,
  `total_s`, `peak_mem_alloc_bytes`, `peak_mem_reserved_bytes`, mean per video over the 16 shards' copies and
  overall (`n_runs`).

It exits 1 if any of the 112 x 8 pairs is missing (`--allow_missing` to inspect anyway); the tables are written.
It exits **2 without writing a table** (and removes its earlier `sensitivity_table.csv/.json`,
`sensitivity_long.csv`, so a stale table cannot be used) when the shards are inconsistent:

- provenance: a shard without a meta or with a meta whose fingerprint is missing or edited, rows whose fingerprint
  is not their shard's, or shards of different experiments (any difference in the fingerprint except the heads);
- baseline: for some video two shards' baselines differ in the answer letter, or in an option probability or a
  full-vocabulary top-10 probability by more than `--baseline_tol` (default **1e-3**, max absolute difference to the
  first shard's copy; a token in only one top-10 list counts with the lower bound p − the other list's smallest p).

Tolerance: the copies are the same computation, bit-identical on the CPU (tested), so 1e-3 only leaves room for
GPU kernel nondeterminism; a material difference such as (0.9, 0.1) vs (0.6, 0.4) is rejected. If a real run is
rejected by differences just above 1e-3 that are explained by the GPU (e.g. tasks on different GPU models), inspect
the listed values and rerun with an explicit `--baseline_tol`, recording why. The chained `scripts/headmix_assign.sbatch` passes `--baseline_tol ${BASELINE_TOL:-0.02}` so that GPU-model
noise does not stall the overnight chain (each variant is measured against its own task's baseline, so small
cross-shard baseline noise does not bias the per-head metrics); answer-letter disagreement still fails.

A shard whose last record is incomplete is read without it (that pair counts as missing) with a warning; the
aggregator does not modify the shard (the resuming task repairs it), so it is safe to run while tasks still append.

`scripts/headmix_assign.py --table <OUT_DIR>/sensitivity_table.csv --out_dir <ASSIGN_DIR>` writes
`headmix_{top,rand}{25,50,75}.json` and `assign_summary.csv`:

- `topK`: the round(112 K / 100) = 28 / 56 / 84 most sensitive heads 4-bit, the rest 2-bit. Sensitivity
  `--metric` (default `kl_full_mean`), ties by `--tiebreak` (default `attn_out_mse_mean`), then by flat index.
- `randK`: the same counts, `rng = numpy.random.default_rng(0)` (`--seed`), then
  `rng.choice(112, n, replace=False)` for 25, 50, 75 % in that order. One generator, three draws: the sets are
  reproducible and independent of each other (not nested).
- Each file: `head_bits` [28][4], `avg_kv_bits` (2.5 / 3.0 / 3.5), `n_heads_4bit`, `n_heads_2bit`, `ratio`,
  `rule`, `heads_4bit` (flat indices). `topK` files also have metric, tiebreak, `source_table` and its sha256.
  `randK` files have seed and draw, and since round 5 no table field, because the draw does not use the table.
  `assign_summary.csv` leaves the source columns of the rand rows empty.

`scripts/headmix_assign.py --rule random --out_dir <ASSIGN_DIR> [--seed 0]` writes only the three `randK` files,
for 28 x 4 heads (`--num_layers`, `--num_kv_heads`). It needs no stage-1 table, so the random controls can run
before stage 1 has finished. Both rules write the rand files with one function, so the files are byte-identical
for the same seed (tested). Neither rule ever rewrites an existing rand file, because queued eval jobs may read it.
A file with the same heads (`heads_4bit` and `head_bits`) is kept as it is, even if its other fields differ (for
example the source fields of an older file). A file with different heads makes the script exit before it writes
anything: the sensitivity rule also leaves the top files unwritten, so the chained assign job fails loudly.

`ASSIGN_DIR` default: `/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/assign/`.

### Entropy selection (next step): `--rule entropy --ratio 0.25`

The 11/17 offline analysis found that the rank of the normalized temporal entropy is stable across videos (Spearman
0.55–0.84 among heads with share ≥ 0.20, 0.838 between the MLVU and Video-MME means), while the share itself and
the middle-80 % mass are not. The design owner (11/17, round 4) dropped the share filter: every head is ranked.

```
python scripts/headmix_assign.py --rule entropy --ratio 0.25 --table <OUT_DIR>/sensitivity_table.csv --out_dir <ASSIGN_DIR>
```

- Rule `entropy_nofilter`: **all 112 KV heads**, no video share filter, ranked by `cal_entropy_mean` (normalized
  temporal entropy, mean over the 8 calibration videos where it is defined; the stage-1 baseline pass on the
  calibration videos only), descending; ties by flat index ascending. A head whose entropy is undefined on every
  video (video share 0 on all of them) ranks last, by flat index; such heads are selected only if fewer than 28
  heads have an entropy (then `counts.selected_without_entropy` > 0 in the report and a warning is printed). A head
  with an entropy on some videos only ranks by the mean over those (`cal_entropy_n_defined` says on how many).
- The first round(0.25 x 112) = 28 are the selected heads: **4-bit**, the other 84 2-bit (avg 2.5 bits, the same as
  top25 / rand25, so `rand25` is its random control). `--selected_bits 2` instead gives the selected heads 2-bit
  (more tokens) and the rest 4-bit (`headmix_entropy25_sel2bit.json`, `entropy25_sel2bit_*`).
- There is no shortfall any more: `--vis_share_min` / `--vis_share_rule` are removed (passing them is an error) and
  exit 3 is gone. A table without the calibration columns, or with them for fewer than `--num_videos` (8) videos, is
  an error (exit 1, report with `"status": "error"`).
- Outputs in `<ASSIGN_DIR>`:
  - `headmix_entropy25.json`: the same format as the other `--head_bits` files (`head_bits` [28][4], `avg_kv_bits`,
    `n_heads_4bit`, `heads_4bit`, ...) plus `rule` `entropy_nofilter`, `heads_selected`, `selected_bits`,
    `num_videos`, `random_control`, `source_table` and its sha256;
  - `entropy25_report.json`: `"status": "ok"`, `rule`, `ratio`, `selected_bits`, `num_videos`,
    `source_table_sha256`, `assignment` and `assignment_sha256`, `selected` (rank, layer, kv_head, flat_head,
    `cal_entropy_mean`, `n_defined`) and `counts` (num_heads, selected, entropy_defined / undefined,
    entropy_defined_on_all_videos, selected_without_entropy);
  - `entropy25_heads.csv`: the 28 selected heads in rank order: `rank, flat_head, layer, kv_head, cal_entropy_mean,
    cal_entropy_n_defined, cal_vis_share_mean`.
- **No stale file.** A run first renames an earlier `headmix_entropy25.json` and `entropy25_heads.csv` to `.stale`,
  so only a successful run leaves an assignment. Any failure writes the report with `"status": "error"` and the
  message and exits non-zero.
- `headmix_assign.py --check_report <ASSIGN_DIR>/entropy25_report.json --assignment <ASSIGN_DIR>/headmix_entropy25.json`
  exits 0 only if the report says ok and matches the file (sha256 and `rule`, `ratio`, `selected_bits`,
  `num_videos`, `source_table_sha256`), else 1 with the reason. An assignment or report of the old filtered rule
  (`rule` `entropy`) does not match a new one.
- `scripts/headmix_assign.sbatch` runs the rule after the six files. With `ENTROPY_ONLY=1` it skips the
  aggregation and the six files and runs only the entropy rule on `$SENS_DIR/sensitivity_table.csv` (CPU only; see
  "Seraph procedure (round 4, SHARD_MODE=multi)", case b).

## Stage 3: evaluation in waves

`scripts/submit_headmix_eval.sh` submits `scripts/eval_ovu_slurm.sbatch` once per run with the baselines'
environment and arguments. The default since round 5 is `SHARD_MODE=single`: each run is 4 single-GPU array tasks
(see "Seraph procedure (single-GPU backfill)" below). This section describes the earlier `SHARD_MODE=multi`: one
4-GPU job per run, with the waves chained. Both modes use the same 4 shards, settings and EXP_TAG.

```
env PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
    VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
    MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=<videomme|mlvu> METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
    MAX_FRAMES=768 EXP_TAG=headmix_<cfg>_<videomme|mlvu2156>_6k_pool_<shortsha> \
  sbatch --parsable --export=ALL --array=0 --ntasks=4 --gpus-per-task=1 -t 30:00:00 -J ipv-6k-<tag> \
    [--dependency=afterany:<previous wave's jobs>] \
    scripts/eval_ovu_slurm.sbatch --kv_bits mixed --head_bits <ASSIGN_DIR>/headmix_<cfg>.json --kivi_group_size 64 \
    --oscar_rotation_dir <mlvu_v8_t4096> --adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 \
    --query_ratio 0.125 --tar_ratio 0.5 [--exclude_calibration_videos 8   (MLVU only)]
```

`<mlvu_v8_t4096>` = `/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096`
(the INT2 baselines' rotations). Results: `<worktree>/results/ovu/Qwen2-VL-7B-Instruct/<EXP_TAG>/`.

One run = one job with `--array=0 --ntasks=4 --gpus-per-task=1`: `eval_ovu_slurm.sbatch`'s worker mode,
TOTAL_SHARDS = 1 array task x 4 workers = 4 non-overlapping video shards, the same split as the baselines' 4 array
tasks x 1 worker (shard count does not change results). Per-user limits are 16 GPUs and 32 submitted jobs (array
tasks count); a run is 4 GPUs and 1 job.

`WAVE=top50|top25|top75|entropy25|all` (default `all`) selects the runs:

| order | wave | runs (config x dataset) | GPUs | jobs | starts | expected elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | top50 | {top50, rand50} x {Video-MME 2,700, MLVU 2,156} = 4 | 16 | 4 | at once (or afterok the assignment job) | ~4.2–4.5 h |
| 2 | top25 | {top25, rand25} x {Video-MME, MLVU} = 4 | 16 | 4 | afterany: all 4 jobs of wave 1 | ~4.2–4.5 h |
| 3 | top75 | {top75, rand75} x {Video-MME, MLVU} = 4 | 16 | 4 | afterany: all 4 jobs of wave 2 | ~4.2–4.5 h |
| 4 | entropy25 | {entropy25} x {Video-MME, MLVU} = 2 (random control: rand25 of wave 2) | 8 | 2 | afterany: wave 3 | ~4.2–4.5 h |

The random control of a wave has the same number of 4-bit heads, drawn with numpy seed 0 (stage 2). With
`WAVE=all` each wave waits (`afterany`) for every job of the previous one, so at most 16 GPUs are requested at once
and a failed run does not hold back the next wave. All waves: 14 jobs + 1 assignment job (`STAGE1_JOB`) = 15; with
the 16 stage-1 array tasks still queued 31 ≤ 32, so nothing else of the user may be queued then. Under `WAVE=all`
entropy25 is skipped with the reason if its file does not exist yet (always the case when chained on stage 1:
submit `WAVE=entropy25` after the assignment job). `WAVE=entropy25` alone fails if the file does not exist. (A
`"status": "shortfall"` report, only written by the old filtered rule, still makes the script skip the wave.)

`DEP=<dependency>` (e.g. `DEP=afterany:111:222:333`; only without `STAGE1_JOB`, checked against
`after|afterany|afterok|afternotok:<ids>`) is the `--dependency` of the first submitted wave, e.g. to queue
`WAVE=entropy25` behind the jobs of the top75 wave; later waves still wait for the previous wave. `WT`, `RESULTS`
(default `$WT/results/headmix_20261117`) and `ASSIGN_DIR` (default `$RESULTS/assign`) are overridable: the script
`cd`s into `WT` and runs the SHA / clean-tree check, the `qwen_inference_ovu.py` checks, `--check_report` and
`sbatch` there, so a second worktree can submit against the original worktree's assignment
(`WT=<second worktree> RESULTS=<original results dir>`); eval results go to `$WT/results/ovu/...`, the job manifest
to `$RESULTS/submitted_eval_jobs.tsv`. An existing `headmix_entropy25.json`
is submitted only if `headmix_assign.py --check_report` accepts it against `entropy25_report.json` (status ok, same
file sha256, rule settings and source table); otherwise the script refuses (`WAVE=entropy25` or `all`) before
submitting anything.

Expected elapsed (estimate, not measured for mixed runs): the 4 runs of a wave run in parallel, so a wave takes
about one 4-shard run. Reference elapsed of the 6K pooling-on runs (from the 6K scheduler log, 5-minute resolution,
including queue wait):

| job | run | shards | elapsed |
| --- | --- | --- | --- |
| 117397 | Video-MME INT4 KIVI g64 | 4 | ~4 h 10 m |
| 117433 | Video-MME INT2 OSCAR | 2 | ~8 h 10 m (≈ 4 h 05 m per 4 shards) |
| 117403 | MLVU INT4 KIVI g64 | 4 | ~4 h 15 m |
| 117348 | Video-MME FP16 | 4 | ~3 h |
| 117383 | MLVU FP16 | 4 | ~3 h 15 m |
| 121810–121813 | same-token-count replays (MLVU / Video-MME, INT4 / INT2) | 4 | 3 h 11 m – 3 h 24 m |

A mixed run stores the INT4 / INT2 formats in the same bytes, so its prefill and attention cost should be close to
the INT4 / INT2 runs (~4 h 05 m – 4 h 15 m), plus the per-group launch, gather and scatter overhead of the mixed
layers (unmeasured; hence the upper end ~4.5 h). The three waves then take ~12.5–13.5 h plus queue waits, entropy25
~4.5 h more; the 30 h limit per run is the baselines'. These are to be replaced by the measured elapsed of wave 1.

The script refuses unless the worktree is at `EXPECTED_SHA`, no tracked file is modified
(`git status --porcelain -uno`) and `PYTHON_BIN` is executable; `DRY_RUN=1` prints the commands, `TEST_ONLY=1` runs
`sbatch --test-only` without the dependencies (there are no job ids), a run whose merged `results.json` exists is
skipped, submitted job ids go to `results/headmix_20261117/submitted_eval_jobs.tsv` (job, EXP_TAG, commit, time,
wave). It ends with a table: wave, config, dataset, GPUs, shards, EXP_TAG, job.

### Runtime summary

| stage | estimate | basis |
| --- | --- | --- |
| stage 1, per task | ~38 min (limit 2 h) | 64 prefills x 26.33 s (117403 mean per-question latency) + ~10 min loads and dumps |
| stage 1, wall | ~40 min, 16 GPUs | 16 tasks in parallel |
| assignment | < 1 min CPU | |
| stage 3, per wave | ~4.2–4.5 h, 16 GPUs | one 4-shard run (117397 / 117403 / 117433 elapsed above) |
| stage 3, all waves | ~12.5–13.5 h + queue (+ ~4.5 h entropy25) | waves in sequence |

## Commands (seraph login node; paths under /data/dlehddnjs245 only)

These are the round 4 commands, which use chained waves. Since round 5 the default is `SHARD_MODE=single`; its
commands are in "Seraph procedure (single-GPU backfill)". To get the chained behaviour described here, add
`SHARD_MODE=multi` to the `submit_headmix_eval.sh` lines.

```
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix
SHA=$(git rev-parse --short HEAD)                 # the commit that runs every stage
git status --porcelain -uno                       # must print nothing

# Stage 1 (creates logs/, prints the job id)
EXPECTED_SHA=$SHA DRY_RUN=1 bash scripts/submit_headmix_sensitivity.sh
EXPECTED_SHA=$SHA TEST_ONLY=1 bash scripts/submit_headmix_sensitivity.sh
EXPECTED_SHA=$SHA bash scripts/submit_headmix_sensitivity.sh          # -> STAGE1_JOB=<id>

# Stages 2 + 3 chained on stage 1 (assignment job afterok stage 1, wave 1 afterok assignment, waves afterany)
EXPECTED_SHA=$SHA STAGE1_JOB=<id> DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA STAGE1_JOB=<id> bash scripts/submit_headmix_eval.sh
# ... then, once the assignment job has written headmix_entropy25.json (optionally behind the top75 wave):
EXPECTED_SHA=$SHA WAVE=entropy25 DEP=afterany:$(awk -F'\t' '$5=="top75"{print $1}' \
    results/headmix_20261117/submitted_eval_jobs.tsv | paste -sd:) bash scripts/submit_headmix_eval.sh

# ... or by hand after stage 1 finished
PY=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
$PY scripts/headmix_aggregate.py --sens_dir results/headmix_20261117/sensitivity
$PY scripts/headmix_assign.py --table results/headmix_20261117/sensitivity/sensitivity_table.csv \
    --out_dir results/headmix_20261117/assign
$PY scripts/headmix_assign.py --rule entropy --ratio 0.25 \
    --table results/headmix_20261117/sensitivity/sensitivity_table.csv --out_dir results/headmix_20261117/assign
EXPECTED_SHA=$SHA WAVE=all DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA WAVE=all TEST_ONLY=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA WAVE=all bash scripts/submit_headmix_eval.sh       # or WAVE=top50, then top25, top75

# Same bytes as the INT4 baseline, question by question (exit 1 on any violation)
$PY scripts/headmix_check_bytes.py results/ovu/Qwen2-VL-7B-Instruct/headmix_top50_videomme_6k_pool_$SHA \
    --baseline /data/dlehddnjs245/projects/InfiniPot-V-wt/kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/vmmefull_q2_int4_kivi_g64_6k_pool_0923788_m
```

(`results/` and `logs/` are git-ignored, so outputs do not dirty the tree.)

## Seraph procedure (single-GPU backfill)

This is the procedure from round 5 on. On seraph the GPU queue is full (0 free GPUs). Each user may have at most 32
submitted jobs, array tasks included, and at most 16 GPUs. A job without a GPU may use only 1 CPU. A 4-GPU job
(`SHARD_MODE=multi`) waits until 4 GPUs are free at the same time. Under `SHARD_MODE=single` (the default) each run
is `sbatch --array=0-3 --ntasks=1 --gpus-per-task=1` with `TOTAL_SHARDS=4`. Each of the 4 shards starts as soon as
one GPU is free. The shards are the same as the baselines', and so are the scale (Video-MME 2,700; MLVU 2,156 with
`--exclude_calibration_videos 8`) and the EXP_TAG.

How a run behaves:
- **Sharding.** `eval_ovu_slurm.sbatch` honors a `TOTAL_SHARDS` set by the submitter: array task `i` runs shard
  `i x workers`. Without `TOTAL_SHARDS` it splits as before, into array tasks x workers.
- **Merge.** The last shard to finish merges the run (`scripts/merge_shards.py`, guarded by `.merge.lock`). To merge
  by hand, for example after a resubmitted shard or a failed merge:
  `$PYTHON_BIN scripts/merge_shards.py results/ovu/Qwen2-VL-7B-Instruct/<EXP_TAG>`.
- **Failed shards.** Find the shard that has no `shards/shard_0<i>_of_04/results.json` and resubmit only that shard,
  for example `SHARDS_SUBSET=1,3 CONFIGS=top50 BENCHES=mlvu ASSIGN_JOB=... bash scripts/submit_headmix_eval.sh`. This
  passes `--array=1,3` and keeps `TOTAL_SHARDS=4`. Do it after the run's other tasks have ended: while any job named
  `ipv-6k-<EXP_TAG>` is queued, the run is skipped.
- **Dependencies.**
  - The `rand*` runs have none. Their files do not depend on stage 1: if they are missing, the submit script writes
    them first with `scripts/headmix_assign.py --rule random --out_dir $ASSIGN_DIR --seed 0` (< 1 s of CPU on the
    login node; DRY_RUN / TEST_ONLY only print the command). The assign job later finds identical files and leaves
    them untouched. If the files differ, the assign job fails.
  - The `top*` and `entropy25` runs wait with `--dependency=afterok:<assign job>`, so their files need not exist at
    submit time; the jobs read them when they start. `WAVE=all` therefore includes entropy25. The new entropy rule
    has no shortfall.
- **Priority.** Each run gets `--nice = wave index x NICE_STEP` (default 1000). The waves are top50 = 0 (rand50 +
  top50), top25 = 1, top75 = 2, entropy25 = 3, so a later wave never gets higher scheduler priority than top50.
  Waves are not chained. `CHAIN=1` also makes each wave wait (`afterany`) for every job of the previous wave.
- **Queue cap.** The script counts your jobs, array tasks included (`squeue -u $USER -h -r`). It submits a run only
  if all of the run's tasks fit under `MAX_JOBS` (default 32), and it never splits a run. At the first run that does
  not fit, it stops and lists the runs it did not submit, in priority order. It skips a run whose `results.json`
  exists or that has a job named `ipv-6k-<EXP_TAG>` pending or running. So you can repeat the same command, by hand
  or from cron, to fill the queue as jobs finish.
- **Assign job.** With `STAGE1_JOB`, a queued `headmix-assign` job is reused, and no assign job is submitted once
  `assign/assign_summary.csv` exists. If an `ASSIGN_JOB` has ended and wrote `assign_summary.csv`, the runs no longer
  depend on it. If it ended without writing the file, the script refuses.
- **Filters.** `CONFIGS=rand50,top50` and `BENCHES=videomme,mlvu` limit the runs.

All commands run from `/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix`, at the new commit:

```
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix
# 1) the new commit (only while none of this worktree's jobs is queued or running, see below)
git fetch origin && git checkout --detach <sha>
SHA=$(git rev-parse --short HEAD); git status --porcelain -uno     # must print nothing
PY=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
# 2) the random controls: nothing to do, step 4 writes headmix_rand{25,50,75}.json if missing (by hand:
#    $PY scripts/headmix_assign.py --rule random --out_dir results/headmix_20261117/assign)
# 3) stage 1: 16 single-GPU array tasks
EXPECTED_SHA=$SHA DRY_RUN=1 bash scripts/submit_headmix_sensitivity.sh
EXPECTED_SHA=$SHA bash scripts/submit_headmix_sensitivity.sh                   # -> STAGE1_JOB=<S1>
# 4) assign job (afterok S1) + as many eval runs as fit under 32, in priority order
EXPECTED_SHA=$SHA STAGE1_JOB=<S1> WAVE=all DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA STAGE1_JOB=<S1> WAVE=all bash scripts/submit_headmix_eval.sh     # prints ASSIGN_JOB=<A>
# 5) whenever jobs have finished: the same with ASSIGN_JOB, which submits only the missing runs
EXPECTED_SHA=$SHA ASSIGN_JOB=<A> WAVE=all bash scripts/submit_headmix_eval.sh
```

Job budget at the first submit (step 4): 16 stage-1 tasks + 1 assign job = 17 leave 15 of the 32 slots. Runs are
whole (4 tasks each), so 3 runs fit: rand50 Video-MME, rand50 MLVU and top50 Video-MME (12 tasks; 29 of 32). The rand
runs can start at once, and top50 waits for the assign job. The other 11 runs are listed as not submitted.
- When stage 1 ends, 16 slots free up. Step 5 then adds top50 MLVU, rand25 x2 and top25 Video-MME (16 tasks).
- Each finished run frees 4 slots for the next run in priority order: top25 MLVU, rand75 x2, top75 x2,
  entropy25 x2.
- Pending jobs count toward the 32, including jobs that wait on a dependency.
- If the assign job fails, its `afterok` runs stay pending (`DependencyNeverSatisfied`) and hold slots. `scancel`
  them, fix stage 2, and repeat step 4 with `STAGE1_JOB` (or step 5 once `assign_summary.csv` exists).

The assign job (`scripts/headmix_assign.sbatch`) asks for `--ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G` (seraph
limits jobs without a GPU to 1 CPU and rejected `--cpus-per-task=2`). It sets
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` and has a 20-minute limit.

Stage 1 at this commit records the per-run wall time and peak memory: `prefill_s`, `total_s`,
`peak_mem_alloc_bytes` and `peak_mem_reserved_bytes` in every JSONL row, baseline and variant. The aggregator carries
them into `sensitivity_table.csv` as `variant_{prefill_s,total_s,peak_mem_alloc,peak_mem_reserved}_mean`, and the
baseline into `meta.baseline_cost` (see "Stage 1").

Do not check out another commit in this worktree while any of its jobs is queued or running. Jobs read the code when
they start, not when they were submitted. A later commit belongs in a second worktree (case (b) below).

## Seraph procedure (round 4, SHARD_MODE=multi)

Which case applies depends on whether stage 1 was already submitted from `/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix`
at a517597 (the commit before round 4: share-filtered entropy rule, no latency / memory fields). These are the round
4 commands. At round 5 and later, `submit_headmix_eval.sh` defaults to `SHARD_MODE=single`: prefix the eval commands
below with `SHARD_MODE=multi` to get the behaviour described here, or use the single-GPU procedure above.

### (a) Stage 1 not submitted yet: everything at the new commit

```
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix
git fetch origin && git merge --ff-only origin/exp/headmix-kv-1117   # only while none of its jobs is queued/running
SHA=$(git rev-parse --short HEAD); git status --porcelain -uno   # must print nothing
EXPECTED_SHA=$SHA DRY_RUN=1 bash scripts/submit_headmix_sensitivity.sh
EXPECTED_SHA=$SHA bash scripts/submit_headmix_sensitivity.sh                  # -> STAGE1_JOB=<id>
EXPECTED_SHA=$SHA STAGE1_JOB=<id> DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA STAGE1_JOB=<id> bash scripts/submit_headmix_eval.sh         # assign + waves top50/top25/top75
# once results/headmix_20261117/assign/headmix_entropy25.json exists (the assignment job has run):
DEP=afterany:$(awk -F'\t' '$5=="top75"{print $1}' results/headmix_20261117/submitted_eval_jobs.tsv | paste -sd:)
EXPECTED_SHA=$SHA WAVE=entropy25 DEP=$DEP DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA WAVE=entropy25 DEP=$DEP bash scripts/submit_headmix_eval.sh
```

Stage 1 then records `prefill_s`, `total_s` and peak memory per run, and the chained assignment job writes the
new `entropy25` files.

### (b) Stage 1 + chain already submitted at a517597: do not cancel

The queued stage-1 array, its assignment job and the top50 / top25 / top75 waves stay as they are. Their
assignment job still runs the old filtered entropy rule (it may write an old-rule `headmix_entropy25.json` or a
shortfall report; the old chain submitted no entropy25 wave). A second worktree at the new commit adds the new
entropy rule after it:

```
O=/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix                     # original worktree: never check out here
E=/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix-ent                 # second worktree, new commit
RES=$O/results/headmix_20261117
git -C $O fetch origin                                                     # updates refs only, not $O's files
git -C $O worktree add --detach $E <new sha>   # detached: the branch is checked out in $O
cd $E && mkdir -p logs && SHA=$(git rev-parse --short HEAD) && git status --porcelain -uno   # must print nothing
OLD_ASSIGN=$(squeue -u $USER -h -n headmix-assign -o %i)                  # or the "(assign) ... -> job" line of the old submit
# Entropy rule only (CPU), on the old chain's table; SENS_DIR / ASSIGN_DIR default to $RES/sensitivity, $RES/assign
ENTROPY_ONLY=1 sbatch --parsable --export=ALL --dependency=afterok:$OLD_ASSIGN scripts/headmix_assign.sbatch
# once $RES/assign/headmix_entropy25.json exists and $RES/assign/entropy25_report.json says "entropy_nofilter", ok:
DEP=afterany:$(awk -F'\t' '$5=="top75"{print $1}' $RES/submitted_eval_jobs.tsv | paste -sd:)
WT=$E RESULTS=$RES EXPECTED_SHA=$SHA WAVE=entropy25 DEP=$DEP DRY_RUN=1 bash scripts/submit_headmix_eval.sh
WT=$E RESULTS=$RES EXPECTED_SHA=$SHA WAVE=entropy25 DEP=$DEP bash scripts/submit_headmix_eval.sh
```

- The ENTROPY_ONLY job moves the old chain's `headmix_entropy25.json` (if any) to `.stale` and overwrites
  `entropy25_report.json`; only its result passes `--check_report` of the new commit (rule `entropy_nofilter`).
  Never submit `WAVE=entropy25` from `$O`.
- If the old assignment job fails, the ENTROPY_ONLY job never starts (`DependencyNeverSatisfied`): `scancel` it
  and fix stage 2 first.
- The entropy25 runs are tagged `headmix_entropy25_<bench>_6k_pool_<new sha>` and write to `$E/results/ovu/...`;
  their random control `rand25` ran at a517597. The evaluation code (`qwen_inference_ovu.py`, `quant_kv.py`) is
  identical between a517597 and the new commit. Round 4 changed only the headmix scripts, tests and docs. Round 5
  changed `scripts/eval_ovu_slurm.sbatch`, but only in how shards are numbered when the submitter sets
  `TOTAL_SHARDS`; the shards and arguments are unchanged. So the two runs are comparable.
- Stage-1 latency / memory (`total_s`, `peak_mem_*`) are **not recorded** in this case: the shards were produced by
  the a517597 code (only `prefill_s`). Do not retrofit them (no rerun or edit of those shards to add them); the
  `variant_*_mean` / `baseline_cost` fields of the table stay empty / null.
- Jobs: 16 stage-1 tasks + 1 assign + 12 eval jobs + 1 ENTROPY_ONLY = 30 ≤ 32 while stage 1 is queued; the 2
  entropy25 jobs come after stage 1 has finished.
- **Never `git checkout` (or pull / reset) the original headmix worktree `$O` while its jobs are queued or
  running**: SLURM jobs read the scripts and Python code from the worktree when they start, not when they were
  submitted, so a checkout would silently run queued stage-1 / eval jobs at another commit. The same holds for `$E`
  while its jobs are queued. Remove `$E` (`git -C $O worktree remove $E`) only after its jobs have finished.

## Baselines to compare

All Qwen2-VL-7B, 6K pooling on, the arguments above with `--kv_bits 16` / `--kv_bits 4 --kv_quantizer kivi
--kivi_group_size 64` / `--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <mlvu_v8_t4096>` instead of
`--kv_bits mixed --head_bits ...`:

| | FP16 | INT4 KIVI g64 (avg 4 bits) | INT2 OSCAR (avg 2 bits) | commit |
| --- | --- | --- | --- | --- |
| Video-MME | 117348 | 117397 | 117433 (2 shards) | 0923788 |
| MLVU | 117383 | 117403 | 117443 (1 shard) | 50092c4 |

The MLVU baselines ran all 2,174 questions; their 2,156-question scores (the same 8 calibration videos removed, matched
by `<task dir>/<file>`) are in the 11/13 aggregation (`eqtok_agg_6k_pool_1113.md`, column "MLVU 2,156"), e.g. 117403:
task mean 66.32, question mean 68.97 (1487/2156). The head-mix MLVU runs evaluate exactly those 2,156 questions.

Commit differences: 50092c4 = 0923788 + per-question decode-speed logging only (no change to selection, storage
or answers). This branch adds `--kv_bits mixed` on top of 50092c4; without it nothing changes, and all-4 / all-2
`head_bits` reproduce the INT4 / INT2 caches and logits bit for bit on CPU (`tests/test_headmix_e2e.py`). The
expected order is INT2 ≤ randK ≤ topK ≤ INT4 in accuracy at `avg_kv_bits` 2 < 2.5 / 3 / 3.5 < 4, with the
mixed runs keeping more tokens than INT4 in the same bytes; that is the hypothesis being tested, not a result.

## Long-distance rule `longdist` (2026-11-18)

Dongwon 11/18 11:00 (InfiniPot-V room): "그 다음으로는 동일한 budget에서 앞선 long distance를 보호하는 방법과 random한
방법도 비교하는 실험 추가". One more selection rule at the top / rand budgets; random, top, all-4-bit and all-2-bit
are the existing 91dafb6 runs and are not re-run.

- Source: `avg_attn_dist_heads_<video>.npy` of the 11/17 attention-position figures, 4 videos (slot00 MLVU
  egocentric, slot01 MLVU needle, slot02 Video-MME short, slot03 Video-MME long), each float32
  `(28 layers, 28 query heads, 256 position bins)`: average attention distance in tokens. Reduced by
  `scripts/headmix_dist_table.py` to `data/headmix/avg_attn_dist_qheads_20261117.csv` (mean over the bins per video,
  then the plain mean over the 4 videos; input sha256 in the `.meta.json`).
- Grouping: bits are per KV head (`head_bits [28][4]`), so a KV head's value is the mean of its 7 query heads
  (`q_head // 7`, the GQA order of `repeat_kv`).
- Selection: KV heads ranked by that value, longest first (ties: flat index), the first 28 / 56 / 84 of 112
  (25 / 50 / 75 %) 4-bit KIVI, the rest 2-bit OSCAR. One ranking, so the three sets are nested.
- `scripts/headmix_assign.py --rule longdist --dist_table <csv> --out_dir <dir>` writes
  `headmix_longdist{25,50,75}.json`, `longdist_rank.csv`, `longdist_summary.json`.
- Submission from a second worktree, only this wave (WAVE=all is unchanged and does not include it):

      cd /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix-longdist && \
      WT=$PWD RESULTS=$PWD/results/headmix_longdist_20261118 EXPECTED_SHA=<sha> WAVE=longdist \
      bash scripts/submit_headmix_eval.sh

  6 runs (3 ratios x Video-MME / MLVU-2156), each `--array=0-3` single-GPU shards (24 single-GPU tasks), nice 4000
  (after the original waves), no dependency on the assign job.
