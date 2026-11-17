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
   videos. Also dumps the InfiniPot-V eviction score of every video token for all 28 layers (baseline pass).
2. **Assignment** (`scripts/headmix_aggregate.py`, `scripts/headmix_assign.py`, CPU): one row per head, then
   six `--head_bits` files: the 25 / 50 / 75 % most sensitive heads 4-bit (`top25/50/75`) and the same counts
   at random (`rand25/50/75`).
3. **Evaluation** (`scripts/submit_headmix_eval.sh`): the six files on Video-MME and MLVU with the baseline
   arguments plus `--kv_bits mixed --head_bits <file>` (12 runs).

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

Recorded outputs (with `mixed` only, so other configs are unchanged):

| where | fields |
| --- | --- |
| `results.json` `experiment_config` (kept by `merge_shards.py`) | `kv_bits: "mixed"`, `kv_quantizer: "kivi+oscar"`, `head_bits` (the matrix), `head_bits_path`, `head_bits_sha256`, `avg_kv_bits` (mean over the 112 heads), `n_heads_4bit`, `n_heads_2bit`, the KIVI fields (`kivi_group_size`, `kivi_residual`) if a head is 4-bit and the OSCAR fields if a head is 2-bit |
| `accuracy.json` | `avg_kv_bits`, `n_heads_4bit`, `n_heads_2bit`, `head_bits_path`, `head_bits_sha256` |
| every result row (`partial.jsonl`, `results.json`) | `kv_bytes` (all heads), `kv_bytes_4bit`, `kv_bytes_2bit`; `retained_vision_tokens_per_head`, `quant_tokens_per_head`, `fp16_tokens` as means over the 112 heads; `retained_vision_tokens_per_head_4bit` / `_2bit` (mean over the heads of that width); `retained_vision_tokens_per_kv_head` (`[28][4]`); peak memory, `inference_time`, `prefill_time`, `decode_tok_per_s` as for every run |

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
| `kept_tokens_head`, `kept_tokens_base`, `kept_tokens_layer_others_mean` | retained vision tokens of head `h` in the variant and in the baseline; mean of the other 3 heads of its layer in the variant |
| `kv_bytes`, `kv_bytes_2bit`, `kv_bytes_base` | cache bytes after the prefill |

Layers before `h // 4` see identical caches in both runs (same inputs, same compressions), so `attn_out_mse` is
the effect of head `h`'s cache alone; later layers also see the changed hidden states.

Sharding and resume: `--shard_index i --num_shards 16` takes heads `7i .. 7i + 6` (`--head_start/--head_end`
also works). Every task recomputes the all-4 baseline of each video (deterministic; the baselines of the 16 tasks
should agree, which `headmix_aggregate.py` checks), so the tasks are independent. Rows go to
`<OUT_DIR>/shards/shard_XX_of_16.jsonl` (one JSON line per baseline and per variant, flushed) and
`shard_XX_of_16.json` (heads, videos and their source, settings, git commit, progress); a rerun skips finished
(video, head) pairs and videos whose pairs are all done.

`<OUT_DIR>` = `$OUT_DIR` or `--out_dir`, default
`/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity/`.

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
- `sensitivity_table.json`: the rows plus meta: shards, videos, expected / found / missing pairs, the vis_share
  path and sha256, baseline answer per video and whether all shards agreed, git commits.

It exits 1 if any of the 112 x 8 pairs is missing (`--allow_missing` to inspect anyway).

`scripts/headmix_assign.py --table <OUT_DIR>/sensitivity_table.csv --out_dir <ASSIGN_DIR>` writes
`headmix_{top,rand}{25,50,75}.json` and `assign_summary.csv`:

- `topK`: the round(112 K / 100) = 28 / 56 / 84 most sensitive heads 4-bit, the rest 2-bit. Sensitivity
  `--metric` (default `kl_full_mean`), ties by `--tiebreak` (default `attn_out_mse_mean`), then by flat index.
- `randK`: the same counts, `rng = numpy.random.default_rng(0)` (`--seed`), then
  `rng.choice(112, n, replace=False)` for 25, 50, 75 % in that order. One generator, three draws: the sets are
  reproducible and independent of each other (not nested).
- Each file: `head_bits` [28][4], `avg_kv_bits` (2.5 / 3.0 / 3.5), `n_heads_4bit`, `n_heads_2bit`, `ratio`,
  `rule`, `heads_4bit` (flat indices), metric / tiebreak or seed and draw, `source_table` and its sha256.

`ASSIGN_DIR` default: `/data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/assign/`.

## Stage 3: evaluation

`scripts/submit_headmix_eval.sh` submits `scripts/eval_ovu_slurm.sbatch` 12 times (6 files x {videomme, mlvu}) with
the baselines' environment and arguments:

```
env PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python \
    VIRTUAL_ENV=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv \
    MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=<videomme|mlvu> METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 \
    MAX_FRAMES=768 EXP_TAG=headmix_<cfg>_<videomme|mlvu>_6k_pool_<shortsha> \
  sbatch --parsable --export=ALL --array=0 --ntasks=4 --gpus-per-task=1 -t 30:00:00 -J ipv-6k-<tag> \
    scripts/eval_ovu_slurm.sbatch --kv_bits mixed --head_bits <ASSIGN_DIR>/headmix_<cfg>.json --kivi_group_size 64 \
    --oscar_rotation_dir <mlvu_v8_t4096> --adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 \
    --query_ratio 0.125 --tar_ratio 0.5
```

`<mlvu_v8_t4096>` = `/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/2bit-quantization-submodule-7fe1cc/results/oscar/Qwen2-VL-7B-Instruct/mlvu_v8_t4096`
(the INT2 baselines' rotations). Results: `<worktree>/results/ovu/Qwen2-VL-7B-Instruct/<EXP_TAG>/`.

GPU plan. Per-user limits: 16 GPUs, 32 submitted jobs (array tasks count). One job per run with `--array=0
--ntasks=4 --gpus-per-task=1` uses `eval_ovu_slurm.sbatch`'s worker mode: TOTAL_SHARDS = 1 array task x 4 workers
= 4 shards, the same video split as the baselines' 4 array tasks x 1 worker (shard count does not change results).
12 jobs = 12 submitted jobs and 48 GPU-shards; 4 runs (16 GPUs) run at a time. Submission order: configs `top50
rand50 top25 rand25 top75 rand75` (the 3-bit pair first, the most informative comparison), each as Video-MME then
MLVU, so the two benchmarks progress together and Video-MME is never behind. Chained with stage 1 the queue holds at
most 16 + 1 + 12 = 29 jobs, under 32 if nothing else of the user is queued.

The script refuses unless the worktree is at `EXPECTED_SHA`, no tracked file is modified
(`git status --porcelain -uno`) and `PYTHON_BIN` is executable; `DRY_RUN=1` prints the commands, `TEST_ONLY=1`
runs `sbatch --test-only`, a run whose merged `results.json` exists is skipped, submitted job ids go to
`results/headmix_20261117/submitted_eval_jobs.tsv`.

### Runtime (placeholders)

| stage | estimate | basis |
| --- | --- | --- |
| stage 1, per task | 8 videos x 8 prefills (1 baseline + 7 variants) = 64 prefills of a 768-frame MLVU video + 8 video loads | TBD: per-question `prefill_time` of the INT4 MLVU baseline 117403 x 64 (+ 8 x load). The 3 h limit assumes < 2.5 min per prefill; raise `-t` if 117403's `prefill_time` is above that |
| stage 1, wall | 16 tasks in parallel (16 GPUs) | = one task |
| assignment | < 1 min CPU | |
| stage 3, per run | ≈ the INT4 / INT2 baseline run time with 4 shards (≤ 30 h limit as the baselines) | TBD from 117397 / 117433 / 117403 / 117443 elapsed |
| stage 3, wall | 12 runs, 4 at a time | ≈ 3 x one run |

## Commands (seraph login node; paths under /data/dlehddnjs245 only)

```
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix
SHA=$(git rev-parse --short HEAD)                 # the commit that runs every stage
git status --porcelain -uno                       # must print nothing

# Stage 1
mkdir -p results/headmix_20261117/sensitivity/logs
sbatch --test-only scripts/headmix_sensitivity.sbatch
STAGE1=$(sbatch --parsable scripts/headmix_sensitivity.sbatch)

# Stages 2 + 3 chained on stage 1 (assignment job afterok stage 1, evals afterok assignment)
EXPECTED_SHA=$SHA STAGE1_JOB=$STAGE1 DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA STAGE1_JOB=$STAGE1 bash scripts/submit_headmix_eval.sh

# ... or by hand after stage 1 finished
PY=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python
$PY scripts/headmix_aggregate.py --sens_dir results/headmix_20261117/sensitivity
$PY scripts/headmix_assign.py --table results/headmix_20261117/sensitivity/sensitivity_table.csv \
    --out_dir results/headmix_20261117/assign
EXPECTED_SHA=$SHA DRY_RUN=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA TEST_ONLY=1 bash scripts/submit_headmix_eval.sh
EXPECTED_SHA=$SHA bash scripts/submit_headmix_eval.sh
```

(`results/` is git-ignored, so outputs do not dirty the tree.)

## Baselines to compare

All Qwen2-VL-7B, 6K pooling on, the arguments above with `--kv_bits 16` / `--kv_bits 4 --kv_quantizer kivi
--kivi_group_size 64` / `--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <mlvu_v8_t4096>` instead of
`--kv_bits mixed --head_bits ...`:

| | FP16 | INT4 KIVI g64 (avg 4 bits) | INT2 OSCAR (avg 2 bits) | commit |
| --- | --- | --- | --- | --- |
| Video-MME | 117348 | 117397 | 117433 (2 shards) | 0923788 |
| MLVU | 117383 | 117403 | 117443 (1 shard) | 50092c4 |

Commit differences: 50092c4 = 0923788 + per-question decode-speed logging only (no change to selection, storage
or answers). This branch adds `--kv_bits mixed` on top of 50092c4; without it nothing changes, and all-4 / all-2
`head_bits` reproduce the INT4 / INT2 caches and logits bit for bit on CPU (`tests/test_headmix_e2e.py`). The
expected order is INT2 ≤ randK ≤ topK ≤ INT4 in accuracy at `avg_kv_bits` 2 < 2.5 / 3 / 3.5 < 4, with the
mixed runs keeping more tokens than INT4 in the same bytes; that is the hypothesis being tested, not a result.
