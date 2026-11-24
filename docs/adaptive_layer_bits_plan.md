# PLAN: adaptive layer-wise 2-bit / 4-bit KV selection (2026-11-24)

Owner order (Dongwon, 2026-11-24 20:00 KST): "top-k 방식 말고 adaptive하게 선정하는 방법을 고안해서 실험까지 진행. 자율적으로 진행."
Branch `exp/adaptive-layer-bits-1124` (from 67eab54), worktree `/data/dlehddnjs245/projects/InfiniPot-V-wt/adaptive-bits`.

## 1. Where we are (numbers quoted from `adaptive-bits-ctx/ctx/`)

Current layermix (docs/layermix.md): a FIXED list of 2-bit OSCAR layers per run (rest 4-bit KIVI g64), chosen from the
average attention distance of 1-4 videos. The byte cap (6K, BLOCK 46 / COMPRESS 34) is split evenly over the 28 layers,
so every condition has the same KV bytes; a 2-bit layer stores about twice as many tokens in its share.

| condition (2-bit layers) | Video-MME avg, 2,700 q | MLVU micro, 2,156 q |
|---|---|---|
| all4 (0) | 0.6341 (`layermix_allsplits_mlvu_summary.csv`, row all4/avg) | 68.97 (`mlvu_scatter_report.md` row MLVU Overall/all4: 68.9703) |
| all2 (28) | 0.6241 (row all2/avg) | 68.78 (`mlvu_scatter_report.md` row MLVU Overall/all2: 68.7848) |
| first4lo / last4lo / long4lo / short4lo / rand4lo_seed0 (4) | 0.6419 / 0.6381 / 0.6348 / 0.6333 / 0.6393 (rows */avg) | 68.14 / 68.09 / 68.55 / 68.46 / 68.00 (`mlvu_summary.csv`, acc_micro_2156) |
| red4_blue2 / blue4_red2 / rand4_seed0 (14) | 0.6363 / 0.6307 / 0.6267 (rows */avg) | 68.37 / 69.39 / 69.16 (`mlvu_summary.csv`) |

Observations that drive the design:
- Video-MME short: every condition keeps about 100 % of the video tokens, so the budget does not bind and differences
  come only from quantization error (§5-2 of the notion page). Long: retained fraction 26.7 % (all4) to 53.1 % (all2)
  (§5-2). MLVU: 13,430 (all4) to 25,735 (all2) retained vision tokens per head (§10-2).
- Which layers to put at 2 bits flips between benchmarks: long-distance 2-bit is worst on Video-MME long (long4lo
  0.5300, row long4lo/long; notion §3 "53.00") and best on MLVU (blue4_red2 69.39). The ranking was measured on 1-4
  videos and changes when the attention sink is removed (§8-§9).
- Single runs, differences mostly < 1 %p (notion §11).

So a fixed list cannot be right for every video: whether 2 bits helps a layer depends on (a) whether the video is long
enough for eviction to bind at all and (b) how much that layer loses by eviction versus by 2-bit noise.

## 2. Hypothesis

H1. For each layer and each video, the better of "4-bit with N4 tokens" and "2-bit with N2 ~ 2 N4 tokens" (same bytes)
can be predicted online from that layer's own attention-output error under the two options, measured on the first
compression block with the retention the video will need at the end. Selecting 2-bit layers by this predicted gain
should (i) never hurt short videos (no eviction -> predicted gain < 0 -> few or no 2-bit layers), and (ii) on long
videos pick the layers where more tokens matter more than precision.

H2 (control of H1). A per-video online version of the existing heuristic (sink-removed attention distance, ranked per
video instead of fixed from 1-4 videos) is not enough: the distance alone does not see the precision side.

Not claimed: anything about head-wise mixing, decode speed, or re-deciding later in the video.

## 3. Methods (all decided online, per video, at the first compression)

Shared machinery
- Query tap: during the first block's forward, every layer keeps the post-RoPE queries of the last frame of the block
  (the T newest tokens, all 28 query heads), plus the attention scaling. Cost: 28 x [28, T, 128] bf16 (about 26 MB at
  T = 130); freed after the decision.
- Decision point: right before the first `cache.compress` of the video in `_block_wise_prefill_quant` (after block 1,
  46 frames at 6K). At that moment no token of any layer is quantized yet (the INT path quantizes only inside
  compress), so the cache can be rebuilt with the chosen bits by moving the FP16 tensors (`fp_k`, `fp_v`, `seen`) into
  a new `HeadMixKVCache`; nothing is re-quantized. From there the run is exactly a static `--layer_bits` run with the
  chosen bits (tested: same cache tensors and logits).
- Bits are then fixed for the rest of the video (no 4->2 downgrade later: it would need re-quantizing stored KIVI4 codes
  into OSCAR2, a second rounding, and would break the equality with static runs).
- The prefill does not see the question (question tokens come after the video), so every question of a video gets
  the same decision; each question re-runs the prefill and logs its own decision (they should agree).
- Score convention: a higher score means "prefer 2 bits". Ties: lower layer index first (stable sort). A non-finite
  score is treated as -inf and the row is flagged.

M1 `probe_topk` (trade-off probe, exact budget). For each layer l and b in {4, 2}:
1. Expected final retention of a b-bit layer for this video: capacity of the layer's steady-state byte share
   (`budget_post / 28` minus its FP16 system + recent frames and key statistics) in b-bit tokens per head, divided by
   the past vision tokens of the whole video `(total_frames - R) x T`: `rho_b = min(1, N_b / N_total)`.
2. Trial compression on a throw-away copy of the layer: the real `QuantKVLayer.compress` (same InfiniPot-V TaR + VaN
   selection, pooling, KIVI g64 / OSCAR format) with a byte target that keeps `rho_b` of the block's candidates.
3. `e_l(b) = ||O_b - O_ref||_F / ||O_ref||_F`, O = attention output of the tapped queries, O_ref over the full FP16 KV.

   Score `g_l = e_l(4) - e_l(2)` (> 0: the 2-bit option loses less). The K layers with the largest g are 2-bit.
   Exactly K per video. No tuned constant: K is the budget, the queries (last frame) and the retention model follow
   from the run settings.

M2 `probe_cap` (threshold with a cap; variable count). Same scores; 2-bit layers = `{l : g_l > 0}`, at most K (largest
   g first). The threshold 0 is not tuned: it is the point where the probe predicts equal error. Count varies per video
   in [0, K]; the cap holds the budget per video as an upper bound (mean bits >= 3.0 for K = 14, >= 3.714 for K = 4);
   the realized mean / min / max is reported. With the equal per-layer byte split, KV bytes are identical for every
   assignment, so this is the knapsack "minimize the summed estimated error subject to at most K low-bit layers"
   solved exactly (each layer's choice is independent; the cap binds only if more than K layers gain).

M3 `dist_topk` (online sink-removed attention distance, exact budget). Per layer, with the tapped queries: attention
   probabilities over the block's keys, drop the system tokens and the first frame (the "first key bin" of the owner's
   sink analysis, notion §8), renormalize, distance = sum p_j (pos_q - pos_j) / (pos_q - first kept position),
   averaged over query heads and query tokens (0..1). The K longest-distance layers are 2-bit: the direction of the
   MLVU-best fixed condition blue4_red2 (long-distance layers 2-bit, more tokens where attention reaches far). This
   is an online, per-video, sink-removed version of the current heuristic (tests H2); it is a top-k of a score, the
   non-top-k method is M2.

Fallbacks
- No compression in the video (it fits in one block): nothing is ever quantized, bits are irrelevant; logged as
  `decision_step: null, fallback: "no_compression"`, `n_2bit_layers: null`, excluded from the count statistics.
- Non-finite score of a layer: ranked last (never chosen by M2), `nonfinite_layers` logged. All non-finite: M1 / M3
  take the K lowest-index layers (= first4lo / first-K), M2 takes none; `fallback: "all_scores_nonfinite"`.
- A missing query tap is a bug: RuntimeError, no silent fallback.

Calibration: none needed. If a constant ever has to be set, only the 8 OSCAR calibration videos may be used
(`calibration.json` of the rotation dir: 6_anomaly_reco/surveil_20, 4_count/count_126, 3_ego/ego_35,
2_needle/needle_32, 5_order/order_126, 1_plotQA/movie101_66, 7_topic_reasoning/AWA-6, 6_anomaly_reco/surveil_24;
18 questions, the ones excluded from the 2,156 report; `qwen_inference_ovu.calibration_exclusion`).

## 4. Budgets (memory comparability)

- KV bytes: identical to every layermix run by construction (same 6K cap, same equal per-layer split).
- Mean bits: `--adaptive_budget_low_layers K`. K = 14 (mean 3.0 bits, as red4_blue2 / blue4_red2 / rand4_seed0) and
  K = 4 (mean 3.714, as long4lo / short4lo / first4lo / last4lo / rand4lo_seed0). M1 / M3 hold K exactly per video,
  M2 holds it as a per-video cap and reports the realized mean.

## 5. Related work (checked on the web 2026-11-24 unless marked)

- KVTuner (Li et al., ICML 2025, arXiv 2502.04420): layer-wise sensitivity to KV quantization; mixed precision chosen
  OFFLINE (search with intra-layer pruning / inter-layer clustering). We decide online per video instead. Exact
  sensitivity metric they use: 검토 필요.
- More Tokens, Lower Precision (Zhang et al., Findings of EMNLP 2025, arXiv 2412.12706): same budget, more tokens at
  lower precision ("quantized pruning") often beats fewer tokens at high precision. Our M1 / M2 make that trade-off per
  layer and per video.
- CAKE (Qin et al., ICLR 2025, arXiv 2503.12491): per-layer cache budgets from attention spatial dispersion and
  temporal shift, measured online. Motivates an online per-layer attention statistic (M3); we allocate bits, not
  token budgets.
- SqueezeAttention (arXiv 2404.04793): layer budgets on the fly from layer importance (cosine similarity before / after
  attention). Alternative cheap statistic, not used.
- PM-KVQ (arXiv 2505.18610, ICLR 2026): block-wise memory allocation giving higher bit width to more sensitive blocks,
  progressive bit lowering; calibration-based. Our "no later downgrade" choice is the opposite design point.
- MiKV (arXiv 2402.18096) and ZipCache (NeurIPS 2024, arXiv 2405.14256): token-wise mixed precision by importance; not
  layer-wise. KVQuant (Hooper et al., arXiv 2401.18079): per-channel key quantization, sensitivity-weighted non-uniform
  datatypes; layer-wise mixed precision is not its topic (검토 필요 for any finer claim).
- KIVI (arXiv 2402.02750) / OSCAR (arXiv 2605.17757): the 4-bit / 2-bit formats already in quant_kv.py.

## 6. Exact code changes

- `adaptive_bits.py` (new): `select_low_layers(scores, k, method)` (pure, deterministic), `QueryTap`,
  `expected_keep_fraction`, `trial_target_bytes`, `probe_layer_errors`, `sink_removed_distance`,
  `transplant_fp16(old, new)`, constants `ADAPTIVE_METHODS`, `QUERY_FRAMES = 1`, `SINK_FRAMES = 1`, `CAP_THRESHOLD = 0`.
- `quant_kv.py`: `QuantKVLayer.query_tap = None` attribute, called at the top of `attend` when set (one `is not None`
  check otherwise). Nothing else.
- `qwen_inference_ovu.py`: `OfflineVideoEval(layer_bits_adaptive=None, adaptive_budget_low_layers=None)`; validation
  (needs kv_bits mixed, exclusive with head_bits / layer_bits, 1 <= K < layers); placeholder bits all-4 until the
  decision; `_new_quant_cache(system_size, bits=None, head_bits=None)`; decision hook in `_block_wise_prefill_quant`
  right before the first compress; per-question `adaptive_layer_bits` dict + flat `n_2bit_layers`, `low_bit_layers`;
  config / accuracy.json provenance (method, K, constants, version); efficiency summary mean / min / max of
  `n_2bit_layers` (only when present). CLI `--layer_bits_adaptive {probe_topk,probe_cap,dist_topk}`,
  `--adaptive_budget_low_layers K`. Without the flag every code path is unchanged.
- `scripts/submit_layermix_eval.sh`: CONDS `ada_<method>_lo<K>` -> `--kv_bits mixed --layer_bits_adaptive <method>
  --adaptive_budget_low_layers <K> --kivi_group_size 64 --oscar_rotation_dir $ROT_DIR`; same tag / job-name scheme,
  works with DATASET=mlvu, SPLITS, SMOKE, greedy by default; refuses if the checkout lacks the flag.
- `scripts/layermix_summary.py`: medium and MLVU runs, and per condition mean / min / max `n_2bit_layers`, undecided
  count, mean retained vision tokens (all, 4-bit, 2-bit layers).
- `tests/test_adaptive_layer_bits.py`, `docs/adaptive_layer_bits.md`.

## 7. Settings and scale

Exactly the layermix runs: Qwen2-VL-7B, InfiniPot-V 6K pooling-on (BLOCK 46 / COMPRESS 34, MAX_FRAMES 768,
`--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --query_ratio 0.125 --tar_ratio 0.5`), KIVI g64
4-bit, OSCAR 2-bit with the 117433 rotations, greedy. Per condition: Video-MME short (2 shards), medium (2 shards,
SHORT_SHARDS), long (4 shards), and MLVU full set (8 shards; 2,156-question number computed afterwards) = 16 jobs.

GPU time per condition (summed inference_time, `layermix_allsplits_mlvu_summary.csv` n x latency_s): red4_blue2 short
2.48 + medium 6.24 + long 6.82 + MLVU 15.94 = 31.5 GPU-h (all4 31.3, blue4_red2 31.8). With the wall / inference ratio
1.044 of docs/layermix.md and an assumed <= 5 % probe overhead (to be measured in the smoke: `adaptive_decision_time_s`)
about 35 GPU-h per condition. Longest shard: medium 450 q x ~25.7 s = 3.2 h < 6 h limit.

Recommended first round: 4 conditions, about 140 GPU-h, 64 one-GPU jobs (submit in two waves under the 16-GPU / 32-job
limits):
1. `ada_probe_topk_lo4`  (vs first4lo / last4lo / long4lo / short4lo / rand4lo_seed0)
2. `ada_probe_topk_lo14` (vs red4_blue2 / blue4_red2 / rand4_seed0)
3. `ada_probe_cap_lo14`  (variable count 0..14; compare by realized mean bits; covers the lo4 range too)
4. `ada_dist_topk_lo14`  (H2: online version of the MLVU-best heuristic)
Optional 5-6: `ada_probe_cap_lo4`, `ada_dist_topk_lo4`.
Before the round: SMOKE=1 for the 4 conditions (2 questions each), check the `[adaptive-bits]` log lines, the decision
time, `kv_budget_ok`, and that the realized 4-bit / 2-bit retained fractions on a long video are near the probe's
`keep_frac_4bit` / `keep_frac_2bit`.

## 8. Success / failure criteria (fixed before the runs)

Primary metrics: Video-MME average over 2,700 questions and MLVU micro accuracy over 2,156 questions. Paired
per-question comparison (`scripts/paired_compare.py`, McNemar) against all4 and against the best fixed condition of
the same budget.
- Success: an adaptive condition is >= all4 AND >= every fixed condition of the same budget on both benchmarks
  (no fixed list does this today: at K = 14 red4_blue2 leads Video-MME, blue4_red2 leads MLVU).
- Partial: >= all4 on both and >= the median fixed condition of its budget on both.
- Failure: below all4 on both, or below the random control of its budget (rand4lo_seed0 / rand4_seed0) on both.
- Mechanism checks (whatever the accuracy): M2 picks fewer 2-bit layers on short than on long videos; per-video
  layer choices are not constant (otherwise the method collapsed to a fixed list); questions of one video agree.
- Single runs: differences under ~1 %p are reported as not resolved unless McNemar p < 0.05.

## 9. Test plan (CPU, tiny random Qwen2.5-VL of tests/test_quant_kv.py)

- Selection logic on synthetic scores: exact K, ties by layer index, NaN handling, cap with threshold 0, all-NaN
  fallback, invalid K / method errors.
- Keep-fraction and trial target: the trial keeps the requested number of tokens (OSCAR exactly, KIVI at least).
- Rebuild: an adaptive prefill equals a static `--layer_bits` prefill with the bits it chose (cache tensors and
  logits); per-video bits differ between two videos when scores differ (mixed bits per video in one evaluator).
- No-compression video: decision null, fallback logged.
- CLI validation; config / accuracy.json provenance; efficiency summary keys only when present.
- Regression: without the flag, static layermix prefills give the same cache / logits as the pre-change code
  (67eab54 modules run in a subprocess), and every configs/layermix/*.json gives the same bits.
- Submit script DRY_RUN for the new conds (Video-MME 3 splits and MLVU), job names, flags; layermix_summary rows.
