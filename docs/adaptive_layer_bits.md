# Adaptive layer-wise 2-bit / 4-bit KV (layermix, `--layer_bits_adaptive`)

Owner order (Dongwon, 2026-11-24 20:00 KST): "top-k 방식 말고 adaptive하게 선정하는 방법을 고안해서 실험까지 진행."
Design, hypotheses, budgets and success criteria: `docs/adaptive_layer_bits_plan.md`. Code: `adaptive_bits.py`.

## Idea in plain words

Layermix (docs/layermix.md) gives every decoder layer 4 bits (KIVI g64) or 2 bits (OSCAR) from a fixed list. All
layers get the same bytes, so a 2-bit layer keeps about twice as many tokens. Whether that helps depends on the video:
a short video fits in the budget anyway (2 bits only adds noise), a long one loses tokens (more tokens may matter
more than precision), and layers differ in how much they lose by either. So the list is chosen per video:

1. The first block (46 frames at 6K) is prefilled as usual. During its forward every layer keeps the queries of the
   block's last frame (`QueryTap`).
2. Right before the video's first compression, every layer gets a score (below) and the 2-bit layers are picked.
3. Nothing has been quantized yet at that point, so the cache is rebuilt with the chosen bits by moving its FP16
   tokens; from here the video runs exactly like a static `--layer_bits` run with those bits (tested). The bits stay
   fixed until the end of the video.

Methods (`--layer_bits_adaptive`), K = `--adaptive_budget_low_layers`:

| method | score per layer (higher = 2 bits) | 2-bit layers per video |
|---|---|---|
| `probe_topk` | `err(4 bit) - err(2 bit)`: relative error of the attention output of the tapped queries after a trial compression of the block in each format, each keeping the share of tokens that format can keep at the end of this video | exactly K (largest scores) |
| `probe_cap` | same | the layers with score > 0, at most K: varies per video in 0..K |
| `dist_topk` | sink-removed attention distance of the tapped queries (system tokens and first frame dropped, renormalized, normalized by the reachable distance) | exactly K (longest distance) |

The trial compression is the real `QuantKVLayer.compress` (InfiniPot-V TaR + VaN, pooling, KIVI / OSCAR) on a copy
that shares the FP16 tensors and is dropped afterwards. The share of tokens of format b is
`min(1, capacity of the layer's steady-state byte share in b-bit tokens / past vision tokens of the whole video)`.
Ties go to the lower layer index; a non-finite score ranks last.

No constant is tuned: K is the budget, the threshold of `probe_cap` is 0 (equal predicted error), the queries are the
last frame, the sink is the system tokens + first frame. If one ever has to be calibrated, only the 8 OSCAR
calibration videos (the 18 MLVU questions left out of the 2,156 report) may be used.

## Budget

KV bytes are the same as every layermix run (same 6K cap, same equal split over the layers). K fixes the mean bits:
K = 14 is mean 3.0 bits (red4_blue2 / blue4_red2 / rand4_seed0), K = 4 is 3.714 bits (long4lo / short4lo / first4lo /
last4lo / rand4lo_seed0). `probe_topk` / `dist_topk` hold K exactly per video, `probe_cap` uses K as a cap and the
realized mean / min / max is reported.

## What is logged

Per question (results.json rows): `adaptive_layer_bits` = {method, budget_low_layers, version, decision_step (0 = the
first compression; null = the video was never compressed, bits unused, `fallback: "no_compression"`),
decision_block, decision_frame, total_frames, layer_bits, low_bit_layers, n_2bit_layers, scores, nonfinite_layers,
fallback, decision_time_s, and for the probes err_4bit / err_2bit / keep_frac_4bit / keep_frac_2bit / kept_4bit /
kept_2bit}, flat copies `layer_bits`, `low_bit_layers`, `n_2bit_layers`, `adaptive_decision_time_s`, and the usual
retained vision tokens (`retained_vision_tokens_per_head`, `_4bit`, `_2bit`, `retained_vision_tokens_per_kv_head`)
and `n_heads_2bit` of the cache actually used. Config / accuracy.json: `layer_bits_adaptive` (method, K, version,
constants); efficiency / accuracy.json: `n_2bit_layers_mean/min/max`, `n_undecided`. Log line per decision:
`[adaptive-bits] method=<m> K=<K> frame=<frames before>/<total frames> n_2bit=<n> low_bit_layers=[...] scores=[...]`.

Each question re-runs the prefill (the question comes after the video), so every question of a video logs its own
decision; they should agree (GPU nondeterminism could flip near-ties).

## Commands (seraph, from this worktree or a checkout containing it)

```
WT=/data/dlehddnjs245/projects/InfiniPot-V-wt/adaptive-bits
CONDS="ada_probe_topk_lo4 ada_probe_topk_lo14 ada_probe_cap_lo14 ada_dist_topk_lo14"
# check
WT=$WT EXPECTED_SHA=<sha> CONDS="$CONDS" SPLITS="short medium long" DRY_RUN=1 bash scripts/submit_layermix_eval.sh
WT=$WT EXPECTED_SHA=<sha> CONDS="$CONDS" DATASET=mlvu DRY_RUN=1 bash scripts/submit_layermix_eval.sh
# smoke (2 questions of long shard 0 per condition)
WT=$WT EXPECTED_SHA=<sha> CONDS="$CONDS" SMOKE=1 bash scripts/submit_layermix_eval.sh
# full: Video-MME 3 splits (short 2 + medium 2 + long 4 shards) and MLVU (8 shards) per condition
WT=$WT EXPECTED_SHA=<sha> CONDS="$CONDS" SPLITS="short medium long" bash scripts/submit_layermix_eval.sh
WT=$WT EXPECTED_SHA=<sha> CONDS="$CONDS" DATASET=mlvu bash scripts/submit_layermix_eval.sh
# summary (mean / min / max 2-bit layers, retained vision tokens per condition and split)
$PYTHON_BIN scripts/layermix_summary.py $WT/results/layermix_20261117
```

Direct: `--kv_bits mixed --layer_bits_adaptive probe_topk --adaptive_budget_low_layers 4 --kivi_group_size 64
--oscar_rotation_dir <dir>` (exclusive with `--layer_bits` / `--head_bits` / `--high_bit_layers`).

Cost: two trial compressions and three small attentions per layer, once per video prefill (dist_topk: one attention
per layer); logged per question as `adaptive_decision_time_s`. Tapped queries: 28 layers x [28 heads, T, 128] bf16
(about 26 MB at T = 130), freed at the decision.

## Tests

`tests/test_adaptive_layer_bits.py` (CPU, tiny random Qwen2.5-VL): selection rule, probe pieces, adaptive prefill ==
static prefill with the chosen bits (cache tensors, logits), bits per video, no-compression video, logs / config /
summaries, CLI, submit-script DRY_RUN, and static runs unchanged against the 67eab54 code.
