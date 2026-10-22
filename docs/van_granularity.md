# VaN selection units

`--van_granularity token|frame|segment` applies to `infinipot-v` on FP16,
INT4 KIVI (including g64), and INT2 OSCAR KV. Defaults are `token`,
`--van_segment_frames 1`, and `--van_agg mean`. Segment length must be an
integer >= 1. Frame/segment mode requires VaN on, uniform selection off,
and compression timing on. Other compression methods reject non-token modes.
The existing `--per_frame` flag is unrelated.

## Scores and units

Each layer and KV head computes the original per-token value norms, with the
original layer-adaptive pooling if enabled. Aggregate these scores separately
for each frame or segment with `mean`, `max`, or `sum`, then broadcast that unit
score to its candidate tokens. Accumulation uses FP32, even for FP16 norms.
Aggregate before applying the TaR override, so the protected tokens' artificial
high scores never enter a unit's aggregate.

FP16 eviction groups the current dense compression candidate window into
frames of `token_per_frame` tokens. As before, after FP16 eviction this window
is the retained token sequence followed by new frames; it does not track the
original video-frame IDs of retained tokens. Packed INT KV instead retains
original positions: frame ID is `(position - system_size) // token_per_frame`.
Previously evicted tokens are absent, so a surviving frame may be sparse and
head-dependent; aggregate only its currently available candidates. Do not
repack sparse INT candidates into artificial dense frames.

For segments, anchor at the earliest candidate frame across the heads in this
layer and group N consecutive frame IDs from there. Gaps in sparse INT KV still
count as elapsed frames. A partial final segment is valid; there is no padding
or rounding to N frames. KIVI's unquantizable carry and its recent FP16 frames
are outside the candidate window. A frame cut by the carry contains only its
candidate tokens for VaN aggregation.

## TaR and the exact budget

TaR's cosine scores, query/recent frames, quota, top-k token picks, and overrides
remain unchanged. Protect precisely those individual tokens first. Fill the
remaining token quota with VaN units in descending aggregate-score order,
skipping already protected tokens. Thus "whole unit" means all remaining
available VaN candidates of that unit; TaR may independently retain tokens
from other units. Unit-score ties prefer the earlier unit. Within a unit,
rank tokens by their original per-token VaN score (after existing pooling);
ties preserve candidate order.

Take each whole unit while it fits. If the next (boundary) unit exceeds the
remaining quota, fill exactly that remainder with its highest token-level VaN
scores and stop. Do not skip a larger high-ranked unit to pack smaller units,
and do not round up the budget. For example, units of four tokens ranked A,
B, C and a VaN quota of six keep all four of A plus B's best two tokens.
After selection, restore the original temporal order for cache storage.

FP16 keeps exactly the existing token quota. Fixed-cost INT tokens fill the
same token capacity as before, after reserving FP16 and key-statistic bytes.
KIVI also counts scales/zeros of every live key group across heads. Its existing
byte-fit routine proposes a smaller common token count; frame/segment mode
re-ranks at every reduced count until the chosen tokens and live groups fit.
Re-ranking also recalculates the unchanged TaR quota for that count and the
VaN boundary. Unlike the legacy four-attempt fallback, unit mode never just
truncates a stale ranking at the final attempt. Counts decrease strictly on
failed fits, so the loop terminates (zero candidates always fit after the
mandatory FP16 reservation fits).

"Exact budget" means no extra allocation for rounding to frames/segments and
no unused token slot merely because a whole unit would not fit. Physical byte
usage remains <= the original byte cap, not necessarily equal to it: token
sizes, mandatory FP16 residual/carry, live key-group statistics, per-layer
integer division, and exhausting all candidates can leave slack. KIVI may
retain different token counts when different units keep different key groups
live, just as different token rankings already can. It uses the original
conservative prefix byte fit, not a global packing optimization. Impossible
mandatory reservations or an actual overflow raise `ValueError`; the evaluator
also retains its pre-insert and post-compression overflow checks.

## Results and measurement

Prefill/decode timing, decode token rate, KV accounting, and compression timing
remain enabled in the smoke and default evaluator. Frame/segment mode rejects
`--no_compress_timer`. Token mode preserves the legacy explicit timer opt-out
for compatibility. No new measurement opt-in is required.

`results.json` experiment_config always records `van_granularity`,
`van_segment_frames`, and `van_agg`. Non-token per-question rows (including
`partial.jsonl`) record the same three keys. Token rows gain **no fields** and
use the original score/top-k path, preserving selections and cache tensors
byte-for-byte; experiment_config gains the three keys. Wall-clock timing values
are naturally run-dependent. Token-mode prefill and quantized-cache creation
omit the new `van_*` keywords to preserve the legacy call signatures. Non-token
INT selection labels append `+van_frame` or `+van_segmentN` (for example,
`tar+van+pool+van_segment4`); token labels stay unchanged.
Keep separate output directories for different
settings; existing partial files are resumed by the existing resume mechanism.

## Validation and seraph runs

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -p test_van_granularity.py -v
python -m py_compile van_utils.py kvcache_utils.py quant_kv.py qwen_inference_ovu.py scripts/check_van_budget.py tests/test_van_granularity.py
bash -n scripts/smoke_van_granularity.sh
```

The test suite compares exact FP16 indices/tensors and INT caches/attention
against the unpatched `50092c4` files read from Git (that commit must be present).
It checks all reductions, sparse per-head units, partial segments, protected
TaR, boundary fill, infeasible budgets, KIVI byte-fit re-selection, CLI and
result metadata, and the budget-checker's success/failure exit codes. Tiny
Qwen2.5-VL tests cover all three paths and token output equality; they skip
when Transformers is unavailable and must be rerun on seraph.

Inside a one-GPU allocation on seraph:

```bash
cd /data/dlehddnjs245/projects/InfiniPot-V-wt/van-granularity
bash scripts/smoke_van_granularity.sh
```

This submits nothing. It sequentially runs INT4 KIVI g64 / 3K Video-MME dev
with adaptive pooling, `--max_samples 5`, for token, frame, and segment N=4,
all with mean aggregation. Every run gets a fresh output directory; existing
destinations fail before evaluation. `scripts/check_van_budget.py` checks all
five rows for `kv_budget_ok`, final and maximum pre-compression KV bytes <=
`kv_budget_before_compress`, timing fields, and matching config/row metadata.
Dynamic final compression targets can exceed the static post-compression cap,
so the checker uses the recorded `kv_budget_ok` for those per-block targets.
Any run or check failure makes the smoke exit nonzero.

Main dev540 examples, on the login node, after changing into that worktree:

```bash
NTASKS=4 EXTRA_ARGS="--van_granularity frame" TAG_SUFFIX=_vanframe bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
NTASKS=4 EXTRA_ARGS="--van_granularity segment --van_segment_frames 4" TAG_SUFFIX=_vanseg4 bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
```

The queue's default `DEV_LIST` is `videomme_dev20_seed0.txt` (dev540), with no
sample limit. These main examples use the queue's pooling-off default. To match
the smoke's pooling-on setup, append `--adaptive_pooling` to `EXTRA_ARGS` and
use distinct suffixes such as `_vanframe_pool` / `_vanseg4_pool`. Main commands
are examples only and are not executed by the smoke script.
