# Best-effort final keep matching for INT4 KIVI pooling

`--adaptive_pooling --match_keep_from <rep2/partial.jsonl>` caps the **final quantized
tokens per KV head in every layer** at the reference count and preserves the reference
FP16 tail. Final counts match when candidates and bytes permit; otherwise the question
continues with a recorded shortfall. It supports block INT4 KIVI, infinipot-v TaR+VaN,
with pooling enabled, and rejects equal_bytes/uniform selection. Efficiency and
decode measurements remain enabled as before (including their existing timer option).

## Investigation

`QuantKVLayer._compress_kivi` calculates the available bytes after system, recent
FP16 frames and incomplete KIVI group carry. KIVI's per-token codes/value statistics/
positions cost a fixed number of bytes; key scales/zero points and group ids cost
bytes **per live key group shared across heads**. `_kivi_fit` finds the longest
ranked prefix that fits, then selection is repeated at that count because TaR's
allocation depends on keep. The existing all-candidates-fit shortcut bypasses ranking.

Pooling changes which positions are selected and thus the number of live key groups.
Concentrated selections can retain more tokens under the same byte budget. It does
not change codes or the quantization format.

CPU inspection of the supplied copies of jobs 114003 (rep2, pool OFF) and 114763
(pool ON), each 540 unique questions:

| Final metric (mean, layer 0 where applicable) | rep2 | pool |
| --- | ---: | ---: |
| quant_tokens_per_head | 7434.3778 | 7853.4278 |
| retained_vision_tokens_per_head | 8684.8111 | 9103.8611 |
| FP16 tokens (including system) | 1265.4333 | 1265.4333 |

The quoted 8685 -> 9104 are **retained vision** tokens, not quantized tokens.
All 540 FP16 counts agree. Layer 0 never has fewer quantized tokens with pooling,
but 192 questions have at least one layer with fewer. Per-layer quantized counts
vary within 276 rep2 questions and 453 pool questions: matching only layer 0 would
leave a substantial token-count confound.

Rows contain quant_tokens_per_head, quant_tokens_per_head_per_layer (28 layers),
retained_tokens_per_head, FP16/system counts, kivi_key_groups[_per_layer],
kivi_fp16_carry_tokens, kv_bytes, before/after budgets and peaks, kv_budget_ok,
num_blocks and num_compressions. They do **not** contain per-compression keeps,
positions/rankings, byte targets or complete block histories. results.json stores
experiment_config and aggregates; efficiency.json stores aggregates.

## Matching policy

1. Read reference rows once, keyed by question_id; missing/duplicate/null ids,
   malformed counts and bad reference budgets are errors. Resolve every selected
   question before prefill; resumed rows must already have valid capped counts and
   metadata. No positional or video-only fallback.
2. Cap each layer's keep at its reference final count, including the all-fit path.
   Intermediate compressions may keep fewer when their smaller byte budget requires
   it. The existing byte fit/re-selection still applies; it cannot increase the cap.
3. Recover the final quantizable position boundary from
   `total_frames * tokens_per_frame - (reference_fp16_tokens - system_tokens)`.
   It must be a KIVI group boundary. Split the incoming block at the corresponding
   compression frame (accounting for recent frames and carry), even if unused bytes
   would allow more frames. Reserve bytes for the exact remaining FP16 tail and
   try to fill the reference count in every layer at this final compression. Handle a
   compression at the very end too and include it in compression time/count logs.
   The boundary was recoverable for all 540 supplied rep2 rows.
4. **More pooled tokens:** select at the capped count; leave surplus bytes unused.
   **Fewer pooled tokens:** at the final compression, rank all available candidates
   with the pooled scores and TaR allocation evaluated at the capped count (limited
   by available candidates and token bytes). If its capped-length prefix exceeds
   the group budget, prefer dense shared groups
   (descending minimum occupancy across heads, then descending summed reciprocal
   rank, then group id), and retain the best target tokens/head within those groups.
   This exchanges scattered high-ranked tokens for denser groups, never fabricates
   tokens, re-quantizes codes, changes bit width, or enlarges the byte budget.
5. The fallback is a deterministic feasibility heuristic, **not an optimal knapsack**.
   If candidates or fit are insufficient, keep as many as fit, never more than the
   target. If the selected groups cannot supply the capped count, scan prefixes of
   the same dense-group order for the largest common count across heads that fits.
   Keep the original ranked prefix instead if it fits at least as many tokens.
   Within selected groups preserve the pooled ranking. A different feasible group
   subset might supply more tokens; no optimum is claimed. For example, layer 14
   of Slurm 116150 needed 5164 tokens but had only 5149 fit/candidates; that shortfall
   now continues and is recorded instead of raising. Actual budget overflow, including
   an FP16 tail that cannot fit, still raises before generation.

The final fallback's group limit is
`floor((available_bytes - capped_target * per_head_token_bytes * heads) / group_bytes)`;
the shortfall scan may use a smaller count to free bytes for additional groups.
Real tensor bytes are checked after each matched layer compression. Existing checks
still enforce every post-compression target and prefill insertion budget. Before
generation, validate `0 <= actual <= target` in every layer, exact FP16 counts,
retained counts (`actual layer 0 + FP16`) and actual `nbytes()`
against the original reference prefill budget. These are **pre-generation KV bytes**;
question/answer tokens appended during decoding have always been outside this metric.

## Outputs and validation

Only matched runs add experiment_config.match_keep_from and question fields:
keep_match_target_tokens_per_head, keep_match_actual_tokens_per_head,
keep_match_target_tokens_per_head_per_layer,
keep_match_actual_tokens_per_head_per_layer, keep_match_target_fp16_tokens,
keep_match_ok, keep_match_compacted_layers, keep_match_shortfall, keep_match_exact,
keep_match_short_tokens.

`keep_match_ok` means the question is within its byte budget with no layer above
target (and FP16/retained counts pass validation); it does **not** imply exact matching.
`keep_match_shortfall` lists `{layer, need, got}` for each layer with `got < need`,
in layer order; it is `[]` when exact. `keep_match_exact` is true exactly when that
list is empty, and `keep_match_short_tokens` sums `need - got` across layers.
Counts and shortfall tokens are per KV head, summed over layers without multiplying
by the head count. `keep_match_compacted_layers` is now a list of unique zero-based
layer indices where the final group fallback ran, sorted when written (previously
this field was only a fallback count). Its length gives the number of such layers.
Old matched rows without these fields need regeneration before resuming or checking.

With the option off, the original selection branch, prediction/record schema and
efficiency code remain unchanged. CPU regression tests compare actual 50092c4
methods, cache tensors, attention, and tiny-model predictions/serialized stats/config
with deterministic clocks. Wall-clock measurements and git identity naturally vary
between real executions; byte-identical schema and deterministic computation are
the regression contract.

On seraph, from `/data/dlehddnjs245/projects/InfiniPot-V-wt/keep-match`:

```bash
bash scripts/smoke_keep_match.sh
```

This uses smoke_decode_tps.sh's model/data/3K/g64 settings, one GPU, max_samples 20,
pooling ON, rep2 counts and a new output directory. It ends with
scripts/check_keep_match.py, which prints separate counts of exactly matched and
short questions, and the total shortfall token ratio:
`sum(need - got) / sum(need)` over every layer and validated new question, including
exact questions in the denominator (`0/0` reports zero). Short questions pass.
It exits 1 on any layer above target, inconsistent/missing shortfall metadata,
missing/invalid `keep_match_compacted_layers` (must be unique integer indices in the
recorded layer range), FP16/retained mismatches, missing ids/metadata, duplicate ids,
invalid/enlarged budgets or budget overflow (including prefill peaks), or fewer than
N unique expected questions. It checks every new row and requires the first N reference
ids (order independent). Summary statistics exclude invalid rows; errors still fail.

Main dev540, 4 shards (documentation only; neither smoke nor submit was executed here):

```bash
EXTRA_ARGS="--adaptive_pooling --match_keep_from ../kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_rep2/partial.jsonl" TAG_SUFFIX=_pool_keepmatch NTASKS=4 bash scripts/submit_dev_queue.sh int4_kivi_g64_3k
```

After the launcher merges shards, validate all 540:

```bash
python scripts/check_keep_match.py --new results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_pool_keepmatch/partial.jsonl --ref ../kivi-layer-stats/results/ovu/Qwen2-VL-7B-Instruct/dev_int4_kivi_g64_3k_rep2/partial.jsonl --n 540
```

Seraph full CPU suite:

```bash
source env.sh && CUDA_VISIBLE_DEVICES= uv run --no-project --python /data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python --with pytest python -m pytest tests -q -p no:cacheprovider --continue-on-collection-errors
```

Previous helper validation before the best-effort fix (CPU only): 16 new tests passed,
one tiny-model test skipped because the helper's cached Transformers was 5.2.0 rather
than seraph's 4.57 API. Tests covered
reference lookup/errors, caps including the all-fit shortcut, real KIVI compaction,
infeasibility, budgets, exact prefill/tail/end-of-video matching, unchanged default
cache/attention/synthetic predictions/serialized records against 50092c4, and checker
success/failure/coverage. The full suite with cached dependencies reports 281 passed,
34 failed, two skipped, two collection errors. A clean 50092c4 archive in the same
helper environment has exactly the same existing-test failure/error identities
(265 passed, 34 failed, one skipped, two collection errors). Additional failures
beyond the known seraph failures include Transformers 5 API changes and the existing
smoke path test requiring a /data checkout. This does not replace the seraph suite.

That earlier validation used Ruff 0.16.6: the new Python files passed, and the modified
existing modules retained their baseline diagnostics (quant_kv.py: 12;
qwen_inference_ovu.py: 10). py_compile, bash -n and git diff --check passed.

Best-effort fix validation in `/tmp/ipv-push` (CPU only):

```bash
python -m unittest discover -s tests -p test_keep_match.py -v
python -S -m unittest discover -s tests -p test_keep_match.py -v
python -m py_compile keep_match.py quant_kv.py qwen_inference_ovu.py scripts/check_keep_match.py tests/test_keep_match.py
git diff --check
```

The first run passed 23 tests and skipped one tiny-model test because Transformers
is unavailable. The `-S` run, without site packages, passed all 14 standard-library
tests and skipped 10 dependency-based tests. Coverage includes candidate/fit shortfalls,
the 5164/5149 case, real CPU KIVI compression, final prefill validation with a tail
and at end of video, over-target and budget errors, shortfall metadata/ratios, checker
exit codes, compacted layer validation, and the existing option-off regression tests.
py_compile and git diff --check passed. Ruff is not installed in this environment.
The full suite and actual model smoke/main runs still need seraph.

Unconfirmed until the real smoke/main run: shortfall frequency for actual model states,
accuracy, runtime overhead, and decode speed. Final matching does **not** reconstruct
the reference's unknown intermediate keep history: block scheduling, earlier counts
and hidden states may differ. The result caps final per-layer context size;
it is not a replay of every token-count decision in rep2. Compacted layers additionally
use a group-constrained pooled ranking, so report compacted layers, exact/short question
counts and the token shortfall ratio with accuracy. A short run does not establish equal
final context sizes.
