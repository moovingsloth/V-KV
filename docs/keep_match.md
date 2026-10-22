# Equal final keep counts for INT4 KIVI pooling

`--adaptive_pooling --match_keep_from <rep2/partial.jsonl>` fixes the **final quantized
tokens per KV head in every layer**, plus the reference FP16 tail. Consequently final
retained tokens/head also match. It supports block INT4 KIVI, infinipot-v TaR+VaN,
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
   question before prefill; resumed rows must already have matching counts and
   metadata. No positional or video-only fallback.
2. Cap each layer's keep at its reference final count, including the all-fit path.
   Intermediate compressions may keep fewer when their smaller byte budget requires
   it. The existing byte fit/re-selection still applies; it cannot increase the cap.
3. Recover the final quantizable position boundary from
   `total_frames * tokens_per_frame - (reference_fp16_tokens - system_tokens)`.
   It must be a KIVI group boundary. Split the incoming block at the corresponding
   compression frame (accounting for recent frames and carry), even if unused bytes
   would allow more frames. Reserve bytes for the exact remaining FP16 tail and
   require the reference count in every layer at this final compression. Handle a
   compression at the very end too and include it in compression time/count logs.
   The boundary was recoverable for all 540 supplied rep2 rows.
4. **More pooled tokens:** select at the capped count; leave surplus bytes unused.
   **Fewer pooled tokens:** at the final compression, rank all available candidates
   with the pooled scores and TaR allocation evaluated at the target count. If its
   target-length prefix exceeds the group budget, prefer dense shared groups
   (descending minimum occupancy across heads, then descending summed reciprocal
   rank, then group id), and retain the best target tokens/head within those groups.
   This exchanges scattered high-ranked tokens for denser groups, never fabricates
   tokens, re-quantizes codes, changes bit width, or enlarges the byte budget.
5. The fallback is a deterministic feasibility heuristic, **not an optimal knapsack**.
   If available candidates or its selected groups cannot supply the exact count,
   raise before generation/writing the question, rather than underfill or overflow.
   A different feasible group subset might exist even when the heuristic fails.

The final fallback's group limit is
`floor((available_bytes - target * per_head_token_bytes * heads) / group_bytes)`.
Real tensor bytes are checked after each matched layer compression. Existing checks
still enforce every post-compression target and prefill insertion budget. Before
generation, validate exact layer counts, FP16/retained counts and actual `nbytes()`
against the original reference prefill budget. These are **pre-generation KV bytes**;
question/answer tokens appended during decoding have always been outside this metric.

## Outputs and validation

Only matched runs add experiment_config.match_keep_from and question fields:
keep_match_target_tokens_per_head, keep_match_actual_tokens_per_head,
keep_match_target_tokens_per_head_per_layer,
keep_match_actual_tokens_per_head_per_layer, keep_match_target_fp16_tokens,
keep_match_ok, keep_match_compacted_layers (number of final layer fallbacks).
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
scripts/check_keep_match.py, which exits 1 on mismatches, missing ids/metadata,
duplicate ids, invalid/enlarged budgets, or fewer than N unique expected questions.
It checks every new row and requires the first N reference ids (order independent).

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

Helper validation (CPU only): 16 new tests pass, one tiny-model test skips because
the helper's cached Transformers is 5.2.0 rather than seraph's 4.57 API. Tests cover
reference lookup/errors, caps including the all-fit shortcut, real KIVI compaction,
infeasibility, budgets, exact prefill/tail/end-of-video matching, unchanged default
cache/attention/synthetic predictions/serialized records against 50092c4, and checker
success/failure/coverage. The full suite with cached dependencies reports 281 passed,
34 failed, two skipped, two collection errors. A clean 50092c4 archive in the same
helper environment has exactly the same existing-test failure/error identities
(265 passed, 34 failed, one skipped, two collection errors). Additional failures
beyond the known seraph failures include Transformers 5 API changes and the existing
smoke path test requiring a /data checkout. This does not replace the seraph suite.

Ruff 0.16.6 passes for the new Python files. Both modified existing modules retain
exactly their baseline diagnostics (quant_kv.py: 12; qwen_inference_ovu.py: 10),
with no added diagnostics. py_compile, bash -n and git diff --check pass.

Unconfirmed until the real smoke/main run: feasibility for all actual model states,
accuracy, runtime overhead, and decode speed. Final matching does **not** reconstruct
the reference's unknown intermediate keep history: block scheduling, earlier counts
and hidden states may differ. The result controls final per-layer context size;
it is not a replay of every token-count decision in rep2. Compacted layers additionally
use a group-constrained pooled ranking, so report the fallback count with accuracy.
