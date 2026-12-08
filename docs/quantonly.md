# Quantization only, equal tokens (quantonly)

Question (owner, 2026-11-17 18:34-18:37, "FP16을 그냥 양자화만 하는 조건"): with exactly the tokens the FP16
InfiniPot-V run keeps, how much accuracy do uniform INT4 (KIVI g64), uniform INT2 (OSCAR) and layer-wise mixed
4/2-bit (configs/layermix/red4_blue2.json) lose, on Video-MME long and short with Qwen2-VL-7B? And how sparse is the
attention of every decoding step in each condition?

## Design

- **Reference**: the FP16 6K pooling-on InfiniPot-V run with per-step keep masks, job 121800 (commit 46ffb8a,
  `--kv_bits 16 --dump_retained_tokens --dump_keep_steps`), run dir
  `<WORKTREE>/results/ovu/Qwen2-VL-7B-Instruct/eqtok1111b_vmme_6k_pool_fp16ref_46ffb8a`
  (merged `retained_tokens/`, one npz per question).
- **Replay** (`--force_keep_indices_from <ref>`, vkv/force_keep.py): the same blocks as the FP16 path
  (`_block_wise_prefill`, BLOCK 46 / COMPRESS 34, 768 frames); at every compression step every layer and KV head keeps
  exactly the reference's tokens (no TaR / VaN / pooling scoring), and the kept tokens older than the recent frames are
  stored INT. Before every step the run checks that its cache holds the reference's tokens, and after prefill the final
  set (`ForceKeepReplay`); any difference raises `ForceKeepMismatch`. Per question `force_keep_ok`,
  `force_keep_steps`, `force_keep_vision_tokens_per_head` go to the results.
- **Conditions** (scripts/eval/submit_quantonly_eval.sh): `tok-all4` = `--kv_bits 4 --kv_quantizer kivi --kivi_group_size
  64`; `tok-all2` = `--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir <117433 rotations>`; `tok-red4_blue2` =
  `--kv_bits mixed --layer_bits configs/layermix/red4_blue2.json --kivi_group_size 64 --oscar_rotation_dir ...`
  (4-bit layers 1-11, 14, 22, 24 KIVI g64; the other 14 OSCAR 2-bit); each with `--force_keep_indices_from <ref>`.
  Optional `tok-fp16` = `--kv_bits 16` without replay (its own InfiniPot-V selection with the reference's settings),
  only as an FP16 sparsity baseline. tok-all4 / tok-all2 repeat the replays 121812 / 121813 (commit 46ffb8a,
  force_keep_ok on all 2700 questions, 8253.9 retained vision tokens per head = FP16) on this commit, now with
  attention sparsity; their accuracy should match those jobs.
- **Mixed replay** (`HeadMixKVCache.compress_forced`, vkv/quant_kv.py): a layer whose heads share one bit width is that
  format's `QuantKVLayer`, so it replays exactly like the uniform cache of that format (tests: all-4 mixed == uniform
  KIVI replay and all-2 mixed == uniform OSCAR replay, tensor for tensor and in the answer; red4_blue2 layer 0 equals
  the uniform KIVI replay's layer 0). A head-mixed layer (`--head_bits`, not used here) runs the replay per head group
  (`MixedKVLayer.compress_forced`). `--dump_retained_tokens` is not supported with `--kv_bits mixed`
  (NotImplementedError); `force_keep_ok` already checks the final kept set of every layer and head.
- **Recent FP16 frames** (same as the uniform forced path): at every compression the last `recent_fp16_frames` frames
  stay FP16 (default `int(query_ratio * block_size)` = int(0.125 x 46) = 5, vkv/qwen_inference_ovu.py:664); KIVI raises
  them to cover its residual (`ceil(kivi_residual / tokens per frame)`, residual 128). In a mixed cache each layer uses
  its own format's count, i.e. KIVI layers may keep more frames FP16 than OSCAR layers, exactly as the uniform runs do.
  The reference must keep those frames whole at every step (TaR keeps its query frames whole), else
  `ForceKeepMismatch`. KIVI keys are quantized with the scale / zero of their whole 64-token key group (a group
  straddling the INT / FP16 boundary takes its statistics while it is FP16 and its newer tokens are quantized with the
  same statistics at the next compression, `QuantKVLayer._forced_kivi_quantize`), so every key has the codes KIVI gives
  it on the full stream; no FP16 carry. After the last compression, the final block's frames stay FP16 (the final block
  is never compressed).

### Why no byte budget

The FP16-equivalent byte budget of the INT runs (`_block_wise_prefill_quant`) lets an INT4 / INT2 cache keep several
times more tokens in the same bytes, and which extra tokens it keeps depends on the scores of quantized keys. That
mixes two effects: more (different) tokens and quantization error. Here the token sets are identical to FP16 by
construction, so any accuracy difference is the quantization error of the stored KV alone. KV bytes (`kv_bytes`) are an
outcome to report, not a constraint; the per-step byte checks (`kv_budget_ok`, `num_compressions`, ...) are not logged
for forced runs.

### Question and answer KV stays FP16

The question tokens (vision_end + the question / options / instruction, fed after the video) and every generated token
go only to the FP16 part of the cache and are never quantized:

- vkv/qwen_inference_ovu.py:1444: `_generation_stage` takes the tokens after the last video token (`post_input_ids =
  input_ids[:, inst_start:]`) and runs them, then each generated token, through the model with the prefilled cache
  (vkv/qwen_inference_ovu.py:1467). It is called once prefill is over (vkv/qwen_inference_ovu.py:1584).
- The model's attention calls `past_key_values.update` (transformers `Qwen2VLAttention.forward`), which is
  vkv/quant_kv.py:1162 `QuantizedKVCache.update` -> vkv/quant_kv.py:379 `QuantKVLayer.append`: a plain
  `torch.cat([self.fp_k, key_states])` into the FP16 tensors (vkv/quant_kv.py:384). For `--kv_bits mixed`,
  vkv/quant_kv.py:1772 `HeadMixKVCache.update` -> vkv/quant_kv.py:1620 `MixedKVLayer.append` -> `QuantKVLayer.append` per head
  group (vkv/quant_kv.py:1622); single-width layers are `QuantKVLayer`s directly.
- Quantization happens only in compressions: `compress_forced` (vkv/quant_kv.py:607 `QuantKVLayer`, 1201
  `QuantizedKVCache`, 1663 `MixedKVLayer`, 1813 `HeadMixKVCache`) and the byte-budget `compress`, called only inside the
  prefill block loops, e.g. the replay at vkv/qwen_inference_ovu.py:1135 / 1148 / 1228 (never after the last block).
  Nothing in `_generation_stage` compresses.
- Attention (vkv/quant_kv.py:472 `QuantKVLayer.attend`) reads the FP16 part, question and answer tokens included, as is
  (vkv/quant_kv.py:479) and dequantizes only the stored INT tokens.
- Test: tests/test_force_keep_mixed.py `TestTinyModelMixed.test_question_kv_stays_fp16` (forced INT4 KIVI, INT2 OSCAR,
  layer-mixed and head-mixed): during `_generation_stage` the quantizers and compressions are patched to fail, no stored
  INT tensor changes, the FP16 part only grows, by exactly the fed tokens (question + generated - 1), in the model dtype.

## Attention sparsity (`--attn_sparsity_dir DIR`, `--attn_sparsity_mass 0.95`)

Off by default. On: for every forward of the generation loop, every decoder layer (0-27) and query head (28):

- step 0 = the forward over the question tokens, at its LAST query position (the one predicting the first answer
  token); step s >= 1 = the forward of generated token s. S = gen_tokens (the last generated token, usually EOS, is
  never fed).
- p = softmax over ALL keys the query attends: system tokens, the kept vision tokens (INT parts dequantized as the
  model's attention uses them), the question tokens, the generated tokens so far, itself. N = their number.
- k_mass = the smallest k whose k largest p sum to >= mass (k95 at the default mass), sparsity = 1 - k_mass / N
  (vkv/attn_sparsity.py `mass_count`, cumulative sum in float64).

Implementation: the attention wrapper (vkv/quant_kv.py:2017 `_wrap`, also installed for FP16 runs when the option is on)
calls `ATTN_OBSERVER` (vkv/attn_sparsity.py `AttnSparsityRecorder`) for every decoder layer while the generation loop runs.
The probabilities come from a side computation on the same query and keys: the dense keys for FP16 (`DynamicCache`)
layers, `QuantKVLayer.last_query_logits` / `MixedKVLayer.last_query_logits` for INT layers (the FP16 part plus the INT
part dequantized tile by tile, `k_tile` tokens at a time, as `attend` does; logits [28, N] fp32, about 1 MB per layer).
The model's attention output is unchanged (tests: answers identical with and without the option; softmax(logits) x V
equals `attend`'s output). Off: no observer; FP16 runs are not wrapped at all, INT runs check one global per attention
call.

Per question `DIR/<question_id>.npz`: `sparsity` [S, 28, 28] float16, `sparsity_head_mean` [S, 28] float32, `k_mass`
[S, 28, 28] int32, `n_keys_head` [S, 28, 28] int32, `n_keys` [S] int32 (max over layers / heads; all equal unless a
head-mixed layer's groups keep different counts), `mass`, `video_name`, `question_id`, `condition` (the exp tag),
`gen_token_ids`, `kv_bits`, `kv_quantizer`, `force_keep`. Results: `attn_sparsity_time_s` (the side computation with
its GPU synchronizations; inside `inference_time`, `decode_time` and `decode_time_s`) and `attn_sparsity_steps`.
scripts/analysis/quantonly_summary.py reports latency, questions per GPU-hour and decode tok/s with and without it. The
synchronizations also stop the CPU from queueing ahead during decoding, so decode timings of sparsity runs are still
slightly pessimistic after subtracting; for pure latency use a run with `SPARSITY=0`.

## Decode length

- `--max_new_tokens` defaults to 300 (`MAX_GEN_TOKENS`, vkv/qwen_inference_ovu.py:414), unchanged.
- The Video-MME prompt asks for the letter alone (vkv/dataset_utils.py:207, "Respond with only the letter (A, B, C, or D)
  of the correct option."); the observed answers are gen_tokens = 2 (the letter and EOS). So S = 2 sparsity steps per
  question: the question forward and the letter's forward.
- Decision (Dongwon 11/17 18:57, "이유 설명까지 길게 생성하는 설정으로 해."): this experiment runs `--answer_mode reason
  --max_new_tokens 512` (the defaults of scripts/eval/submit_quantonly_eval.sh; vkv/qwen_inference_ovu.py keeps `letter` / 300 as
  its own defaults so other experiments do not change). reason (Video-MME only) replaces the instruction with
  "Respond with the letter (A, B, C, or D) of the correct option first, then explain why it is the correct answer."
  (dataset_utils.VIDEOMME_REASON_INSTRUCTION). The prediction is the FIRST standalone option letter of the response
  (dataset_utils.extract_reason_answer: A-D not inside a word, so "B.", "(B)", "**B**" count, the "A" of "Answer" does
  not); no letter = wrong. Recorded in experiment_config (`answer_mode`, `max_new_tokens`) and the provenance args;
  run tags get `_reason`, job names `-reason`.
- Smoke 123685 (9f490d7, tok-red4_blue2 long, 2 questions): Qwen2-VL-7B ignored "then explain why" and answered "C" /
  "D" followed by `<|im_end|>` (gen_tokens 2, decode 0.37 s, attn_sparsity_steps 2). Cause: the block path decodes
  greedily (`_generation_stage`: argmax of the last logits, stop at the tokenizer EOS `<|im_end|>` = 151645) and the
  model's argmax right after the letter is the end of turn. max_new_tokens only bounds the loop, so 512 changed nothing.
  The 9f490d7 runs are therefore letter-only answers (capstone research 11/17: keep them, report them as the letter-only
  condition, same family as 121812 / 121813).
- Fix (`--min_new_tokens N`, default 0 = unchanged): the stop tokens (tokenizer EOS, generation config EOS / pad,
  `<|im_end|>`, `<|endoftext|>`, `<|im_start|>`) are set to -inf in the argmax of the first N decode steps (the block
  path; model.generate gets the same mask through StopTokenMask). The submit script passes `--min_new_tokens 128` with
  reason (MIN_NEW_TOKENS), and tags the runs `_reasonmin128` / jobs `-reasonmin128`, so they never share a folder or a
  job name with the letter-only `_reason` 9f490d7 runs.
- Why this and not "explain first, end with 'Answer: X'": the scored letter stays the FIRST generated token, decided
  before any forced token, from the same prompt and the same position as the letter-only runs; the forced tokens only
  add the explanation and the decode steps (one sparsity step per generated token). Explain-first would make the
  prediction depend on up to 512 self-generated tokens (chain-of-thought changes accuracy by itself, the decode-time
  KV error accumulates into the answer, and an answer cut at 512 tokens without "Answer: X" falls back to a letter
  mentioned in the reasoning), so the accuracy would no longer compare with 121812 / 121813 / the letter-only runs.
  Cost of the choice: the explanation after the letter is written because the end of turn is masked, i.e. a
  continuation the model would not have chosen; read it as text to measure attention on, not as a self-chosen answer.
- Cost: decode grows about linearly with the generated tokens; S (sparsity steps) = gen_tokens. See Runtime estimate.

## Commands (seraph login node)

```bash
cd <WORKTREE>        # this branch, clean tree
EXPECTED_SHA=$(git rev-parse --short HEAD) DRY_RUN=1 bash scripts/eval/submit_quantonly_eval.sh   # 30 commands, checks REF_DIR
EXPECTED_SHA=$(git rev-parse --short HEAD) TEST_ONLY=1 bash scripts/eval/submit_quantonly_eval.sh
EXPECTED_SHA=$(git rev-parse --short HEAD) bash scripts/eval/submit_quantonly_eval.sh             # submits (reason, 128-512 tokens, NICE 0)
SMOKE=1 CONDS=tok-red4_blue2 SPLITS=long EXPECTED_SHA=... bash scripts/eval/submit_quantonly_eval.sh  # 1 job, 2 questions
# optional FP16 sparsity baseline / long answers:
CONDS=tok-fp16 EXPECTED_SHA=... bash scripts/eval/submit_quantonly_eval.sh
ANSWER_MODE= MAX_NEW_TOKENS= EXPECTED_SHA=... bash scripts/eval/submit_quantonly_eval.sh  # short letter answers instead

# tables (after the runs merged; unfinished runs are read from their shards)
$PYTHON_BIN scripts/analysis/quantonly_summary.py results/quantonly_20261117 \
    --baseline int4_121812=<121812 run dir> --baseline int2_121813=<121813 run dir> \
    --baseline fp16_121800=<WORKTREE>/results/ovu/Qwen2-VL-7B-Instruct/eqtok1111b_vmme_6k_pool_fp16ref_46ffb8a
```

The submit script refuses unless `scripts/analysis/check_ref_coverage.py` finds a reference dump for every one of the 900
questions per split (a question without one makes the replay raise `FileNotFoundError` and ends that shard's job;
the shard can be resubmitted after the dump is fixed, finished questions resume from partial.jsonl).

Outputs: `results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_<cond>_vmme<split>_6k_pool_<sha>/` with the usual
results.json / accuracy.json / efficiency.json and `attn_sparsity/shard_XX/<question_id>.npz`;
`quantonly_summary.csv` (one row per condition x split and long_short) and `quantonly_sparsity.csv` (condition, split,
video_name, question_id, decode_step, layer, sparsity_head_mean).

The last shard of a run calls `scripts/eval/merge_shards.py`. `--attn_sparsity_dir` is set per shard
(`.../attn_sparsity/shard_XX`), so the merge skips that path (and `weights_mem_gib`) when comparing
`experiment_config` and writes the shard paths as a list on the merged `results.json`. To merge a finished
run offline (for example from a checkout that already has this fix, without touching a running worktree):

```bash
$PYTHON_BIN scripts/eval/merge_shards.py <run_dir>
```

## Runtime estimate

Measured with letter answers (gen_tokens = 2), same replay path, 1 GPU: 121812 INT4 KIVI g64 short 9.60 s / long 20.36
s per question, 121813 INT2 OSCAR 9.57 / 20.02 s; decode 12.8 tok/s (121812 decode_tok_per_s). Smoke 123685 (mixed,
with sparsity): 2 tokens in 0.367 s (5.45 tok/s, includes the question forward), attn_sparsity_time_s 0.135 (0.068 s
per step). So 5.5-8 tok/s with sparsity. With `--min_new_tokens 128` every answer is >= 128 tokens: +16-23 s per
question, long ~36-44 s, short ~26-33 s; long shard (150 questions) 1.5-1.8 h, short shard (225) 1.6-2.1 h; 30 one-GPU
jobs, 2,700 + 2,700 questions, ~46-58 GPU-hours, ~3-3.6 h on 16 GPUs plus queueing. If the explanation runs on to
~250 tokens: +31-45 s, ~2.2-3.4 h per shard, ~70-90 GPU-hours. Worst case every answer 512 tokens: +64-93 s, long shard
3.5-4.7 h, short shard 4.6-6.4 h (~120-160 GPU-hours); TIME_LIMIT 08:00:00 (batch_grad has no limit).
Partial results resume from partial.jsonl if a shard is resubmitted.

## Open points to review

1. The common arguments (`--adaptive_pooling --video_max_pixels 0 --video_total_pixels 19267584 --query_ratio 0.125
   --tar_ratio 0.5`, BLOCK 46 / COMPRESS 34 / 768 frames) are those of scripts/eval/submit_layermix_eval.sh; they must equal
   the reference 121800's, else the replay raises at the first question (other blocks / frames).
2. tok-all4 / tok-all2 accuracy on long / short should equal 121812 / 121813 (same replay code path for single-width
   caches; the only new code on that path is the sparsity observer, which does not change outputs).
3. Sparsity counts the system and question tokens as keys (N includes them), as specified.

Conditions A (only the first system token FP16) and B (late-layer values INT4): docs/quantonly_ab.md,
scripts/eval/submit_quantonly_ab.sh.
