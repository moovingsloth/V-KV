# INT4 (KIVI) selection ablations: `--tar`, `--van`, `--uniform_select`

These flags ablate InfiniPot-V's token selection in the INT KV path (`--kv_bits 4` / `2`). The goal is to run three
configs in exactly the setup of baseline job 112986 (main 6668085), with the same KV budget:

| config | flags added to the baseline args | selection of the past (non-recent) tokens |
| --- | --- | --- |
| baseline (112986) | none | TaR + VaN, VaN pooled |
| (A) TaR + Pool, VaN off | `--van off` | TaR only; **Pool has no effect** (see below) |
| (B) VaN + Pool, TaR off | `--tar off` | VaN only, pooled |
| (C) Uniform | `--uniform_select` | evenly spaced, no scores; Pool has no effect |

Baseline args: `METHOD=infinipot-v BLOCK_SIZE=46 COMPRESS_FRAMES=34 MAX_FRAMES=768 DATASET=mlvu`, Qwen2-VL-7B,
`--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 --kv_bits 4
--adaptive_pooling --kv_quantizer kivi`.

With none of the new flags, the code computes exactly what 6668085 computes: the same scores, selected indices,
stored cache and block log. The tests below check this against frozen copies of the original code.

## Where the INT4 selection happens

`kvcache_utils.process_kv_cache` is the FP16 path (`--kv_bits 16`) and is not used here. With `--kv_bits 4` the call
chain is:

```
OfflineVideoEval._block_wise_prefill_quant             qwen_inference_ovu.py (compress call at :822)
  QuantizedKVCache.compress(target_bytes, T, R, method, tar_share)
    QuantKVLayer._compress_kivi                        quant_kv.py:571  (KIVI byte fit loop at :621)
      QuantKVLayer._select(keep, method, ...)          quant_kv.py:688  ("uniform" at :714)
        QuantKVLayer._infinipot_score(...)             quant_kv.py:725  (TaR + VaN ranking)
          QuantKVLayer._pool_van(...)                  quant_kv.py:767  (adaptive pooling)
```

`tar_share = tar_share_of_past(tar_ratio, target_frames, R_fp16)` (`quant_kv.py:1138`) is the fraction of the past
budget that goes to TaR. It is `(tar_ratio * C - R_fp16) / (C - R_fp16)`, i.e. InfiniPot-V's `tar_ratio * C` TaR
frames minus the recent query frames that are always kept. At b46: `R_fp16 = int(0.125 * 46) = 5` (KIVI's 128-token
residual is 1 frame and is covered by these), so `tar_share = (17 - 5) / 29 = 0.414`. Near the end of a video the
target is larger (dynamic compress_frame_num), which changes the share slightly.

## How Pool works in the INT4 path

**Supported:** yes. It was added in PR #33 (db3c27c) for minmax / oscar and works with KIVI since PR #35. Baseline 112986
ran with it.

**What it pools:** the VaN scores only, never TaR. This matches the FP16 reference, `kvcache_utils.process_kv_cache`
(`if avg_pooling_nd > 0: val_norm_score = pool_scores(val_norm_score, ...)`), where TaR picks are then forced in with
`max + 1`. In the INT path, `_infinipot_score` works as follows:
1. VaN = L2 norm of each candidate's value: dequantized stored INT tokens plus FP16 tokens about to be quantized.
2. If `--adaptive_pooling`: `_pool_van` places these scores, together with the VaN of the FP16 context after the
   candidates (KIVI carry + the recent frames), at their positions in the video. It then average-pools them with
   `kvcache_utils.pool_scores_at_positions`, using layer-adaptive pooling (`layer_pooling`): by quarter of the layers,
   3D k7, 2D k5, 1D k3, none. A position whose token was evicted counts as the mean of its neighbours, and positions
   outside the video count as zero padding. On whole frames this equals FP16 InfiniPot-V's `pool_scores` exactly.
3. The top `round(keep * tar_share)` candidates by TaR (negative cosine similarity to the same patch of the mean
   recent-frame key) get `+inf`.
4. Keep the top `keep` per KV head.

Pooling changes only which tokens are kept, never the stored codes.

**Consequence:** with `--van off` there is no VaN to pool, so `--adaptive_pooling` has no effect. Config (A) is
therefore "TaR only", identical with or without `--adaptive_pooling` (tested). The same holds for `--uniform_select`.
I kept Pool defined as a VaN operation because both reference implementations define it that way; pooling the TaR
score would be a new method, not an ablation. The run prints a note, and the config records
`adaptive_pooling_effective: false` next to `adaptive_pooling: true`, so (A) and (C) results cannot be mistaken for
pooled runs. If you want a TaR-score pooling variant, that is a separate, explicit change.

## Flag semantics

All three flags need `--kv_bits 4|2` and `--compression_method infinipot-v`, and any other use raises an error. For
`--kv_bits 16`, the FP16 equivalents are `--tar_ratio 0` (VaN only), `--tar_ratio 1` (TaR only) and
`--compression_method uniform`.

- **`--tar {on,off}`** (default `on`). `off`: no TaR scores are computed and the whole past budget goes to VaN
  (pooled with `--adaptive_pooling`). This equals the default ranking with `tar_share = 0` (tested bit-exact).
- **`--van {on,off}`** (default `on`). `off`: no VaN is computed and the whole past budget goes to TaR: the top
  `keep` candidates by TaR, i.e. the default ranking with `tar_share = 1` (tested). It needs at least one recent
  FP16 frame as TaR query, otherwise it raises.
- **`--uniform_select`** (default off). Uses the existing `quant_kv` method `uniform`, which keeps `keep` candidates
  evenly spaced over each head's candidates sorted by position, `int(i * N / keep)`, with no scores. This is the same
  rule as FP16 `--compression_method uniform` in `process_kv_cache`. Because it is applied at every compression to the
  stored tokens plus the new ones, older content is thinned more, as in the FP16 uniform baseline. It cannot be
  combined with `--tar off` / `--van off`.
- `--tar off --van off` together is rejected (use `--uniform_select`).

These mirror the InfiniPot-V paper's Table 5 semantics: TaR-only / VaN-only = the whole compression budget allotted
to one score, as `tar_ratio = 1 / 0` does in the FP16 code. I could not re-check the table itself (no network here).

**One difference from FP16 that is inherent to the INT layout:** the `R_fp16` most recent frames (5 at b46) stay FP16
in every mode. They are the INT cache's FP16 window, KIVI's residual and the TaR queries. In FP16 InfiniPot-V they
are part of the TaR budget, so FP16 `tar_ratio = 0` would not force-keep them. Here only the past selection is
ablated.

### Budget: the same in every mode

- **Bytes.** The INT path budgets bytes. `block_size` / `compress_frame_num` give the same FP16-equivalent targets
  in every mode, the FP16 part (system, KIVI carry, recent frames) is identical, and every compression ends at or
  below its target. The prefill raises otherwise.
- **Tokens.** Every mode starts its fit from the same request, `min(candidates, (budget - FP16 part) // token_bytes)`
  (tested). With minmax / oscar the bytes depend on the count only, so every mode keeps exactly the same number of
  tokens (tested). With KIVI, each live key group (32 consecutive positions) costs its scale/zero point, 2052 B per
  layer at Qwen2-VL-7B, about 3.5 INT4 tokens. The pre-existing `_kivi_fit` then trims the count to fit, so a
  selection that touches more groups keeps a few fewer tokens in the same bytes. Forcing equal counts would break
  the byte budget for the spread-out modes, so I kept equal bytes, which is the constraint the method is evaluated
  under.
- **Size of the effect:** a one-layer CPU simulation of the b46 schedule at Qwen2-VL-7B sizes (4 KV heads, D=128, a
  10x13 grid = 130 tokens/frame, 384 frames, synthetic temporally correlated KV, so this is indicative only):

  | mode | INT4 tokens / head (mean over compressions) | live key groups (mean) |
  | --- | --- | --- |
  | baseline tar+van+pool | 9808 | 736 |
  | (A) tar | 10216 | 619 |
  | (B) van+pool | 10029 | 674 |
  | (C) uniform | 9527 | 818 |

  For comparison, the FP16 eviction keeps (34 - 5) x 130 = 3770 past tokens. The real per-question counts are
  recorded in every result (`quant_tokens_per_head`, `retained_vision_tokens_per_head`, `kivi_key_groups`,
  `kv_bytes`), so the actual token counts of each run can be reported next to the accuracy.

### Recorded metadata

`experiment_config` in `results.json` (with `kv_bits` 4 / 2 only, so FP16 configs are unchanged) gains:

```json
"tar": "on|off", "van": "on|off", "uniform_select": false|true,
"selection": "tar+van+pool" | "tar" | "van+pool" | "uniform",
"adaptive_pooling_effective": true|false
```

The existing `adaptive_pooling`, `tar_ratio`, `query_ratio`, `kv_quantizer`, `kivi_residual`, ... are kept as before.

## How to run

These commands are the same as the baseline submission (`scripts/submit_int4_kivi_pool_mlvu_b46.sh` →
`scripts/eval_ovu_slurm.sbatch`), with one flag and a new `EXP_TAG` added. A new tag is required because the sbatch
skips shards whose `results.json` already exists. From the repository root on the cluster:

```bash
export PYTHON_BIN=<same interpreter as 112986>   # submit script default: $REF/.venv/bin/python
export MODEL=Qwen/Qwen2-VL-7B-Instruct DATASET=mlvu METHOD=infinipot-v
export BLOCK_SIZE=46 COMPRESS_FRAMES=34 MAX_FRAMES=768 OUTPUT_DIR=results/ovu
BASE=(--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125
      --kv_bits 4 --adaptive_pooling --kv_quantizer kivi)

# (A) TaR + Pool, VaN off  (Pool is a no-op here, see above)
EXP_TAG=gen_mlvu_int4_kivi_pool_b46_abl_tar sbatch --array=0 -J ipv-abl-tar-b46 -t 14:00:00 --export=ALL \
    scripts/eval_ovu_slurm.sbatch "${BASE[@]}" --van off
# (B) VaN + Pool, TaR off
EXP_TAG=gen_mlvu_int4_kivi_pool_b46_abl_van sbatch --array=0 -J ipv-abl-van-b46 -t 14:00:00 --export=ALL \
    scripts/eval_ovu_slurm.sbatch "${BASE[@]}" --tar off
# (C) Uniform
EXP_TAG=gen_mlvu_int4_kivi_pool_b46_abl_uniform sbatch --array=0 -J ipv-abl-uni-b46 -t 14:00:00 --export=ALL \
    scripts/eval_ovu_slurm.sbatch "${BASE[@]}" --uniform_select
```

Check `experiment_config.selection` in each merged `results.json`: `tar`, `van+pool` and `uniform`.

## Tests

The new file `tests/test_int4_ablation.py` has 58 tests, all CPU. The references are frozen copies of main 6668085:
`tests/ref_quant_kv_main.py` (the whole `quant_kv.py`, byte-identical) and `tests/ref_qwen_inference_ovu_main.py`
(verbatim `_new_quant_cache` / `_block_wise_prefill_quant`). The tests check:

- **Default = reference, bit-exact.** Over a 5-compression stream that evicts stored tokens, with 4 layers (every
  pooling type), every stored tensor matches after each compression: codes, scales, positions, key groups, FP16
  part, carry and core mask. This covers minmax / kivi / oscar x pool on/off x INT4/INT2, plus coverage / randextra /
  uniform / swa. Separately, `_infinipot_score` (the scores, including `inf`) and `_select` (the indices) are
  `torch.equal`, on fresh and stored candidates, for `tar_share` 0 / 0.3 / 1. The whole `OfflineVideoEval` INT4 KIVI
  prefill on a tiny Qwen2.5-VL, pool on/off, gives the same cache and block log as the reference prefill + selection
  code.
- **Semantics.** tar off = reference with `tar_share 0`; van off = reference with `tar_share 1`; van off and uniform
  are unchanged by pooling; uniform = `int(i * N / keep)` picks; error cases.
- **Budget.** minmax keeps the same token count in every mode, at the expected value. kivi gives the same byte cap,
  the same fit start `min(N, cap)` and bytes <= target in every mode. The end-to-end prefill of (A), (B), (C) has the
  default's budgets, bytes <= target at every block, the right method in each compress call, and the recorded
  metadata. CLI defaults are checked too.
- **The tests can fail.** Changing `round` to `int` in the default TaR count fails 28 tests. Inverting the
  `--uniform_select` wiring fails the end-to-end reference test.

### Full suite (CPU only, no GPU jobs)

Environment: the existing venv `~/workspace/ipv-pr/venv` (torch 2.14.1+cpu, transformers 4.57.3, pytest 9.1.1);
nothing was installed. The `third_party/OSCAR` submodule is not checked out in this worktree and cannot be fetched
offline. So plain `python -m pytest tests -q` fails to collect `test_oscar.py` / `test_dump_kv.py`
(`No module named 'compute_kv_rotation'`), on unmodified main too. I put the local checkout of the pinned OSCAR commit
(41ebcdb, `~/workspace/emil/OSCAR`) on `PYTHONPATH`:

```
$ CUDA_VISIBLE_DEVICES= PYTHONPATH=~/workspace/emil/OSCAR/rotation python -m pytest tests -q -rfs --tb=line
................................................................................................. [ 35%]
.......................................... [ 51%]
..F..............................s...................................... [ 78%]
...........................................................              [100%]
=================================== FAILURES ===================================
E   subprocess.CalledProcessError: Command '[..., '.../tests/../third_party/OSCAR/rotation/compute_kv_rotation.py', ...]' returned non-zero exit status 2.
=========================== short test summary info ============================
FAILED tests/test_oscar.py::TestOscarQuantizer::test_calibrated_rotation_reduces_int2_logit_error
SKIPPED [1] tests/test_quant_kv.py:149: needs CUDA + flash_attn
1 failed, 268 passed, 1 skipped, 293 subtests passed in 33.88s
```

The one failure runs `third_party/OSCAR/rotation/compute_kv_rotation.py` from the submodule path, which is empty here.
It fails the same way on unmodified 6668085 (210 passed, 1 failed, 1 skipped). To confirm it is only the missing
submodule, I ran the same suite in a throwaway copy of this tree under `/tmp` with the pinned OSCAR checkout at
`third_party/OSCAR`. The repo was not touched:

```
$ CUDA_VISIBLE_DEVICES= python -m pytest tests -q -rfs --tb=line      # /tmp copy, submodule present
................................................................................................. [ 35%]
.......................................... [ 51%]
.................................s...................................... [ 78%]
...........................................................              [100%]
=========================== short test summary info ============================
SKIPPED [1] tests/test_quant_kv.py:149: needs CUDA + flash_attn
269 passed, 1 skipped, 293 subtests passed in 32.33s
```

The skipped test is GPU-only (FlashAttention).

## Caveats

- Under KIVI, a uniform selection can touch more key groups and then keeps somewhat fewer tokens in the same bytes
  (see the budget section). `_kivi_fit` runs at most 4 selections (`KIVI_FIT_ATTEMPTS`). If it has not converged, it
  keeps the first `fit` tokens of the last ranking, which for uniform are the earliest in time. This is pre-existing
  behaviour shared with every method. In the simulation above, the baseline, (A) and (B) always converged (0 of 24
  compressions truncated). Uniform was truncated once in 24 compressions, dropping its 11 newest past tokens out of
  about 9000.
- The `dump_positions` core masks (`track_core`, a diagnostic) are the `infinipot-v` selection under the cache's
  `--tar` / `--van` setting. With `--uniform_select` they are still full pooled InfiniPot-V.

# Equal-token INT storage of FP16 eviction's kept tokens (`--kept_kv_bits` 4 / 2, KIVI / OSCAR)

Ablation "Kept tokens를 INT2, KIVI INT4". The FP16 InfiniPot-V run (`--kv_bits 16`) is unchanged: same blocks and
budget, and `process_kv_cache`'s TaR + VaN + pooling selection. Only the kept vision tokens are stored as real INT
codes + scales (`quant_kv.KeptKVCache`, reusing `QuantizedKVCache`'s quantizers and tiled attention). The token count
per head equals the FP16 run's, and `kv_bytes` drops (`kv_bytes_if_fp16` is the FP16 bytes of the same tokens).
Details, KIVI group handling and byte formulas: `docs/kept_kv_real.md`.

| mode (`scripts/submit_dev_queue.sh`) | flags |
| --- | --- |
| `kept_int4_kivi_g64_<b>` | `--kv_bits 16 --kept_kv_bits 4 --kv_quantizer kivi --kivi_group_size 64` |
| `kept_int2_oscar_<b>` | `--kv_bits 16 --kept_kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir $ROT_DIR` |

Compare against `fp16_<b>` at the same budget: `retained_vision_tokens_per_head` must be equal. `--kept_kv_bits`
with minmax stays the simulated `KeptKVQuantizer` by default (`--kept_kv_storage auto`), so its earlier results are
unchanged.

The selection can drift from the FP16 run's after the first compression, for two reasons:
- Stored tokens are re-scored on their dequantized values.
- Later blocks attend to the INT cache.

Only the first compression's kept indices are identical by construction.
