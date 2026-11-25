# PLAN: KVTuner on Video-MME Long (3K / 6K / 12K) at 3.71 bits

Order (Dongwon, 2026-11-26 01:28 / 01:32 KST): "그리고 내일 오전까지 KVTuner도 동일 조건으로 성능 뽑아줘. 코드 없으면 알아서 재현해서" / "Long만 만들어줘."
Target: Qwen2-VL-7B, Video-MME long (900 q, `--durations long`), budgets 3K/6K/12K, greedy, avg bits
3.714 = (24x4 + 4x2)/28 like Ours, the same KV byte accounting (`cache.stats()` kv_bytes). Results due 2026-11-27 AM KST.
Branch exp/kvtuner-vmmelong-1126 (from 67eab54). No main merge, no force-push.

## Method (reproduction of arXiv 2502.04420, official code cmd2001/KVTuner@96dd05e)
The official code covers text LLMs only (lm-eval/GSM8K, presets for Llama-3.1/Mistral/Qwen2.5). It has no Qwen2-VL preset and no video path.
We rerun its search on our model with our two quantizers (KV4 = KIVI g64, KV2 = OSCAR):
- Sec 5.1: f_m(P) = sum(P)/(2L), average equivalent bits. With K = V widths, 4 low layers give 3.714.
- Sec 5.3 intra-layer: "we prune those that are not part of the Pareto frontier, considering both the equivalent KV
  cache quantization precision and the relative attention output errors". Candidates are {KV4, KV2}. The eval allows only 4 or 2
  bits with the same width for K and V, and the official Qwen2.5-7B KIVI presets use only symmetric pairs (KV8/KV4/KV2).
- Sec 5.3 inter-layer: "Inter-layer Clustering ... based on relative attention output errors". App D.1.2: "The
  clustering algorithm is DBSCAN ... epsilon=0.05 and min_samples=2".
- Sec 5.3: "sensitivity ... is the inherent model property and is independent of the input prompts", so offline
  calibration data is enough.
- App D.3: "optuna ... MOEA/D ... 200 search iterations" on calibration accuracy. **Deviation:** we cannot run this by the deadline
  (each trial needs video prefills). We replace it with the exact minimum of summed layer sensitivity over cluster-respecting
  assignments that hit exactly 3.714 bits. The deviation is recorded in the config `description` and in the results notes.

Sensitivity input (reused, not recomputed): `headmix/results/headmix_20261117/sensitivity/sensitivity_table.csv`.
It has 112 rows (28 layers x 4 KV heads), 8 MLVU OSCAR-calibration videos, and 6K pooling on. Each variant puts one KV head at 2-bit OSCAR and
keeps everything else at 4-bit KIVI g64. These are calibration videos, not Video-MME, so there is no test leakage.
Layer sensitivity: s_l = sum over the 4 KV heads of `attn_out_rel_mean`. This is the KV2-vs-KV4 relative attention-output
error, the metric KVTuner names. `attn_out_rel` is the *squared* error after o_proj divided by the squared norm (headmix_sensitivity.py:350).
The 4 KV heads feed disjoint column blocks of o_proj, so their error vectors are approximately uncorrelated and the squared errors add.
The sum is therefore the first-order estimate of the error when the whole layer is KV2. Mean would rank layers the same; the sum keeps the scale.

## 1. `scripts/kvtuner_search.py` (CPU only, numpy/csv; sklearn is NOT in the venv)
1. Load the csv and check 28 x 4 unique (layer, kv_head) rows with no NaN. If not, fail loudly. Compute s_l and the csv sha256.
2. Intra-layer Pareto pruning over {KV4, KV2}: KV4 has error 0 (it is the reference), KV2 has s_l > 0. Both stay on the frontier, and this is checked and logged.
3. DBSCAN on min-max normalized s_l (1-D, Euclidean), eps 0.05, min_samples 2, implemented exactly (about 30 lines,
   deterministic, layers visited in index order, sklearn semantics: core = at least 2 points within eps including itself, noise = -1).
   Each noise point is its own group.
4. Selection: choose groups so that exactly 4 layers are KV2 and the summed s_l is minimal. Whole groups are taken, and at most one
   group may be split; in that case its least-sensitive members are taken. Search is exhaustive over group subsets (small),
   with ties broken by the lexicographically smallest layer list.
5. Write `configs/kvtuner/kvtuner_3p71.json` in the configs/layermix format: layer_bits, high_bit_layers, low_bit_layers,
   high_bits 4, low_bits 2, avg_bits 3.7143, model, description (with the deviation), source "kvtuner". Also include
   `sensitivity` (28 floats), `cluster_labels`, `split_cluster`, `input_csv`, `input_csv_sha256`, `eps`, `min_samples`.
   Print a table with layer, s_l, normalized s_l, cluster, and bits. CLI: `--csv --out --n_low 4 --eps 0.05 --min_samples 2`.

## 2. `scripts/submit_layermix_eval.sh` changes
- `BUDGET` = 3k|6k|12k (default 6k) maps to BLOCK_SIZE/COMPRESS_FRAMES 23/17 (job 115749), 46/34 (117397, 124318), and 92/68
  (115737). The tag uses `_${BUDGET}_pool_`. The job name gets `-${BUDGET}` only when BUDGET != 6k, so that 6K tags and names stay
  byte-identical to today.
- In cond_args, if `configs/kvtuner/<cond>.json` exists, use it with `--layer_bits` (same flags as the layermix conds) and tag prefix `kvtuner`.
- `EXCLUDE` (optional) adds `--exclude="$EXCLUDE"` to sbatch. aurora-g6 fails with "Unable to determine the device handle for
  GPU0000:23:00.0". Validate it against `^[A-Za-z0-9,\[\]-]+$`.
- `scripts/layermix_summary.py`: also glob `kvtuner_*` and add `kv_mib` = mean per-question `kv_bytes` / 2^20.
  Existing columns are unchanged.

## 3. Tests (`tests/test_kvtuner.py`, CPU, run with the dev-queue venv, TMPDIR=/data/dlehddnjs245/tmp/pytmp)
- DBSCAN matches hand-computed labels on synthetic 1-D data (chain, noise, two clusters). Selection on a synthetic table:
  whole-cluster choice, the split-cluster case, and tie-breaking.
- Real table: exactly 4 low layers, avg_bits 3.7143 (to 4 dp), two runs produce byte-identical json, the sha256 recorded, and
  `configs/kvtuner/kvtuner_3p71.json` equal to a fresh regeneration.
- Submitter DRY_RUN on a clean commit (the pattern of `test_submit_script_mlvu_dry_run`, OUTPUT_DIR in the scratch area):
  3k/6k/12k give 23/17, 46/34, 92/68 and tags `_3k_`/`_6k_`/`_12k_`. The default (no BUDGET) gives the same tag and name as
  before (`layermix_first4lo_vmmelong_6k_pool_<sha>`, `lmix-<sha>-first4lo-long-0of4`). EXCLUDE appears in the command, and bad
  BUDGET/EXCLUDE values are refused. Existing tests/test_layermix.py must still pass (pre-existing failures noted, not hidden).
- Lint/format (ruff if contained in the venv, else `python -m py_compile` + `bash -n`).

## 4. Run plan (after review + commit; WT=this worktree, EXPECTED_SHA=new HEAD)
Common env: `WT=<this wt> CONDS=kvtuner_3p71 SPLITS=long LONG_SHARDS=5 OUTPUT_DIR=<wt>/results/kvtuner_vmmelong_20261126 EXCLUDE=aurora-g6`.
1. `DRY_RUN=1`, then `TEST_ONLY=1`, for each BUDGET.
2. `SMOKE=1 BUDGET=6k` (2 questions). Check the `[layermix] layer_bits=[...]` log line against the json, and check that kv_bytes is present.
3. Full: BUDGET=3k, 6k, 12k x 5 shards = 15 one-GPU jobs, 900 q each.
Cost: layermix first4lo long (124318-124321) took about 1h46m per 225 q (~28 s/q). 900 x 3 x 28 s comes to about 21 GPU-h, which is about 1.4 h per
180-q shard. 12K is slower than 6K, so TIME_LIMIT stays 06:00:00. 15 jobs fit under the 16-GPU QoS.

## 5. Metrics and success
Per budget, computed like `scripts/layermix_summary.py:rows_of`:
- accuracy = mean is_correct
- KV MiB = mean kv_bytes / 2^20
- peak GPU memory = max peak_mem_allocated_gib
- latency = mean inference_time
- throughput = n x 3600 / sum(inference_time) (questions per GPU-hour)

Report them next to Ours (3.71 bits) from the existing efficiency table rows.
Success: 900/900 questions per budget after merge_shards, no error rows, every metric non-null, and effective layer bits = 3.714.
