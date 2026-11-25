# IMPLEMENTATION_NOTES: KVTuner on Video-MME long (PLAN.md), 2026-11-26

Branch exp/kvtuner-vmmelong-1126, based on 67eab54. Every python run used
`TMPDIR=/data/dlehddnjs245/tmp/pytmp` and `P=/data/dlehddnjs245/projects/InfiniPot-V-wt/dev-queue/.venv/bin/python`
(which resolves to /data/dlehddnjs245/cache/uv-python/cpython-3.11.16). No GPU runs and no sbatch were done. The
submitter was run with DRY_RUN=1 only.

## Commits
- dbde446: kvtuner_search.py, configs/kvtuner/kvtuner_3p71.{json,md}, submitter (BUDGET / EXCLUDE / kvtuner conds /
  WORKERS), layermix_summary.py (kvtuner_*, kv_mib), tests/test_kvtuner.py, PLAN.md
- f4f3f73: fixes the submitter's WORKERS>1 done-check. With `set -o pipefail`, `find` on a run dir that does not exist
  yet failed and silently aborted the script. tests/test_kvtuner.py caught this.
- 4b8c6fa: updates two source-text job-name assertions in tests/test_layermix.py (see Tests)

## Search result
```
$P scripts/kvtuner_search.py \
  --csv /data/dlehddnjs245/projects/InfiniPot-V-wt/headmix/results/headmix_20261117/sensitivity/sensitivity_table.csv \
  --out configs/kvtuner/kvtuner_3p71.json > configs/kvtuner/kvtuner_3p71.md
```
- csv sha256 c7907e95daf2f38a3469feb2fe0b795b5bc534b03ec67d88924bf27821b2571f. All 112 (layer, kv_head) rows are
  present and finite, and {KV4, KV2} are both on the Pareto frontier for all 28 layers.
- DBSCAN (eps 0.05, min_samples 2, on min-max normalized s_l) gives:
  - cluster 0 = {0, 27}, the two least sensitive layers
  - cluster 1 = 20 layers
  - cluster 2 = {14, 17, 22}
  - noise = {4, 16, 19}
- Selection takes cluster 0 whole and splits cluster 1, taking its least sensitive members 3 and 10.
  **KV2 layers = [0, 3, 10, 27], avg_bits 3.7143.** This is also the global 4 smallest s_l, so the cluster constraint
  does not change the result on this table. The next smallest layer, 24, has s_l 0.01935, against 0.01908 for layer 10.
- Regenerating the files gives a byte-identical json and md. The test checks this too.

## Submitter
- BUDGET 3k/6k/12k maps to BLOCK_SIZE/COMPRESS_FRAMES 23/17, 46/34 and 92/68. The tag uses `_<budget>_pool_`. The
  job name gets `-<budget>` after the split only when BUDGET != 6k. With no BUDGET, the default 6K tags, names and
  sbatch command are byte-identical to before.
- EXCLUDE must match `^[][A-Za-z0-9,-]+$` and is passed as `--exclude=<list>`.
- For a cond with a `configs/kvtuner/<cond>.json` file, the submitter passes `--layer_bits` with that file and uses tag
  prefix `kvtuner`.
- WORKERS>1 submits one sbatch per run: `--array=0 --ntasks=WORKERS --gpus-per-task=1`, TOTAL_SHARDS=WORKERS,
  name `lmix-<sha>-<cond>-<split>-<budget>-w<WORKERS>`. eval_ovu_slurm.sbatch then gives SHARD_OFFSET=0, and worker
  i runs shard i and the last one merges. A run is "done" when results.json exists or all WORKERS shards exist. It is
  "queued" when squeue has a job with the same name. With only some shards done, the run is submitted again, and the
  sbatch skips the shards that are done. WORKERS>1 with SMOKE or SHARDS_SUBSET is refused.
  Note: all 5 tasks of a WORKERS=5 job need GPUs at the same time. That uses 1 job slot but 5 GPUs, possibly spread
  over nodes.

DRY_RUN for the run plan (at 4b8c6fa, 3 jobs in total):
```
WT=$PWD EXPECTED_SHA=4b8c6fa CONDS=kvtuner_3p71 SPLITS=long WORKERS=5 BUDGET={3k,6k,12k} EXCLUDE=aurora-g6 \
  OUTPUT_DIR=$PWD/results/kvtuner_vmmelong_20261126 DRY_RUN=1 bash scripts/submit_layermix_eval.sh
```
-> `lmix-4b8c6fa-kvtuner_3p71-long-{3k,6k,12k}-w5`, BLOCK/COMPRESS 23/17, 46/34, 92/68,
`--array=0 --ntasks=5 --gpus-per-task=1 ... --exclude=aurora-g6`, TOTAL_SHARDS=5,
`--layer_bits <WT>/configs/kvtuner/kvtuner_3p71.json`, `--durations long`.
The EXPECTED_SHA for the real submission must be the final HEAD, which is this notes commit.

## Summary script
layermix_summary.py now also globs `kvtuner_*`. It adds a `kv_mib` column (mean per-question kv_bytes / 2^20) after
questions_per_gpu_hour; all other columns are unchanged. Run dirs other than 6k get `_<budget>` in the condition, for
example kvtuner_3p71_12k. All existing dirs are 6k, so their labels are unchanged.

## Tests and lint (results)
- `$P -m unittest tests.test_kvtuner -v` gives 15 tests, OK. The 4 submitter tests ran on a clean checkout, not skipped.
- `$P -m unittest tests.test_layermix tests.test_kvtuner` gives 35 tests, OK.
  - Before 4b8c6fa, 2 tests in test_layermix failed. Both are source-text greps of the job-name lines:
    - `test_submit_script_uses_oscar_for_2bit` was already failing at 67eab54 (stale since `${seed_name}` was added).
    - `test_submit_script_smoke_mode` broke because of the `${budget_name}` insertion.
  - Both now assert the current lines.
- The venv has no pytest, so the tests ran under `python -m unittest`.
- `/data/dlehddnjs245/anaconda3/bin/ruff check --no-cache --line-length 120 scripts/kvtuner_search.py
  scripts/layermix_summary.py tests/test_kvtuner.py` reports all checks passed.
- `/data/dlehddnjs245/anaconda3/bin/flake8 --max-line-length 120` on the same 3 files is clean.
  - tests/test_layermix.py has 2 flake8 findings (E303 at line 92, E501 at line 111). Both are already present at
    67eab54 and were not touched.
- `bash -n scripts/submit_layermix_eval.sh` passes.
- Not run: the full CPU suite (see the known pre-existing failures in test_dump_kv, test_oscar and test_int_kv_pool),
  TEST_ONLY and SMOKE (stage 3).
