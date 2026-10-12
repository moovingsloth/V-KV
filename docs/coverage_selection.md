# Coverage-aware extras: spend the INT4 bytes on empty spatiotemporal cells

Question: at the same KV bytes, INT4 beats FP16 eviction because it keeps more tokens, and 4 bits cost nothing at an
equal token count (`docs/int4_vs_fp16_eviction.md`). Which extra tokens are kept hardly mattered so far: random
extras 63.0 vs score-ranked 63.2 at 6K. Hypothesis: what the extra bytes buy is coverage of the video, so
extras placed in spatiotemporal cells the InfiniPot-V core leaves empty should beat random extras, which
cover cells only by chance.

## Method (`--compression_method infinipot-v-coverage`, `quant_kv.py`)
- Core: the InfiniPot-V selection (TaR + VaN) of `core_keep` tokens, the number FP16 eviction keeps in the same
  bytes. This is the same core `infinipot-v-randextra` uses.
- Cells: time bins of `--coverage_time_bin` frames x squares of `--coverage_space_block`^2 tokens of the frame
  grid (`cache.frame_grid`, from `video_grid_thw` / spatial merge). Default 1 frame x 2 x 2 tokens: 35 cells per
  130-token frame (10 x 13 grid). These cells are counted per layer and KV head.
- Extras: water filling. An extra's priority is the number of core tokens in its cell plus its rank among the
  cell's other candidates, so every cell gets one more token before any cell gets two more. Within a cell and
  between ties, the InfiniPot-V score decides (`-coverage`) or a seeded random order does (`-coverage-rand`).
- Everything else is unchanged: byte budgets, the 5 recent FP16 frames, quantization once, and re-selection of
  stored tokens at every compression. `infinipot-v` and `infinipot-v-randextra` select exactly what they selected
  before this change (checked against the previous commit).

Synthetic check (4 heads, 50K candidates, keep 13K, core 3.8K, 1 x 2 cells: 13.5K cells): the core covers 3.4K
cells, core + random extras 9.0K, coverage 12.6K. The selection takes 12 ms per layer on CPU.

## Coverage measurement (`--dump_positions N`, `scripts/kv_coverage.py`)
`--dump_positions N` saves the kept token positions after prefill (and which ones belong to the core) for the
first N videos of each shard to `<run>/shards/*/positions/<video>.pt`. One video at 3K is about 1.5 MB.
`scripts/kv_coverage.py RUN_DIR ...` reports, per run and duration: past frames, kept tokens per head, the share
of past frames with any kept token, the longest gap without one, and cell coverage of all kept tokens, of the core
alone, and of the union over a layer's heads, at several cell sizes. The core numbers are an approximation of
FP16 eviction: FP16 eviction picks from fewer stored candidates.

## Runs
3K, where INT4 gained most and the gap to Full KV (63.4) is largest. Each run uses 16 RTX 3090s (4 array tasks x 4
shards) and dumps the positions of every video; the runs are chained so that only one holds the 16 GPUs.

| Run | What it separates |
|---|---|
| INT4 `infinipot-v-randextra` 3K | the baseline that is missing at 3K: core + random extras |
| INT4 `infinipot-v-coverage-rand` 3K | − randextra: the effect of coverage alone (both random within the extras) |
| INT4 `infinipot-v-coverage` 3K | − coverage-rand: whether the score still matters once coverage is fixed |

```bash
export PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro/.venv/bin/python
PAPER="--video_max_pixels 0 --video_total_pixels $((24576*28*28))"
COMMON="--tar_ratio 0.5 --query_ratio 0.125 --kv_bits 4 --dump_positions 1000"
dep=()
for run in randextra:infinipot-v-randextra covrand:infinipot-v-coverage-rand coverage:infinipot-v-coverage; do
    id=$(MODEL=Qwen/Qwen2-VL-7B-Instruct METHOD=${run#*:} BLOCK_SIZE=23 COMPRESS_FRAMES=17 \
         EXP_TAG=cmp_int4_${run%%:*}_3kf sbatch --parsable -J ipv-cov-${run%%:*}-3k --array=0-3 \
         -t 02:30:00 --mem-per-cpu=3G "${dep[@]}" scripts/eval_ovu_slurm.sbatch $PAPER $COMMON)
    dep=(--dependency=afterany:${id%%_*})
done
$PYTHON_BIN scripts/kv_coverage.py results/ovu/Qwen2-VL-7B-Instruct/cmp_int4_{randextra,covrand,coverage}_3kf
```

Reading the results: coverage should be compared with McNemar on the paired questions, as in the INT4 doc. If
`coverage-rand` beats `randextra` and covers more cells, the bytes are better spent on empty cells than on more
tokens in covered ones. That is the case for a coverage-first bit allocation (core in INT4, empty cells next,
including INT2 or pooled tokens for cells that would otherwise stay empty). If the two are tied, token count, not
placement, explains the INT4 gain. Cell size is then the next thing to vary (`--coverage_time_bin 4`), before
dropping the idea.
