# Paired significance, Video-MME (Qwen2-VL-7B-Instruct)

diff = X − Y in pp. b = only X correct, c = only Y correct. Correct = `predicted_answer == ground_truth` (as in accuracy.json).

- McNemar p: exact two-sided McNemar test (binomial on b vs c), raw.
- Holm p: Holm step-down correction of the McNemar p-values over the 7 pairs, applied separately to each split (overall, short, medium, long are four families of 7 tests).
- 95% CI: video-clustered paired bootstrap percentile interval. Each resample draws the split's videos with replacement (taken from `video_name`) and keeps all 3 questions of each drawn video; 10000 resamples, Python `random.Random(0)` seeded per row.
- Questions are keyed by `question_id`, or by `(video_name, question)` in cmp_* runs that lack it. Duplicate keys keep the occurrence from the newest partial.jsonl (file mtime; a rerun shard writes after the original), and the later line within one file. dup rows = rows dropped; conflicts = duplicated questions whose `predicted_answer` differs between occurrences.
- Each run's integer correct count (overall and per split) equals `round(fraction × n)` from its accuracy.json exactly, and `fraction × n` is an integer to within 1e-6.

## Runs

| Run | Slurm jobs | shard files | rows | dup rows | conflicts | n | Acc (%) | accuracy.json (%) |
|---|---|---|---|---|---|---|---|---|
| abl_base | 113285 (shard 3), 113298 (shard 0), 113311 (shard 1), 113312 (shard 2) | 4 | 2700 | 0 | 0 | 2700 | 63.48 | 63.48 |
| abl_tar | 113286 (shard 3), 113313 (shard 0), 113321 (shard 1), 113322 (shard 2) | 4 | 2700 | 0 | 0 | 2700 | 62.89 | 62.89 |
| abl_van | 113284 (shard 3), 113295 (shard 0), 113296 (shard 1), 113297 (shard 2) | 4 | 2700 | 0 | 0 | 2700 | 63.19 | 63.19 |
| abl_uniform | 113287 (shard 3), 113323 (shard 0), 113324 (shard 1), 113325 (shard 2) | 4 | 2700 | 0 | 0 | 2700 | 62.11 | 62.11 |
| cmp_int4_6kf | 110137 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 63.19 | 63.19 |
| cmp_int4_3kf | 110139 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 62.52 | 62.52 |
| cmp_fp16_nopool_6kf | 110136 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 62.19 | 62.19 |
| cmp_fp16_nopool_3kf | 110138 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 60.52 | 60.52 |
| cmp_fp16_nopool_eqtok | 110210 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 63.11 | 63.11 |
| cmp_int4_randextra_6kf | 110211 (shard 0,1,2,3) | 4 | 2700 | 0 | 0 | 2700 | 63.04 | 63.04 |

Run directories are under `/data/dlehddnjs245/projects/InfiniPot-V`: abl_* = `.claude/worktrees/abl-1014/results/ovu/Qwen2-VL-7B-Instruct/gen_vmme_int4_kivi_pool_b46_abl_*`, cmp_* = `.claude/worktrees/videomme-paper-repro/results/ovu/Qwen2-VL-7B-Instruct/cmp_*`.

## abl_base vs abl_tar

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.48 | 62.89 | +0.59 | [-0.48, +1.67] | 117 | 101 | 0.310 | 1.000 |
| short | 900 | 300 | 74.22 | 74.22 | +0.00 | [+0.00, +0.00] | 0 | 0 | 1.000 | 1.000 |
| medium | 900 | 300 | 62.00 | 60.33 | +1.67 | [-0.67, +4.00] | 68 | 53 | 0.203 | 0.812 |
| long | 900 | 300 | 54.22 | 54.11 | +0.11 | [-2.11, +2.33] | 49 | 48 | 1.000 | 1.000 |

## abl_base vs abl_van

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.48 | 63.19 | +0.30 | [-0.44, +1.04] | 54 | 46 | 0.484 | 1.000 |
| short | 900 | 300 | 74.22 | 74.33 | -0.11 | [-0.33, +0.00] | 0 | 1 | 1.000 | 1.000 |
| medium | 900 | 300 | 62.00 | 61.56 | +0.44 | [-1.00, +1.89] | 27 | 23 | 0.672 | 1.000 |
| long | 900 | 300 | 54.22 | 53.67 | +0.56 | [-1.11, +2.11] | 27 | 22 | 0.568 | 1.000 |

## abl_base vs abl_uniform

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.48 | 62.11 | +1.37 | [+0.26, +2.48] | 125 | 88 | 0.013 | 0.081 |
| short | 900 | 300 | 74.22 | 74.33 | -0.11 | [-0.33, +0.00] | 0 | 1 | 1.000 | 1.000 |
| medium | 900 | 300 | 62.00 | 59.67 | +2.33 | [-0.11, +4.78] | 71 | 50 | 0.069 | 0.412 |
| long | 900 | 300 | 54.22 | 52.33 | +1.89 | [-0.33, +4.11] | 54 | 37 | 0.093 | 0.651 |

## cmp_int4_6kf vs cmp_fp16_nopool_6kf

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.19 | 62.19 | +1.00 | [-0.07, +2.07] | 119 | 92 | 0.073 | 0.366 |
| short | 900 | 300 | 74.44 | 74.44 | +0.00 | [-1.22, +1.22] | 14 | 14 | 1.000 | 1.000 |
| medium | 900 | 300 | 62.44 | 60.67 | +1.78 | [-0.44, +4.00] | 57 | 41 | 0.129 | 0.646 |
| long | 900 | 300 | 52.67 | 51.44 | +1.22 | [-0.78, +3.22] | 48 | 37 | 0.278 | 1.000 |

## cmp_int4_3kf vs cmp_fp16_nopool_3kf

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 62.52 | 60.52 | +2.00 | [+0.85, +3.11] | 158 | 104 | 0.001 | 0.007 |
| short | 900 | 300 | 74.22 | 72.67 | +1.56 | [+0.00, +3.11] | 32 | 18 | 0.065 | 0.454 |
| medium | 900 | 300 | 60.33 | 57.78 | +2.56 | [+0.44, +4.67] | 66 | 43 | 0.035 | 0.242 |
| long | 900 | 300 | 53.00 | 51.11 | +1.89 | [-0.33, +4.11] | 60 | 43 | 0.114 | 0.687 |

## cmp_int4_6kf vs cmp_fp16_nopool_eqtok

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.19 | 63.11 | +0.07 | [-0.48, +0.63] | 32 | 30 | 0.899 | 1.000 |
| short | 900 | 300 | 74.44 | 74.67 | -0.22 | [-0.89, +0.44] | 4 | 6 | 0.754 | 1.000 |
| medium | 900 | 300 | 62.44 | 62.11 | +0.33 | [-0.89, +1.56] | 19 | 16 | 0.736 | 1.000 |
| long | 900 | 300 | 52.67 | 52.56 | +0.11 | [-0.78, +1.00] | 9 | 8 | 1.000 | 1.000 |

## cmp_int4_6kf vs cmp_int4_randextra_6kf

| Split | n | videos | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 900 | 63.19 | 63.04 | +0.15 | [-0.63, +0.93] | 65 | 61 | 0.789 | 1.000 |
| short | 900 | 300 | 74.44 | 74.44 | +0.00 | [+0.00, +0.00] | 0 | 0 | 1.000 | 1.000 |
| medium | 900 | 300 | 62.44 | 61.89 | +0.56 | [-1.11, +2.22] | 35 | 30 | 0.620 | 1.000 |
| long | 900 | 300 | 52.67 | 52.78 | -0.11 | [-1.67, +1.45] | 30 | 31 | 1.000 | 1.000 |
