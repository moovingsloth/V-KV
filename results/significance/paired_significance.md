# Paired significance, Video-MME (Qwen2-VL-7B-Instruct)

diff = X − Y in pp. b = only X correct, c = only Y correct. p: exact two-sided McNemar (binomial on b vs c). 95% CI: paired bootstrap, 10000 resamples of questions within the split, seed 0 (stdlib random.Random). Correct = `predicted_answer == ground_truth` (as in accuracy.json). Questions are keyed by `question_id`, or by `(video_name, question)` in cmp_* runs that lack it; duplicates keep the last occurrence.

## Runs

| Run | Slurm jobs | shard files | rows | dup rows | n | Acc (%) | accuracy.json (%) |
|---|---|---|---|---|---|---|---|
| abl_base | 113285 (shard 3), 113298 (shard 0), 113311 (shard 1), 113312 (shard 2) | 4 | 2700 | 0 | 2700 | 63.48 | 63.48 |
| abl_tar | 113286 (shard 3), 113313 (shard 0), 113321 (shard 1), 113322 (shard 2) | 4 | 2700 | 0 | 2700 | 62.89 | 62.89 |
| abl_van | 113284 (shard 3), 113295 (shard 0), 113296 (shard 1), 113297 (shard 2) | 4 | 2700 | 0 | 2700 | 63.19 | 63.19 |
| abl_uniform | 113287 (shard 3), 113323 (shard 0), 113324 (shard 1), 113325 (shard 2) | 4 | 2700 | 0 | 2700 | 62.11 | 62.11 |
| cmp_int4_6kf | 110137 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 63.19 | 63.19 |
| cmp_int4_3kf | 110139 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 62.52 | 62.52 |
| cmp_fp16_nopool_6kf | 110136 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 62.19 | 62.19 |
| cmp_fp16_nopool_3kf | 110138 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 60.52 | 60.52 |
| cmp_fp16_nopool_eqtok | 110210 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 63.11 | 63.11 |
| cmp_int4_randextra_6kf | 110211 (shard 0,1,2,3) | 4 | 2700 | 0 | 2700 | 63.04 | 63.04 |

Run directories are under `/data/dlehddnjs245/projects/InfiniPot-V`: abl_* = `.claude/worktrees/abl-1014/results/ovu/Qwen2-VL-7B-Instruct/gen_vmme_int4_kivi_pool_b46_abl_*`, cmp_* = `.claude/worktrees/videomme-paper-repro/results/ovu/Qwen2-VL-7B-Instruct/cmp_*`.

## abl_base vs abl_tar

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.48 | 62.89 | +0.59 | [-0.48, +1.67] | 117 | 101 | 0.310 |
| short | 900 | 74.22 | 74.22 | +0.00 | [+0.00, +0.00] | 0 | 0 | 1.000 |
| medium | 900 | 62.00 | 60.33 | +1.67 | [-0.78, +4.00] | 68 | 53 | 0.203 |
| long | 900 | 54.22 | 54.11 | +0.11 | [-2.11, +2.33] | 49 | 48 | 1.000 |

## abl_base vs abl_van

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.48 | 63.19 | +0.30 | [-0.41, +1.04] | 54 | 46 | 0.484 |
| short | 900 | 74.22 | 74.33 | -0.11 | [-0.33, +0.00] | 0 | 1 | 1.000 |
| medium | 900 | 62.00 | 61.56 | +0.44 | [-1.11, +2.00] | 27 | 23 | 0.672 |
| long | 900 | 54.22 | 53.67 | +0.56 | [-0.89, +2.11] | 27 | 22 | 0.568 |

## abl_base vs abl_uniform

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.48 | 62.11 | +1.37 | [+0.33, +2.44] | 125 | 88 | 0.013 |
| short | 900 | 74.22 | 74.33 | -0.11 | [-0.33, +0.00] | 0 | 1 | 1.000 |
| medium | 900 | 62.00 | 59.67 | +2.33 | [+0.00, +4.78] | 71 | 50 | 0.069 |
| long | 900 | 54.22 | 52.33 | +1.89 | [-0.11, +4.00] | 54 | 37 | 0.093 |

## cmp_int4_6kf vs cmp_fp16_nopool_6kf

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.19 | 62.19 | +1.00 | [-0.07, +2.04] | 119 | 92 | 0.073 |
| short | 900 | 74.44 | 74.44 | +0.00 | [-1.11, +1.22] | 14 | 14 | 1.000 |
| medium | 900 | 62.44 | 60.67 | +1.78 | [-0.33, +3.89] | 57 | 41 | 0.129 |
| long | 900 | 52.67 | 51.44 | +1.22 | [-0.78, +3.22] | 48 | 37 | 0.278 |

## cmp_int4_3kf vs cmp_fp16_nopool_3kf

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 62.52 | 60.52 | +2.00 | [+0.81, +3.19] | 158 | 104 | 0.001 |
| short | 900 | 74.22 | 72.67 | +1.56 | [+0.00, +3.11] | 32 | 18 | 0.065 |
| medium | 900 | 60.33 | 57.78 | +2.56 | [+0.22, +4.89] | 66 | 43 | 0.035 |
| long | 900 | 53.00 | 51.11 | +1.89 | [-0.33, +4.00] | 60 | 43 | 0.114 |

## cmp_int4_6kf vs cmp_fp16_nopool_eqtok

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.19 | 63.11 | +0.07 | [-0.48, +0.63] | 32 | 30 | 0.899 |
| short | 900 | 74.44 | 74.67 | -0.22 | [-0.89, +0.44] | 4 | 6 | 0.754 |
| medium | 900 | 62.44 | 62.11 | +0.33 | [-1.00, +1.67] | 19 | 16 | 0.736 |
| long | 900 | 52.67 | 52.56 | +0.11 | [-0.78, +1.00] | 9 | 8 | 1.000 |

## cmp_int4_6kf vs cmp_int4_randextra_6kf

| Split | n | Acc X | Acc Y | diff (pp) | 95% CI (pp) | b | c | McNemar p |
|---|---|---|---|---|---|---|---|---|
| overall | 2700 | 63.19 | 63.04 | +0.15 | [-0.70, +0.96] | 65 | 61 | 0.789 |
| short | 900 | 74.44 | 74.44 | +0.00 | [+0.00, +0.00] | 0 | 0 | 1.000 |
| medium | 900 | 62.44 | 61.89 | +0.56 | [-1.22, +2.33] | 35 | 30 | 0.620 |
| long | 900 | 52.67 | 52.78 | -0.11 | [-1.78, +1.56] | 30 | 31 | 1.000 |
