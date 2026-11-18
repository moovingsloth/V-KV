# Research evidence audit — 2026-11-18

Read directly from completed server `accuracy.json` and `efficiency.json` files. These results belong to the recorded experiment revisions, not to the current maintenance commit. All rows below have 900 questions per split; smoke runs are excluded.

## Layer-wise mixed precision (#57)

Revision: `d94fc52`; Qwen2-VL-7B; Video-MME; InfiniPot-V 6K with pooling; 14 layers at KIVI INT4 and 14 at OSCAR INT2 (average payload width 3 bits). The earlier issue text mentioning KIVI INT2 is obsolete: these completed runs use OSCAR INT2.

| Assignment | Split | Accuracy (%) | Prefill (s/q) | Decode (s/q) | Decode (tok/s) | Peak allocated (GiB) | KV (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| blue4_red2 | long | 53.11 | 26.751 | 0.224 | 8.919 | 16.601 | 249.21 |
| blue4_red2 | short | 73.89 | 9.587 | 0.232 | 8.614 | 20.152 | 568.96 |
| rand4_seed0 | long | 53.44 | 26.730 | 0.249 | 8.021 | 16.601 | 249.21 |
| rand4_seed0 | short | 72.78 | 9.627 | 0.252 | 7.930 | 20.152 | 568.96 |
| red4_blue2 | long | 53.56 | 27.058 | 0.228 | 8.767 | 16.601 | 249.21 |
| red4_blue2 | short | 74.44 | 9.700 | 0.233 | 8.571 | 20.152 | 568.96 |

Long-split accuracy is 53.56% for red4_blue2, 53.11% for the reversed allocation, and 53.44% for the random allocation. This is a small observed difference; no significance or generalization claim is made. Uniform INT2/INT4 baselines are not included in this table.

## Token-matched quantization (#59)

Revision: `c86fd3a`; the retained tokens replay the FP16 6K run. Question KV remains FP16. The reason-generation setting uses `min_new_tokens=128`, `max_new_tokens=512`; it must not be compared directly with short-answer latency.

| Storage | Split | Accuracy (%) | Prefill (s/q) | Decode (s/q) | Decode (tok/s) | Peak allocated (GiB) | KV (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| tok-all2 | long | 52.44 | 19.531 | 19.205 | 8.863 | 16.601 | 88.87 |
| tok-all2 | short | 74.67 | 9.208 | 25.769 | 7.394 | 20.152 | 358.30 |
| tok-all4 | long | 52.67 | 19.910 | 20.944 | 8.096 | 16.601 | 152.64 |
| tok-all4 | short | 74.89 | 9.234 | 27.835 | 6.956 | 20.152 | 424.46 |
| tok-red4_blue2 | long | 52.11 | 19.818 | 17.914 | 9.208 | 16.601 | 119.52 |
| tok-red4_blue2 | short | 74.89 | 9.234 | 26.206 | 7.346 | 20.152 | 391.38 |

Long-split accuracy is 52.67% for all4, 52.44% for all2, and 52.11% for the layer-wise mixed allocation. Under this setting, the mixed allocation does not improve on either uniform allocation.

## Remaining experiment work

- #55: 25%/50% head-mix results exist; 75% tasks were still running at the audit. Do not mark the full sweep complete yet.
- #63: the two-question condition-B smoke exists at revision `773ab4f`; the full A/B runs are not verified complete.
- #67: long-distance assignments exist, but complete evaluations were not found at the audit.

## Measured attention, V, and output (#61)

![Measured attention, cached values, and attention output.](figures/measured_qt_vdim_L20H14/attention_v_output.png)

MLVU `needle_11`, question Q206; Qwen2-VL-7B; layer 20, query head 14, KV head 2. Source revision
`234d6accfcca393fd53b086964cf5e5d96f13747`, clean. The saved probability matrix has shape `[76, 50011]`, V is
`[50011, 128]`, and the captured pre-projection output is `[76, 128]`. Recomputing `P @ V` from the saved tensors
gives relative L2 error **0.001729** and maximum absolute error **0.008142**; the original capture's relative
tolerance was 0.05. Video keys receive mean attention mass **0.332949**; the figure does not renormalize away the
remaining system/text mass.

Panel (a) uses question queries on the vertical axis. V in panel (b) is indexed by video keys, while panel (c) uses
question queries. Repeating V across questions would misrepresent the tensor, so these axes intentionally differ.
The [caption](figures/measured_qt_vdim_L20H14/captions.md),
[provenance](figures/measured_qt_vdim_L20H14/provenance.json), and separate PNG/PDF panels are stored beside the figure.

```bash
python scripts/plot_qt_vdim.py \
  --dump-dir /data/dlehddnjs245/tmp/attn_kv_1117_qt_vdim/slot01_mlvu/fullkv \
  --out-dir docs/figures/measured_qt_vdim_L20H14 --layer 20 --head 14
```

Matplotlib is required to render. `--export-only --out-dir <subset>` creates a lossless single-layer subset for
rendering on another machine. The raw tensors are kept on the research server and are not committed to this repo.

## Video-query attention extraction (#64)

Both requested full-KV archives exist under `/data/dlehddnjs245/tmp/attn_kv_1118_v2v/`:

| Slot | Frame probability / weighted maps | Key means | V norms |
|---|---|---|---|
| needle_11 (slot01_mlvu) | `[28, 28, 384, 384]` | `[28, 28, 50011]` | `[28, 4, 50011]` |
| TGom0uiW130 (slot03_videomme) | `[28, 28, 384, 384]` | `[28, 28, 46189]` | `[28, 4, 46189]` |

Metadata and NPZ array headers were checked for both archives, including system/first-token shares, token types,
token frames, and diagonal/previous-frame summaries. The CPU suite checks causal chunking and reductions against
an explicit dense reference. The GPU extraction was not repeated during this audit.

## Source directories

- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_blue4_red2_vmmelong_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_blue4_red2_vmmeshort_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_rand4_seed0_vmmelong_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_rand4_seed0_vmmeshort_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_red4_blue2_vmmelong_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/layermix/results/layermix_20261117/Qwen2-VL-7B-Instruct/layermix_red4_blue2_vmmeshort_6k_pool_d94fc52`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-all2_vmmelong_6k_pool_reasonmin128_c86fd3a`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-all2_vmmeshort_6k_pool_reasonmin128_c86fd3a`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-all4_vmmelong_6k_pool_reasonmin128_c86fd3a`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-all4_vmmeshort_6k_pool_reasonmin128_c86fd3a`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-red4_blue2_vmmelong_6k_pool_reasonmin128_c86fd3a`
- `/data/dlehddnjs245/projects/InfiniPot-V-wt/quantonly/results/quantonly_20261117/Qwen2-VL-7B-Instruct/quantonly_tok-red4_blue2_vmmeshort_6k_pool_reasonmin128_c86fd3a`
