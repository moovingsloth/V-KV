# CLAUDE.md (InfiniPot-V)

Research re-implementation of InfiniPot-V (NeurIPS 25, KV cache compression for streaming video LLMs), extended
on this fork with low-bit KV storage experiments on Qwen2-VL / Qwen2.5-VL. Results are run on the aurora Slurm
cluster (RTX 3090 × 16).

Rules that override everything here: `/data/dlehddnjs245/AGENTS.md` (nothing outside `/data/dlehddnjs245`, including
`/tmp`), `/data/dlehddnjs245/projects/SLURM_AGENT_GUIDE.md` (read before any Slurm action; `sbatch` / `srun` /
`scancel` need explicit user approval) and `/data/dlehddnjs245/projects/VISUALIZATION_GUIDE.md` (figures).

## Environment

- `source env.sh` before running anything. It points every cache, `TMPDIR` and `PATH` at `/data/dlehddnjs245`
  (`.venv` of the checkout, models in `/data/dlehddnjs245/datasets/hub`, data in `$INFINIPOT_DATA`).
- `scripts/setup_env.sh` builds `.venv` from `requirements.lock.txt` (torch 2.6 + cu124, flash-attn 2.7.4.post1).
- Compute nodes are offline: download models on the login node (`scripts/download_models.sh`), lay out data with
  `scripts/prepare_data.py`.
- Tests (CPU; the FlashAttention check needs a GPU): `python -m unittest discover -s tests -v`.
- Submit Slurm scripts from the repository root. Multi-shard runs merge with `scripts/merge_shards.py` and skip
  finished shards on resubmission.

## Code map

| File | Role |
|---|---|
| `qwen_inference_ovu.py` | Entry point: dataset loop, block-wise prefill, compression, greedy decode, metrics |
| `kvcache_utils.py` | FP16 InfiniPot-V eviction (TaR + VaN, `process_kv_cache`) |
| `quant_kv.py` | INT4 / INT2 / OSCAR quantizers and `QuantizedKVCache` (FP16 part + tiled dequantized attention) |
| `dataset_utils.py` | MLVU, Video-MME, LongVideoBench, EgoSchema loaders |
| `scripts/eval_ovu_slurm.sbatch` | Main Video-MME evaluation, 4 tasks × 4 GPUs = 16 shards |
| `scripts/paired_compare.py` | Paired accuracy, McNemar p-value and cost between two runs |
| `docs/*.md` | Experiment reports (numbers below come from them) |

## Changes merged into main (PR #1–#7, 2026-10-01 to 2026-10-08)

1. **INT4 / INT2 KV storage** (#1, `--kv_bits 4|2`). Recent frames stay FP16; past tokens chosen by TaR + VaN are
   stored quantized instead of evicted. Budgets are in bytes (FP16-equivalent), including scale / zero point /
   position overhead: 512 B per token-head in FP16, 148 B in INT4, 84 B in INT2. Keys are per-channel normalized
   (`--no_key_channel_norm` disables). `--low_mem_prefill` keeps pixels on CPU. `adaptive_pooling` is not supported
   with INT KV. Smoke / sweep: `scripts/kv_modes_smoke.sbatch`, `scripts/kv_modes_videomme.sbatch`.
2. **aurora environment** (#2): `env.sh`, `setup_env.sh`, `prepare_data.py`, `download_models.sh`,
   `resolve_model.sh`, `smoke_test.sbatch`, `eval_ovu_slurm.sbatch`.
3. **Paper-matched Video-MME reproduction** (#3, `docs/reproduction_videomme.md`). Paper settings:
   `--video_max_pixels 0 --video_total_pixels $((24576*28*28))`, `--query_ratio 0.125`, `--adaptive_pooling`,
   |C|/|M| = 0.75. The budget is read as frames (3K = block 23 / compress 17, 6K = 46 / 34). Full KV prefills in
   32-frame chunks to fit 24 GB. Qwen2-VL-7B: Full KV 63.4 (paper 63.9), 6K 62.8 (62.8), 3K 61.0 (61.2).
4. **INT4 vs FP16 eviction** (#4, `docs/int4_vs_fp16_eviction.md`, no pooling, same KV bytes): INT4 63.2 vs 62.2
   at 6K and 62.5 vs 60.5 at 3K. The gain comes from keeping ~2.5× more tokens; quantization cost is negligible
   at an equal token count, and random extra tokens (`--compression_method infinipot-v-randextra`) do almost as
   well. INT2 is worse than FP16 (58.8 / 53.8). Decode ~2.5× slower, prefill +20–25 %.
5. **Quantization error analysis** (#5, `docs/kv_quant_analysis.md`, `scripts/analyze_kv_quant.py`): key outlier
   channels; INT2 loses 12–14 dB SQNR vs INT4; key error drives the attention error (INT4 1.1 %, INT2 26 %).
6. **`--kept_kv_bits 4|2`** (#6): FP16 InfiniPot-V eviction with the kept tokens stored in INT4. Same accuracy as
   FP16 (6K 63.1 vs 62.8, 3K 61.7 vs 61.0 with pooling) at 0.28× the KV memory. Figures:
   `scripts/plot_fp16_vs_int4.py` → `docs/figures/fp16_vs_int4_{memory,extra}.{pdf,png}`.
7. **OSCAR INT2** (#7, `--kv_quantizer oscar`, `docs/oscar_int2.md`). `third_party/OSCAR` is a git submodule
   (`git submodule update --init third_party/OSCAR`); the quantizer is re-implemented in PyTorch in `quant_kv.py`.
   Published OSCAR collapses on Qwen2-VL because of the `k_proj` bias offset; per-channel key centering fixes it.
   At equal bytes OSCAR INT2 gives 62.4 (6K) / 61.3 (3K): +3.6 / +7.5 over the default INT2, still 0.8–1.2 below
   INT4. `--fake_quant_bits 2` with `--kv_bits 16` is the equal-token simulation. Calibration:
   `scripts/oscar_calibrate.sbatch` (8 MLVU videos); runs: `scripts/submit_oscar_videomme.sh`.

Current takeaway: 4-bit is the best use of a fixed KV byte budget; INT2 only works with OSCAR + key centering.

**Known issue on main (as of 41c2a33):** the conflict resolution in `75e087e` (merging #6 into the #7 branch) kept
#6's side of `qwen_inference_ovu.py` and `quant_kv.py`. The argparse flags `--kv_quantizer`, `--oscar_rotation_dir`,
`--fake_quant_bits` and the matching `OfflineVideoEval` parameters, imports and `quant_kv.FakeQuantEviction` are
gone, while `OfflineVideoEval.__init__` still reads them (`qwen_inference_ovu.py:205`), so every run on main raises
`NameError`. The working OSCAR code is in `c666282`; restore it alongside `--kept_kv_bits` before running from main.

## Conventions

- Report Video-MME as Short / Medium / Long / Avg with the job ID; compare runs with `scripts/paired_compare.py`.
- Keep `--kv_bits 16` (default) behavior identical to the original eviction; new modes are opt-in flags.
- Add a unit test under `tests/` for each new KV mode; quantizer tests run on CPU.
