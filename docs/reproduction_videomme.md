# Video-MME reproduction (RTX 3090 × 16, aurora Slurm)

Offline video understanding on Video-MME (no subtitles, 2700 questions / 900 videos), 768 frames,
`max_pixels = 128×28×28` (≈120 tokens per temporal frame), compression `infinipot-v`
(TaR ratio 0.5, query ratio 0.25, no adaptive pooling). The KV budget is `block_size × tokens per frame`;
`compress_frame_num = 0.75 × block_size` as in `scripts/run_ovu.sh`.

## Results

Paper numbers are from [arXiv 2506.15745](https://arxiv.org/abs/2506.15745) Table 1 / Table 2.
The paper evaluates Video-MME with Qwen-2-VL-7B and Qwen-2.5-VL-3B only.

| Model | Method | Budget (block / compress) | Short | Medium | Long | Avg | Source |
|---|---|---|---|---|---|---|---|
| Qwen2-VL-7B | Full KV | 50K | 74.7 | 62.1 | 55.0 | 63.9 | paper |
| Qwen2-VL-7B | InfiniPot-V | 6K | 74.1 | 60.8 | 53.4 | 62.8 | paper |
| Qwen2-VL-7B | InfiniPot-V | 3K | 73.9 | 57.8 | 51.8 | 61.2 | paper (avg of S/M/L) |
| Qwen2-VL-7B | InfiniPot-V | ≈5.8K (48 / 36) | _pending_ | | | | this repo |
| Qwen2-VL-7B | InfiniPot-V | ≈2.9K (24 / 18) | _pending_ | | | | this repo |
| Qwen2.5-VL-7B | InfiniPot-V | ≈3.8K (32 / 24) | 72.0 | 59.4 | 50.9 | 60.8 | this repo (job 109173) |

Qwen2.5-VL-7B is not in the paper, so its row is a sanity check, not a reproduction.

## Cost on RTX 3090

Measured with Qwen2.5-VL-7B, block 32:

- Peak GPU memory 17.6 GiB per worker (one 7B replica per GPU), host RSS ≈ 17 GB per worker.
- 4.0 s/question for short videos, ≈19 s for medium/long (both hit the 768-frame cap).
- First run decodes each video once (≈30–40 s for an hour-long video on 8 CPUs) and stores
  `pixel_values_videos` under `video_sampled_qwen_768/` (261 GB for all 900 videos); later runs load them.
- 16 shards: ≈1 h per array task including decoding.

## How to run

```bash
bash scripts/setup_env.sh
.venv/bin/python scripts/prepare_data.py --datasets videomme
bash scripts/download_models.sh Qwen/Qwen2-VL-7B-Instruct
sbatch scripts/smoke_test.sbatch
MODEL=Qwen/Qwen2-VL-7B-Instruct BLOCK_SIZE=48 COMPRESS_FRAMES=36 \
    sbatch -t 03:00:00 --mem-per-cpu=3G scripts/eval_ovu_slurm.sbatch
```

## Fixes needed to run the released code

- `generate()` referenced an undefined `MAX_GEN_TOKENS` (videos shorter than one block crashed).
- `torch.load` of dumped inputs fails under torch 2.6 (`weights_only=True` default).
- The Video-MME loader iterated over a `DatasetDict` (split names instead of rows) and required the Hub;
  it now reads the local parquet.
- transformers 4.57.3 queries the Hub while loading a tokenizer by repo id, which fails offline;
  jobs pass a local snapshot directory named after the repo (`scripts/resolve_model.sh`).
- Dump paths were hard-coded to MLVU and 768 frames; they now follow `<root>/video_sampled_qwen_<frames>/`
  and are written atomically so concurrent jobs can share them.
