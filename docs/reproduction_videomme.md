# Video-MME reproduction (RTX 3090 × 16, aurora Slurm)

Offline video understanding on Video-MME without subtitles (2700 questions, 900 videos), Qwen2-VL-7B-Instruct,
up to 768 frames at 2 fps. Paper numbers are from [arXiv 2506.15745](https://arxiv.org/abs/2506.15745)
Table 2 (Video-MME S/M/L; the average is the mean of the three, which equals Table 1 for 6K and Full KV).

## Paper-matched setting

| | Paper (App. A.2, B.1) | Repository defaults (`scripts/eval/run_ovu.sh`) | Used here |
|---|---|---|---|
| Frame sampling | 768 frames max, `VIDEO_MIN/MAX_PIXEL = 128×28×28 / 768×28×28`, "384 frames × 130 tokens = 49,920" | `max_pixels = 128×28×28` for every video | `--video_max_pixels 0 --video_total_pixels $((24576*28*28))` |
| TaR / VaN ratio α | 0.5 | 0.5 | 0.5 |
| Recent frames r | 0.125 | 0.25 | `--query_ratio 0.125` |
| \|C\| / \|M\| | 0.75 | 24 / 32 | 0.75 |
| VaN pooling | layer-wise adaptive pooling | off (`_non_pool`) | `--adaptive_pooling` |
| Budget M | 3K / 6K | block 32 frames | see below |

**Pixels.** qwen-vl-utils sets `max_pixels = max(min(768×28×28, total_pixels / nframes × 2), 1.05 × min_pixels)`.
With `total_pixels = 24576×28×28` (the older qwen-vl-utils default), a 768-frame 4:3 video gets 280×364 = 130
tokens per frame and 384 × 130 = 49,920 tokens, exactly the paper's figure; the measured maximum context over
Video-MME is 49.9K. Videos shorter than about 3 minutes get more tokens per frame (Video-MME short: 321 on average,
22.4K tokens per video, versus 120 and 9.6K with the repository default). Medium and long videos are nearly
unchanged (≈120 tokens per frame).

**Budget.** The paper does not say how a 3K / 6K budget maps to frames. Two readings were run:
- tokens (`--kv_budget 3000|6000`): frames per block = M / tokens per frame of each video;
- frames at 130 tokens per frame (`BLOCK_SIZE=23|46`, `COMPRESS_FRAMES=17|34`), so short videos hold more tokens.

## Results

| Run | Budget | Short | Medium | Long | Avg | Δ avg vs paper |
|---|---|---|---|---|---|---|
| Paper Full KV | 50K | 74.7 | 62.1 | 55.0 | 63.9 | |
| **Full KV** (job 109471) | 49.9K max | 74.8 | 62.0 | 53.3 | 63.4 | −0.5 |
| Paper InfiniPot-V | 6K | 74.1 | 60.8 | 53.4 | 62.8 | |
| **InfiniPot-V, 6K tokens** (109458) | 6000 tokens | 72.8 | 61.3 | 53.3 | 62.5 | −0.3 |
| **InfiniPot-V, 6K frames** (110007) | 46 / 34 frames | 74.6 | 61.4 | 52.4 | 62.8 | 0.0 |
| Paper InfiniPot-V | 3K | 73.9 | 57.8 | 51.8 | 61.2 | |
| **InfiniPot-V, 3K frames** (109532) | 23 / 17 frames | 72.9 | 57.9 | 52.1 | 61.0 | −0.2 |
| InfiniPot-V, 3K tokens (109472) | 3000 tokens | 69.6 | 58.7 | 52.8 | 60.3 | −0.9 |

Ablations at 6K tokens (paper setting except for the listed change):

| Change | Short | Medium | Long | Avg | Δ vs 6K tokens |
|---|---|---|---|---|---|
| no adaptive pooling (109522) | 72.7 | 60.6 | 51.4 | 61.6 | −0.9 |
| r = 0.25 (109523) | 72.0 | 60.8 | 52.3 | 61.7 | −0.8 |
| repository defaults: 128×28×28 pixels, r = 0.25, no pooling, block 48 / 36 (109349) | 72.9 | 59.8 | 52.0 | 61.6 | −0.9 |
| repository defaults, block 24 / 18 (109348) | 71.1 | 58.0 | 50.6 | 59.9 | (3K: −1.3 vs paper) |

The first 6K frame-block run (job 109533) ran out of memory: a short video that fits in one 46-frame block
(up to 33K tokens) went through `model.generate()`, whose prompt × vocabulary logits do not fit 24 GB. Such videos
are now prefilled as one uncompressed block (greedy decoding either way), and job 110007 completed.

### Assessment

- Full KV matches the paper within 0.5 points on average (short +0.1, medium −0.1); the evaluation pipeline
  (frame sampling, prompt, answer extraction) agrees with the paper's. Long is 1.7 below, about one standard
  error of a 900-question split (≈1.6 points). Full KV here prefills in 32-frame chunks (exact causal attention)
  and decodes greedily without the model's `generate()` (see below).
- InfiniPot-V with the paper's hyper-parameters and a frame budget at 130 tokens per frame reproduces Table 2:
  6K matches the paper's average exactly (62.8; S/M/L +0.5 / +0.6 / −1.0) and 3K is 0.2 below (61.0 vs 61.2).
  Every split is within one standard error of a 900-question split (≈1.6 points).
- The frame reading of the budget is what matches the paper's short videos: with a token budget, short videos
  (321 tokens per frame on average) keep far fewer frames, and short accuracy drops to 72.8 (6K) / 69.6 (3K)
  against the paper's 74.1 / 73.9; with frame blocks it is 74.6 / 72.9. Medium and long are nearly unaffected
  because they already have ≈120–130 tokens per frame.
- Adaptive pooling (+0.9, mostly long +1.9) and r = 0.125 (+0.8) both help, as the paper reports.

## Code changes needed

Running the released code:
- `generate()` referenced an undefined `MAX_GEN_TOKENS`.
- `torch.load` of dumped inputs fails under torch 2.6 (`weights_only=True` default).
- The Video-MME loader iterated over a `DatasetDict` (split names instead of rows) and required the Hub;
  it reads the local parquet now.
- transformers 4.57.3 queries the Hub while loading a tokenizer by repo id even with `HF_HUB_OFFLINE=1`;
  jobs pass a local snapshot directory named after the repo (`scripts/setup/resolve_model.sh`).
- Dump paths were hard-coded to MLVU; they follow `<root>/video_sampled_qwen_<frames>[_maxpx…_totpx…]/`
  and are written atomically.

Matching the paper and fitting a 24 GB GPU:
- `--video_max_pixels`, `--video_total_pixels`, `--kv_budget`, `--compress_ratio` (above).
- `--compression_method none`: full KV cache with block-wise prefill. Qwen2-VL in transformers 4.57 has no
  `logits_to_keep`, so `model.generate()` builds prompt × vocabulary logits (6–15 GB for 23K–50K tokens);
  block prefill now calls the language model without the LM head, which leaves InfiniPot-V outputs unchanged.
- At least one recent (query) frame in TaR; with zero, the `[-0:]` slices selected every frame.

## Cost on RTX 3090

- One 7B replica per GPU: peak 17–20 GiB (Full KV 18.9 GiB at 46K tokens), host RSS ≈ 17 GB per worker.
- 16 shards (4 array tasks × 4 GPUs): ≈45–60 min per task once inputs are dumped.
- First decode of all 900 videos: ≈30–40 s for an hour-long video on 8 CPUs; dumps take 261 GB
  (repository pixels) and a similar amount for paper pixels. Qwen2-VL and Qwen2.5-VL share them (identical
  preprocessor configs).

## How to run

```bash
bash scripts/setup/setup_env.sh
.venv/bin/python scripts/setup/prepare_data.py --datasets videomme
bash scripts/setup/download_models.sh Qwen/Qwen2-VL-7B-Instruct
sbatch scripts/eval/smoke_test.sbatch

PAPER="--video_max_pixels 0 --video_total_pixels $((24576*28*28))"
IPV="--tar_ratio 0.5 --query_ratio 0.125 --adaptive_pooling"
M=Qwen/Qwen2-VL-7B-Instruct
# Full KV
MODEL=$M METHOD=none BLOCK_SIZE=32 COMPRESS_FRAMES=0 EXP_TAG=paper_fullkv \
    sbatch -t 03:00:00 --mem-per-cpu=3G scripts/eval/eval_ovu_slurm.sbatch $PAPER
# InfiniPot-V 3K (frame budget); 6K: BLOCK_SIZE=46 COMPRESS_FRAMES=34, or --kv_budget 6000
MODEL=$M BLOCK_SIZE=23 COMPRESS_FRAMES=17 EXP_TAG=paper_ipv_3k_frames \
    sbatch -t 03:00:00 --mem-per-cpu=3G scripts/eval/eval_ovu_slurm.sbatch $PAPER $IPV
```

Qwen2.5-VL-7B (not evaluated in the paper), repository defaults, block 32 / 24: 72.0 / 59.4 / 50.9, avg 60.8.
