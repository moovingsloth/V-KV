# 실험 히스토리: 2026-10-28 ~ 11-02

> Historical snapshot from PR #88 (`4257c90`), preserved on 2026-11-18. Job IDs, paths, results, and pending items
> below describe the original experiment revisions. They are not a validation report for the current `main`.

2026-11-02 16:50 KST 기준이다. 실험 기록(`sacct`, 각 run의 `accuracy.json`, `results.json`, `efficiency.json`,
`partial.jsonl`, 제출 스크립트와 로그)에서 다시 뽑은 값만 적었다. 결과에서 바로 읽을 수 없는 해석에는
**(추정)**을 붙였다. 이 기간에 제출한 잡은 약 220개이고(10/28 64, 10/29 99, 10/30 37, 11/01 23),
10/31에는 새로 제출한 잡이 없다.

## 1. 공통 설정

| 항목 | 값 |
| --- | --- |
| 모델 | Qwen2-VL-7B-Instruct (주 실험), Qwen2.5-VL-7B-Instruct (일부) |
| GPU | RTX 3090 24 GB, 문항당 GPU 1장 (full set은 shard 2~4개로 나눔) |
| dev subset | `results/dev_subset/videomme_dev20_seed0.txt` (Video-MME 180개 영상, 540문항, short/medium/long 153/198/189) |
| full set | Video-MME 2700문항, MLVU dev 2174문항, EgoSchema 500문항 |
| 예산 표기 | 3K = block 23 / compress 17 프레임, 6K = 46 / 34, 12K = 92 / 68 (Qwen2-VL, 312 tok/frame 기준) |
| 선택 | InfiniPot-V TaR+VaN, `tar_ratio` 0.5, `query_ratio` 0.125 (기본값) |
| `pool` / `sb` | run 이름의 `pool` = `--adaptive_pooling` 켬, `sb` = 끔 |
| INT4 | KIVI, group 64, residual 128, recent FP16 5 프레임 |
| INT2 | OSCAR, center keys, clip K 0.96 / V 0.92, recent FP16 2 프레임, 회전 `mlvu_v8_t4096` (MLVU 8개 영상, 4096 tok 보정) |
| 코드 | 대부분 `feat/decode-tps@50092c4`. full-set 3K/6K/12K 그리드는 `dev/equal-bytes@0923788` |
| 제출 래퍼 | `/data/dlehddnjs245/tmp/eff1028/eff_wrap.sbatch`: worktree의 `eval_ovu_slurm.sbatch`를 실행하면서 1 Hz `nvidia-smi` 전력 로그(`power-<job>.csv`)를 남긴다 |

정확도 표기: Video-MME와 EgoSchema는 문항 정확도(%)다. MLVU는 `accuracy.json`의 `Acc`(task별 정확도의 평균, M-avg)다.
dev540에서 1문항은 0.185%p이고, 정확도 60% 근처의 이항 표준오차는 약 2.1%p다. 아래 dev540 비교 대부분은 1~5문항 차이다.

## 2. 요약

1. **효율 측정 (10/28~29)**: dev540 3K 기준 KV는 FullKV 2085 MB, FP16 224 MB, INT4 212 MB, INT2 191 MB다.
   INT 경로는 FP16보다 prefill이 느리고(16.1 s → 24.0 / 22.5 s), decode도 느리고(26.8 → 13.1 / 10.0 tok/s),
   문항당 GPU 에너지가 크다(5574 → 7483 / 7564 J). fused 커널을 써도 INT4 16.3, INT2 11.7 tok/s로 FP16에 못 미친다.
   10~11회 반복에서 정확도는 모든 회차가 같았다(결정적). prefill 표준편차는 0.5 s 이하다.
2. **정확도 (dev540 3K)**: INT4 62.04 > FP16 59.63 > FullKV 59.44 > INT2 58.89. 12K에서는 FP16과 INT4가 61.30으로 같다.
3. **선택 ablation**: FP16과 INT4에서는 TaR+VaN 조합이 단일 성분과 uniform보다 높다
   (INT4 62.04 vs VaN만 60.19, TaR만 60.00, uniform 57.41). **INT2는 반대**여서 uniform 60.56이 기본값 58.89보다 높다.
4. **TaR 비율 스윕**: 3K에서는 0.5 근처가 FP16·INT4에 무난하다. 6K INT4에서는 0.875가 dev540 최고(61.85)였고,
   full Video-MME에서도 64.81로 FullKV(63.41)보다 1.4%p 높다. 다만 이 값은 dev540에서 고른 것이고 dev540은 full set의
   일부다. MLVU에서는 0.875가 0.5보다 낫지 않았다(66.36 vs 66.46).
5. **6K 칸 채움 (10/29~30)**: full Video-MME와 MLVU의 3K/12K 그리드에 6K 칸을 추가했다. pooling ON에서 6K INT4는
   Video-MME 63.41로 FullKV와 같다.
6. **EgoSchema (3K)**: FullKV 64.8, FP16 66.8, INT4 70.2, INT2 67.8. KV는 압축 세 방식이 모두 162 MB, FullKV는 1264 MB다.
7. **실패/문제**: qual-multiturn(Figure A1) 잡은 Slurm에서는 COMPLETED지만 5개 조건이 모두 실패했다. keep-match INT2 OSCAR 잡은
   1초 만에 실패했다. 둘 다 아직 다시 돌리지 않았다. 지금 돌고 있는 잡 가운데 **결과가 이미 있는 run을 되풀이하는 잡이 있다** (§5).

## 3. 타임라인

| 날짜 | 한 일 | 잡 |
| --- | --- | --- |
| 10/28 오전 | 효율 벤치 래퍼(전력 로그 포함) 작성. short30(90문항) 같은 토큰 수 INT 저장 비교 | 116793-7 |
| 10/28 오후 | dev540 FP16/INT4/INT2 × 3K/12K, fused 커널(85b4e99), FullKV 기준 | 116783-92, 116798 |
| 10/28 저녁 | fused 재측정(b65b287, decode tps 포함), Qwen2.5 3K, 반복 rep1/rep2, 3K selection ablation, full-set FullKV 기준(Video-MME 2700, MLVU 2174), tokpos 덤프, qual-multiturn | 116900-23, 116928-43, 116930, 116934 |
| 10/28 21:25 | 12K 반복은 `--hold`로 제출하고 3K 대기 잡이 없을 때 release (`tmp/rep12k/loop.sh`) | 116931-42 |
| 10/28 21:27~ | 6K 잡은 hold (`tmp/hold6k.log`) | 116933 외 |
| 10/29 00:18~ | OSCAR Qwen2-VL 회전 재보정, INT2 ablation 재제출, EgoSchema 빈칸(`gap1028`) | 117021-24, 117007-10 |
| 10/29 03:00~13:16 | 효율 반복 rep3~rep10 (FullKV/FP16/INT4/INT2 3K) | 117031-119 |
| 10/29 14:05 | TaR:VaN 비율 스윕 3K, 21개 (`tmp/hpsweep1029/submit.sh`) | 117159-79 |
| 10/29 15:51 | full Video-MME FullKV 재측정 (0923788) | 117137-40 |
| 10/29 저녁~10/30 | 6K: dev540 기본, 6K ablation, 6K INT4 TaR 스윕, full Video-MME/MLVU 6K 그리드 | 117281-338, 117348-455 |
| 10/30 18:15~ | 6K INT4 TaR 0.8125/0.9375, full Video-MME INT4 6K TaR 0.875 | 117604-9 |
| 10/31 | MLVU INT2 6K 마무리 (새 제출 없음) | 117443, 117453, 117496 |
| 11/01 23:14~ | 6K INT4 TaR 세분 스윕(`hp1101`), full Video-MME INT4 6K TaR 0.75/0.9375/1.0, MLVU INT4 6K TaR 0.875 | 118142-206 |
| 11/02 14:30~ | 10/29에 hold해 둔 6K 잡 release, 실행 중 | 117189, 117219, 117230, 117262, 117309, 117321 |

같은 기간의 코드 커밋(`InfiniPot-V-wt` 각 worktree):

- `26f6b47` (feat/tokpos-dump, 10/28): 모든 layer의 retained token 덤프, keep fraction, 프레임/KV cosine 보조 덤프
- `f5ee967` (dev/qual-multiturn, 10/28): 논문 Figure A1 형식의 multi-turn 정성 비교 스크립트
- `b65b287` (eff/fused-decode-tps, 10/28): fused 커널 브랜치에 decode-tps 계측(`50092c4`)을 병합
- `a2bd31a`, `f9e4d15`, `9766ed5` (feat/keep-match-oscar, 10/29): keep-match에 INT2 OSCAR 지원 추가.
  INT4 KIVI run을 기준으로 토큰 수를 맞추고, 다른 KV 형식의 resume 행은 거부한다 (`docs/keep_match.md`).

## 4. 실험별 결과

### 4.1 효율 벤치 (`eff1028`, dev540, Qwen2-VL-7B)

3K, 기본 TaR 0.5. FP16/INT4/INT2는 11회, FullKV는 9회 측정의 평균 ± 표준편차다. fused 행은 b65b287에서 1회 측정했다.

| 지표 | FullKV | FP16 3K | INT4 KIVI 3K | INT2 OSCAR 3K |
| --- | ---: | ---: | ---: | ---: |
| 정확도 (%) | 59.44 | 59.63 | 62.04 | 58.89 |
| short / medium / long | 73.86 / 57.07 / 50.26 | 75.16 / 55.56 / 51.32 | 77.12 / 59.09 / 52.91 | 75.82 / 58.08 / 46.03 |
| KV (MB, 문항 평균) | 2084.8 | 223.8 | 211.9 | 191.2 |
| retained vision token / head | 38107 | 4077 | 9104 | 15131 |
| peak allocated (GiB, 가중치 15.45 포함) | 18.67 | 18.88 | 18.67 | 18.67 |
| prefill (s/문항) | 20.32 ± 0.29 | 16.15 ± 0.14 | 24.04 ± 0.48 | 22.54 ± 0.15 |
| 압축 오버헤드 (% of prefill) | 0 | 6.1 | 25.2 | 14.3 |
| decode (tok/s, torch) | 18.62 ± 0.30 | 26.82 ± 0.90 | 13.08 ± 0.57 | 10.04 ± 0.10 |
| decode (tok/s, fused) | – | – | 16.30 | 11.65 |
| GPU 에너지 (J/문항) | 7042 ± 210 | 5574 ± 61 | 7483 ± 129 | 7564 ± 101 |

- 에너지는 잡 전체(모델 로딩 포함)의 전력 합을 540으로 나눈 값이다.
- decode는 답이 2토큰이라 고정 오버헤드의 영향이 크다(`decode_gen_tokens_mean` = 2).
- fused 커널은 정확도가 torch 경로와 조금 다르다: INT4 3K 61.11 (torch 62.04), INT2 3K 58.52 (58.89),
  INT2 12K 59.26 (60.00), INT4 12K 61.30 (같음).

12K (1회):

| 지표 | FP16 12K | INT4 12K | INT2 12K |
| --- | ---: | ---: | ---: |
| 정확도 (%) | 61.30 | 61.30 | 60.00 |
| KV (MB) | 764.8 | 721.6 | 697.6 |
| retained vision token / head | 13969 | 26105 | 38107 (= FullKV, 축출 없음) |
| prefill (s) | 14.79 | 20.12 | 19.67 |
| decode (tok/s, torch / fused) | 24.20 / – | 8.93 / 10.32 | 8.50 / 8.94 |
| GPU 에너지 (J/문항) | 5204 | 6776 | 6986 |

Qwen2.5-VL-7B (dev540): FullKV 63.70, FP16 3K 58.52, INT4 3K 61.85.
`eff1028_rep{1,2}_*_12k` run은 FP16 60.00, INT4 61.67, INT2 62.78이다.
**주의**: 이 Qwen2.5 "12K" run은 block 32 / compress 24 프레임으로 돌았다. Qwen2-VL 12K(92/68)와 설정이 다르니
예산 이름을 확인한 뒤에 써야 한다.

같은 토큰을 INT로 저장하는 비교 (`eff1028_eqtok_*_short30`, kept-kv-quant `e77b975`, short 영상 30개 90문항):

| | FullKV | IPV FP16 | 같은 토큰 INT4 | 같은 토큰 INT2 |
| --- | ---: | ---: | ---: | ---: |
| 정확도 (%) | 71.11 | 75.56 | 76.67 | 75.56 |
| KV (MB) | 1203.9 | 400.8 | 144.4 | 92.7 |

`eff1028_fullkv_short30_50092c4`는 이름과 달리 `compression_method=infinipot-v`로 돌았고, 결과가 IPV FP16과 같다.
진짜 FullKV는 `eff1028_fullkv_none_short30`이다.

### 4.2 선택 ablation (`abl_*`, dev540)

FP16의 uniform은 `compression_method=uniform`, INT의 uniform은 `--uniform_select`다.
"VaN만"은 `tar=off`, "TaR만"은 `van=off`다. "TaR만" 결과는 세 형식 모두 §4.3의 `tar_ratio` 1.0 run과 같다.

| 설정 | TaR+VaN (기본) | VaN만 | TaR만 | uniform |
| --- | ---: | ---: | ---: | ---: |
| FP16 3K | **59.63** | 57.78 | 57.78 | 56.30 |
| INT4 KIVI 3K | **62.04** | 60.19 | 60.00 | 57.41 |
| INT2 OSCAR 3K | 58.89 | 60.00 | 59.44 | **60.56** |
| INT4 KIVI 6K | **60.56** | 60.37 | 60.37 | 58.89 |

INT2 3K에서는 정책이 바뀌어도 INT 토큰 수가 13937로 같다. OSCAR는 토큰당 바이트가 고정이기 때문이다.
그래서 이 차이는 토큰 수가 아니라 어떤 토큰을 골랐는지에서 온다. INT2에서 조합이 단일 성분이나 uniform보다
낮은 이유는 아직 분석하지 않았다.

### 4.3 TaR:VaN 비율 스윕 (`hp1029`, `hp1101`, dev540)

총 예산은 고정하고 `--tar_ratio`만 바꿨다. 0.5 행은 `eff1028`(3K)과 `dev540_*_6k_pool_m`(6K) 결과를 썼다.

| tar_ratio | FP16 3K | INT4 3K | INT2 3K | INT4 6K |
| ---: | ---: | ---: | ---: | ---: |
| 0.0625 | | | | 60.37 |
| 0.125 | 59.26 | 60.93 | 59.63 | 60.37 |
| 0.1875 | | | | 60.37 |
| 0.25 | 59.44 | 61.11 | 58.89 | 59.81 |
| 0.375 | **59.81** | 60.93 | 59.44 | 60.00 |
| 0.4375 | | | | 60.37 |
| 0.5 | 59.63 | 62.04 | 58.89 | 60.56 |
| 0.5625 | | | | 60.74 |
| 0.625 | 59.07 | 61.67 | 59.63 | 60.74 |
| 0.6875 | | | | 60.56 |
| 0.75 | 58.70 | 61.48 | 58.89 | 60.56 |
| 0.8125 | | | | 60.56 |
| 0.85 | | | | 61.48 |
| 0.875 | 59.07 | **62.22** | **60.00** | **61.85** |
| 0.9 | | | | 61.48 |
| 0.9375 | | | | 61.30 |
| 1.0 | 57.78 | 60.00 | 59.44 | 60.37 |

- 3K에서 최고값과 0.5의 차이는 FP16 +0.18, INT4 +0.18, INT2 +1.11%p다(1~6문항).
- 6K INT4에서는 short 정확도가 모든 비율에서 74.51로 같다. short 영상은 6K INT4 예산 안에 다 들어가 선택이
  일어나지 않는 것으로 보인다 **(추정)**. 차이는 medium과 long에서만 난다.

full set 확인 (INT4 KIVI 6K pool):

| tar_ratio | Video-MME 2700 | short / medium / long | MLVU M-avg |
| ---: | ---: | --- | ---: |
| 0.5 | 63.41 (0923788) | 74.33 / 62.33 / 53.56 | 66.46 |
| 0.75 | 63.89 | 74.33 / 63.56 / 53.78 | |
| 0.875 | **64.81** | 74.33 / 64.67 / 55.44 | 66.36 |
| 0.9375 | 64.30 | 74.33 / 63.89 / 54.67 | |
| 1.0 | 63.37 | 74.33 / 61.22 / 54.56 | |
| FullKV | 63.41 (0923788) / 63.48 (50092c4) | 74.78 / 62.11 / 53.33 | 66.04 |

TaR 0.875는 dev540(full set 2700문항의 일부)에서 골랐으므로 full Video-MME 수치에는 선택 편향이 섞여 있다.
0.5 행만 commit이 다르다(0923788).

### 4.4 full Video-MME / MLVU 그리드에 6K 칸 추가 (Qwen2-VL-7B)

10/29~30에 6K 칸을 돌렸다. 3K/12K는 10/18~22 결과다. Video-MME 표 전체와 MLVU sb 열은 0923788(`kivi-layer-stats`)
결과이고, MLVU pool 열은 decode-tps(`50092c4`)의 `b9_*` run이다.

Video-MME 2700문항 (%):

| | 3K pool | 6K pool | 12K pool | 3K sb | 6K sb | 12K sb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 61.00 | 62.81 | 63.89 | 60.52 | 62.19 | 62.70 |
| INT4 KIVI | 63.04 | 63.41 | 63.96 | 61.89 | 62.59 | 63.15 |
| INT2 OSCAR | 62.15 | 62.41 | 63.15 | 61.30 | 62.37 | 63.15 |
| FullKV | 63.41 | | | | | |

6K KV 평균: FP16 452 MB, INT4 402 MB, INT2 375 MB, FullKV 2042 MB.

MLVU 2174문항 (M-avg, %):

| | 3K pool | 6K pool | 12K pool | 3K sb | 6K sb | 12K sb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 63.97 | 65.77 | 65.11 | 63.59 | 63.88 | 64.05 |
| INT4 KIVI | 65.70 | 66.46 | 66.94 | 63.52 | 64.17 | 66.03 |
| INT2 OSCAR | 64.41 | 66.44 | 66.19 | 63.14 | 65.03 | 66.19 |
| FullKV | 66.04 | | | | | |

MLVU 6K pool decode: FP16 27.5, INT4 11.0, INT2 8.0 tok/s.

Qwen2.5-VL-7B 6K: MLVU pool INT4 67.07, INT2 64.83, sb FP16 63.62이다. FP16 pool은 실행 중이다(§5).

### 4.5 EgoSchema 빈칸 (`gap1028`, 500문항, Qwen2-VL-7B 3K pool)

| | FullKV | FP16 | INT4 KIVI | INT2 OSCAR |
| --- | ---: | ---: | ---: | ---: |
| 정확도 (%) | 64.8 | 66.8 | **70.2** | 67.8 |
| KV (MB) | 1264.2 | 162.3 | 162.2 | 162.1 |
| INT token / head | 0 | 0 | 5715 | 12501 |
| decode (tok/s) | 15.6 | 20.9 | 12.1 | 8.7 |

제출 스크립트는 `/data/dlehddnjs245/tmp/gap1028/submit_gap.sh`다. 압축 세 방식의 KV 바이트가 같아서 equal-bytes 비교가 된다.

### 4.6 기타

- **tokpos 덤프** (116930, 10/28): Video-MME 5문항(`scripts/tokpos_questions.txt`)에 대해 FP16, INT4, INT2 3K pool로
  모든 layer의 retained token 위치를 덤프했다. 결과는 FP16 0/5, INT4 5/5, INT2 5/5다.
  보조 덤프는 `tokpos_aux_3k_0923788/*.npz`다. 분석과 그림은 아직 없다.
- **OSCAR 회전 재보정** (117021, 10/29): `InfiniPot-V/rotations/q2vl_mlvu_v8_t4096`. 기존 worktree 회전 파일과 md5가 같다(결정적).
  상대경로 실패(§4.7) 뒤 고정 위치를 마련한 것으로 보인다 **(추정)**.
- **full-set FullKV 기준**: `main_fullkv_videomme_full_50092c4` 63.48, `vmmefull_q2_fullkv_none_0923788` 63.41,
  `main_fullkv_mlvu_dev_50092c4` 66.04.

### 4.7 실패와 문제

| 잡 | 증상 | 원인 | 조치 |
| --- | --- | --- | --- |
| 116921-3 `abl_int2_oscar_3k_*` (10/28 22:21) | 14초 만에 FAILED | `--oscar_rotation_dir`가 상대경로 `mlvu_v8_t4096`이라 파일을 못 찾음 | 117022-4로 재제출, 10/29 05:14 완료 |
| 116934 `ipv-qual-multiturn` (10/28 21:59) | Slurm COMPLETED, 5개 조건 모두 FAILED | FullKV/FP16/INT4: `AttributeError: 'OfflineVideoEval' object has no attribute 'last_generated_ids'`. SnapKV: FP16 결과 파일이 없음. INT2: 위와 같은 상대경로 회전 문제 | **재실행 안 함**. `tmp/qual_multiturn/qual_multiturn_results.md`는 모든 칸이 "(결과 없음)"이고 Figure A1 PNG에도 답이 없다 |
| 117025 `ipv-dev-int2_oscar_3k_km115749` (10/29 02:13) | 1초 만에 FAILED (exit 0:53) | 로그가 없다. keep-match-oscar worktree에 `.venv`가 없다는 점만 확인했다 | **재실행 안 함**. 기준 행은 `tmp/gap1028/ref_115749_partial.jsonl`에 준비되어 있다 |
| tokpos, rep12k 제출 | `QOSMaxSubmitJobPerUserLimit` | 제출 한도 초과 | 60초마다 재시도하는 루프로 제출됨 |

## 5. 현재 상태 (11-02 16:50)

실행 중인 GPU는 13장이다. 대기 중인 잡은 `QOSMaxGRESPerUser` 사유로 기다린다.

| 잡 | run | 진행 | 비고 |
| --- | --- | --- | --- |
| 117309 | `abl_fp16_6k_evict_pool_50092c4` | 527/540 | **중복**: 제출 인자가 `dev540_fp16_6k_pool_50092c4_m`(117290)과 같고, 공통 538문항의 예측과 kv_bytes가 100% 같다 |
| 117321 | `abl_int4_kivi_g64_6k_both_pool_50092c4` | 417/540 | **중복**: `dev540_int4_kivi_g64_6k_pool_50092c4_m`(117293)과 공통 425문항이 100% 같다 |
| 117219_[0-3] | Qwen2.5 `vmmefull_q2_fp16_6k_pool_0923788_s` | 2224/2700 | Qwen2.5 Video-MME FP16 6K pool |
| 117189_[0-1] (+[2-3] 대기) | Qwen2.5 `vmmefull_q2_fp16_6k_pool_0923788` | 838/2700 | **중복**: 117219와 명령이 같고, 공통 838문항이 100% 같다 |
| 117230_[0-3] | Qwen2.5 `vmmefull_fp16_6k_sb_0923788` | 2209/2700 | Qwen2.5 Video-MME FP16 6K sb |
| 117262_3 | Qwen2.5 `b9_q2_mlvu_fp16_6k_tps_50092c4` | 2068/2174 (shard 3) | Qwen2.5 MLVU FP16 6K pool |
| 116924, 116925, 116933 (대기) | `dev_{fp16,int4_kivi_g64,int2_oscar}_6k_pool_50092c4` | – | 10/28 제출. `dev540_*_6k_pool_50092c4_m`과 같은 인자라 같은 결과의 반복으로 보인다 **(추정)** |

이름에 `q2`(Qwen2-VL)가 들어간 run 셋(`vmmefull_q2_fp16_6k_pool_0923788[_s]`, `b9_q2_mlvu_fp16_6k_tps_50092c4`)과
`p2_mlvu_fp16_6k_sb_0923788`이 Qwen2.5-VL 디렉터리에 Qwen2.5 모델로 돌고 있다(로그 헤더의 `MODEL_PATH`로 확인).
Qwen2-VL용 같은 설정은 `_m` 접미사로 따로 완료되어 있다. 처음에 의도한 모델과 다르게 실행된 것으로 보인다 **(추정)**.
결과는 Qwen2.5 6K 칸으로 쓸 수 있지만, 이름만 보고 Qwen2-VL 결과로 읽으면 안 된다.

## 6. 남은 일

1. 중복 잡(117309, 117321, 117189, 대기 중인 116924/5/33) 정리 여부 결정. 정리하면 실행 중인 GPU 4장이 비고,
   대기 중인 GPU 1장짜리 잡 5개(117189_[2-3], 116924/5/33)가 자리를 차지하지 않는다.
2. qual-multiturn 수정 후 재실행: `last_generated_ids` 속성 문제와 INT2 회전 절대경로.
3. keep-match INT2 OSCAR(기준 job 115749) 재제출: worktree 실행 환경(`PYTHON_BIN`)부터 확인.
4. INT2에서 TaR+VaN 조합이 uniform보다 낮은 원인 분석: tokpos 덤프와 함께 본다.
5. TaR 0.875 결정 근거 정리: dev와 test를 나눈 검증, 또는 MLVU처럼 효과가 없는 데이터셋이 있다는 점까지 보고.
6. Qwen2.5 "12K" 효율 run의 예산 설정(block 32/24)이 의도한 것인지 확인.
7. Qwen2.5 6K FP16 결과가 끝나면 §4.4 표에 Qwen2.5 행을 채운다.

## 7. 직전 맥락 (10-21 ~ 10-24)

- 10/21 `feat/decode-tps@50092c4`: 문항별 decode 속도 필드와 efficiency 요약. 이번 기간 실험 대부분이 이 commit을 쓴다.
- 10/22 `feat/keep-match`: pooled INT4 KIVI의 layer별 최종 토큰 수를 기준 run에 맞추는 기능. `feat/van-granularity`: VaN 선택 단위(token/frame/segment).
- 10/23 `feat/fixed-keep`: FP16 run이 남긴 토큰 집합을 그대로 재생하고 INT로 저장한다. KSC 2026 원고와 그림 패키지
  (`InfiniPot-V/docs/manuscript/ksc2026_*_20261023`).
- 10/24 fixed-keep dev540 3K 결과: FP16 기준 59.63, 같은 토큰 INT4 60.00 / INT2 60.37, 자체 선택 INT4 62.04 / INT2 58.89.
  같은 토큰을 INT로 저장하면 FP16과 비슷하다. INT4의 이득은 더 많은 토큰을 고르는 데서 온다.

## 8. 기록 위치

| 내용 | 경로 |
| --- | --- |
| 잡 이력 | `sacct -u $USER -X -S 2026-10-28` |
| 효율, ablation, 스윕 결과 | `InfiniPot-V-wt/decode-tps/results/ovu/{Qwen2-VL-7B-Instruct,Qwen2.5-VL-7B-Instruct}/` |
| full-set 3K/6K/12K 그리드 | `InfiniPot-V-wt/kivi-layer-stats/results/ovu/*/` |
| fused, eqtok | `InfiniPot-V-wt/{fused-eqb-fix,fused-decode-tps,kept-kv-quant}/results/ovu/Qwen2-VL-7B-Instruct/eff1028*` |
| 전력 로그, 래퍼 Slurm 로그 | `/data/dlehddnjs245/tmp/eff1028/{power,slurm}-<job>.*` |
| 제출 스크립트 | `/data/dlehddnjs245/tmp/{hpsweep1029/submit.sh,rep12k/loop.sh,gap1028/submit_gap.sh}`, `tmp/hold6k.log` |
| tokpos 덤프 | `InfiniPot-V-wt/tokpos-dump/results/ovu/Qwen2-VL-7B-Instruct/tokpos_*` |
| qual-multiturn | `/data/dlehddnjs245/tmp/qual_multiturn/` |
| OSCAR 회전 | `InfiniPot-V/rotations/q2vl_mlvu_v8_t4096/` |
