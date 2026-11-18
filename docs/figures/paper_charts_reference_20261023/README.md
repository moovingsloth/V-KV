# 본문용 3장 + 보조 차트 10개

첨부 예시를 따라 큰 검은 테두리 마커, 파스텔 색상, 가는 선, 내부 범례, 굵은 하단 패널 제목으로 다시 그렸습니다. 핵심 비교를 본문용 3장으로 묶었습니다.

## 본문에 우선 사용할 차트

|그림|논문에서 답할 질문|내용|
|---|---|---|
|[M1](main_figures/M1_memory_accuracy.pdf)|메모리를 아껴도 정확도를 유지하는가?|Video-MME/MLVU의 실제 KV 메모리와 정확도. 3K/12K를 같은 방법 안에서 연결.|
|[M2](main_figures/M2_retention_precision.pdf)|더 많은 저비트 토큰은 언제 유리한가?|같은 토큰 수 vs 같은 바이트. 모델 2종 × 예산 2종을 한 그림에서 비교.|
|[M3](main_figures/M3_systems_cost.pdf)|보존 토큰 증가가 실제 시스템 이득으로 이어지는가?|토큰 수 대비 GPU peak/실행 시간, fused kernel 속도–정확도 trade-off.|

**M2를 핵심 분석 그림으로 권장합니다.** Qwen2.5-VL의 3K에서는 같은 바이트로 토큰을 늘린 결과가 유리하지만, 12K에서는 반대입니다. 데이터가 지지하는 주장은 ‘조건에 따라 유효한 보존량–정밀도 선택이 달라진다’입니다. 단순히 ‘토큰이 많으면 항상 좋다’고 일반화하면 안 됩니다.

M1의 ‘71% less KV’는 233.1 MB의 INT4 3K와 801.9 MB의 FP16 12K가 표에서 같은 59.6%를 보이는 비교입니다. 반올림된 정확도의 일치이며 통계적 동등성 검정 결과는 아닙니다. M3의 peak GPU 감소는 3% 미만, runtime 증가는 약 42–43%이고, fused decode speedup은 질문당 1.05–1.27배입니다.

## 파일

- `main_figures/main_figures.pdf`: 본문용 3장 모음.
- `main_figures/M1_…`–`M3_…`: 개별 PDF/SVG/600 dpi PNG.
- 루트의 `01_…`–`10_…`, `all_charts.pdf`: 참고 스타일로 바꾼 보조 차트 10개.
- `paper_charts.pptx`: 본문 3장 다음 보조 10장을 배치한 갤러리. 이미지 기반 미리보기이므로 그림 요소 편집은 SVG/재생성 코드 사용.
- `captions_main.tex`: 본문 그림 삽입용 짧은 캡션.
- `data/`, `main_figures/data/`: 원본 수치와 파생량, 출처, 검증 기록.
- `data/original_evidence_notes.md`: 첫 버전에서 확인한 원본 수치 충돌과 실험 조건.

## 데이터의 범위

- 출처는 [제공한 슬라이드](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit)의 표와 텍스트입니다. 원본 자료를 수정하지 않았습니다.
- 본문 M2는 슬라이드 31의 같은 토큰 수 결과와 11/12의 같은 바이트 결과를 비교합니다. 4개 조건 모두 FP16의 표시 정확도는 일치합니다. 다만 동일 commit/paired 실행까지 확인된 자료가 아니므로 토큰 수만의 인과효과로 단정할 수 없습니다.
- Video-MME full/dev, MLVU, token-retention subset을 합쳐 평균내지 않았습니다. 서로 다른 표본을 한 그림에 배치할 때도 패널과 캡션으로 구분합니다.
- MLVU는 task mean이며, calibration 영상 제외 점수와 섞지 않았습니다. KV MB와 peak GPU GiB도 구분했습니다.
- 보조 차트 7의 하단은 같은 MLVU 실행의 token count와 KV memory를 연결했습니다. 기존 task-group 점수는 CSV에 보존했습니다. 보조 차트 9는 지연시간을 직접 표시하며 accuracy/answer agreement는 CSV에 보존했습니다.
- 측정값이 없는 Full KV 메모리 별표, 인위적인 중간 예산 점, 오차 막대, smoothing, 유의성 표시는 추가하지 않았습니다. 선은 보고된 점을 연결하는 시각적 안내입니다.
- 색의 밝기는 예산을 나타냅니다(밝음 3K, 어두움 12K). 방법의 색/마커는 FP16 원, INT4 다이아몬드, INT2+OSCAR 사각형입니다. 흰 마커는 M2의 same-token 조건, 보조 그림 9의 PyTorch 경로를 나타냅니다.

## 논문 증거를 더 강화할 추가 실험 — 미수행

1. 동일 commit·quantizer·표본으로 1.5K/3K/6K/9K/12K 예산을 sweep하면 M1의 성능–메모리 곡선을 촘촘히 검증할 수 있습니다.
2. 동일 retained indices를 고정한 precision 실험과 실제 token capacity를 늘린 실험을 paired 평가하면 M2를 더 강한 근거로 만들 수 있습니다.
3. 반복 latency 측정 및 원시 문항별 bootstrap/McNemar 검정을 추가하면 M1–M3에 불확실성을 정량화할 수 있습니다.

## 재생성

Python 3, NumPy, Matplotlib, Pillow 환경에서 `python3 render.py`, `python3 main_figures/render_main.py`를 실행합니다. 포함된 CSV/JSON만 사용하며 모델 추론은 실행하지 않습니다.

## 본문 그림 캡션 및 출처

### Memory–accuracy trade-off

Memory–accuracy trade-offs of FP16, INT4 (KIVI), and INT2+OSCAR for Qwen2-VL-7B without pooling. Light/dark markers denote 3K/12K budgets. Each panel uses a separate evaluation cohort.

[Slide 11](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1773275084_0), [Slide 16](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.ha163961094d52d2_1_93), [Slide 17](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1163197423_0)

The 71% callout compares INT4 3K (233.1 MB, 59.6%) with FP16 12K (801.9 MB, 59.6%) in slide 11; equal rounded scores do not establish statistical equivalence. MLVU +2.1 pp compares INT2+OSCAR 12K (66.2%) with FP16 12K (64.1%). MLVU scores are task means including calibration-video questions. Missing Full KV memory is not fabricated. Lines only connect the two reported budgets, not an interpolated measurement sweep.

### Retention–precision trade-off

Accuracy changes relative to FP16 when quantizing a fixed retained-token count (open markers) or using the same nominal KV-byte budget to retain more tokens (filled markers). Qwen2-VL-7B and Qwen2.5-VL-7B, Video-MME dev, n=540. INT4=KIVI; INT2=OSCAR.

[Slide 11](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1773275084_0), [Slide 12](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1710333361_0), [Slide 31](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API402478769_0)

Slide 31 text columns were reconstructed by line index, including overlaid bold values. FP16 displayed baselines match slides 11/12 in all four cells. Same-token INT4 storage is 0.38–0.39× FP16; INT2 is 0.23–0.27×. Comparisons are descriptive across reported runs, without raw paired outputs or a verified common commit. They do not identify a pure causal effect of token count. Deltas use the displayed rounded scores, so Qwen2.5 12K INT4 is −1.6 pp, not the stale −1.7 prose value.

### From capacity to system efficiency

Capacity, peak allocated GPU memory and runtime on MLVU (a–b; n=2,174), and decode speedup versus accuracy change for fused kernels on Video-MME dev (c; n=540). All models are Qwen2-VL-7B. Ratios in (a–b) use FP16 at the same budget; light/dark markers denote 3K/12K.

[Slide 17](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1163197423_0), [Slide 24](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1048016832_0), [Slide 25](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API2142872112_0)

Different cohorts are shown in separate panels, never pooled. Maximum token ratio is 4.52×; maximum observed peak-allocation reduction is 2.84%. Per-sample runtime increases by 42–43%. Kernel speedups are 1.05–1.27× per question, not the 14–40× layer microbenchmark. Panel c changes range −0.7 to +0.6 pp, with no claim of statistical equivalence. Timing variances are unavailable.


[Google Slides 갤러리](https://docs.google.com/presentation/d/1K-gINGhGZx5MA5jQg7netEizzmYiS-db_b7OsxxgMsk/edit?usp=drivesdk)
