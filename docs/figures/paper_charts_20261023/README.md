# InfiniPot-V 논문용 차트 10개

원본: [capstone-1015_2026-10-16](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit), 2026-10-23 조회.

슬라이드의 네이티브 표에서 수치를 추출해 다시 그렸습니다. 원본 슬라이드는 수정하지 않았습니다.

[Google Slides 갤러리](https://docs.google.com/presentation/d/192WeYwUBE80158VYO8CDfvZx27JOVJ5PYTcAZPJSAf0/edit?usp=drivesdk)에서 10장을 확인할 수 있습니다.

- `01_…`–`10_…`: 각각 벡터 PDF, 편집 가능한 텍스트를 포함한 SVG, 600 dpi PNG.
- `all_charts.pdf`: 10페이지 모음. 논문 삽입에는 개별 PDF 권장.
- `overview.png`: 전체 미리보기.
- `paper_charts.pptx`: 차트 10장 보기용 갤러리. 차트는 고해상도 이미지; 그래프 요소 편집은 SVG/재생성 코드 사용.
- `captions.tex`: 간결한 영문 캡션과 LaTeX 삽입 예시.
- `data/`: 차트별 CSV, 원본 표 JSON, 검증 기록.
- `REFERENCES.md`: 참고 논문과 적용한 시각화 방식.

차트 안에는 축·범례·핵심 수치만 넣었습니다. 실험 조건과 출처는 아래에 분리했습니다. 본문용 추천: 1, 3, 6, 7, 9. 나머지는 보조 분석으로 활용할 수 있습니다.

## 데이터 검토 사항

1. 전체 Video-MME(n=2,700), dev(n=540), 보존 분석(n=120)을 합쳐 평균내지 않았습니다. 메모리 MB와 GPU GiB도 구분했습니다.
2. 슬라이드 8의 FP16 3K Avg 61.0은 세부값 및 슬라이드 9/10의 60.5와 충돌합니다. 그림 1은 슬라이드 10을 사용했습니다.
3. 슬라이드 11의 설명 중 ‘약 6%/15% 메모리 절감’은 같은 페이지 표와 맞지 않습니다. 표의 수치만 사용했습니다. 이 페이지의 12K INT4 60.2와 슬라이드 20/23의 60.37도 서로 다른 보고값으로 유지했습니다.
4. 슬라이드 18/19의 ablation 출처는 부록의 ‘자체 ablation 생략’ 메모와 충돌합니다. 그림 6은 설정이 명시된 슬라이드 20만 사용했습니다.
5. MLVU 점수는 task mean입니다. 문항 평균이나 세 그룹의 단순 평균과 다릅니다. 그림 7/8은 슬라이드 16/17의 3K/12K 자료만 연결했습니다. calibration 영상을 포함한 값이며, 제외 결과와 섞지 않았습니다.
6. fused kernel은 질문당 decode 지연시간 기준 1.05–1.27배입니다. 레이어 microbenchmark 14–40배를 end-to-end 속도 향상으로 쓰지 않았습니다. 답변 일치율은 98.0–99.3%이며 모든 답이 같지는 않습니다.
7. 반복실험 분산/원시 paired 결과가 해당 표에 없어 error bar를 만들지 않았습니다. 표에서 반올림된 값으로 계산한 차이는 원시 결과의 차이와 조금 다를 수 있습니다. ‘비유의’는 ‘동등함’을 의미하지 않습니다.
8. 실제 기록된 점만 표시했습니다. 선은 같은 방법의 보고된 두 예산 점을 연결하는 시각적 안내입니다. 추가 실험이나 성능 향상을 주장하지 않습니다.

## 차트 및 캡션

### 01. Precision vs. budget

![Precision vs. budget](01_precision_budget.png)

**Caption.** Video-MME accuracy at equal nominal KV-byte budgets (Qwen2-VL-7B, n=2,700; no pooling).

**Source.** [slide 10](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1995907786_0)

**Notes.** Historical INT4/INT2 rows use the default min-max quantizer; INT2+OSCAR is a separate method. Use slide 10 rather than slide 8, whose FP16 3K average conflicts with its duration rows. The 6K INT4–FP16 difference is not significant in the supplied appendix (Holm p=.366); 3K Holm p=.007.

### 02. Cross-benchmark gains

![Cross-benchmark gains](02_cross_benchmark.png)

**Caption.** INT4 accuracy change relative to FP16 within each reported model, benchmark and budget; differences are computed from the displayed table values.

**Source.** [slide 9](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.ha163961094d52d2_1_40)

**Notes.** Qwen2/Qwen2.5 denote the 7B VL models. VMME denotes Video-MME. Rows represent distinct runs and are not pooled. Exact run/sample identifiers for every MLVU row are not unambiguously linked in the deck; this chart is descriptive. No invented error bars.

### 03. Model-dependent budget effects

![Model-dependent budget effects](03_model_budget.png)

**Caption.** Equal-budget accuracy for two 7B models on the Video-MME development subset (n=540; no pooling). Each panel is a separate experiment.

**Source.** [slide 11](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1773275084_0), [slide 12](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1710333361_0)

**Notes.** Slide 11 table is authoritative for the left panel. Its narrative contains stale memory/accuracy claims. Slide 20/23 report a different INT4 12K run (60.37); it is not substituted for slide 11 (60.2). INT4=KIVI; INT2=OSCAR.

### 04. Token retention

![Token retention](04_token_retention.png)

**Caption.** Retained-token capacity and recall of FP16-selected tokens at equal KV-byte budgets (Qwen2-VL-7B, Video-MME subset).

**Source.** [slide 30](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.slide_k7qykoue7vtg24i8)

**Notes.** Token/overlap statistics cover compressed questions only: 120/120 at 3K, 92/120 at 12K. Overlap averages layers 0/14/27 and four KV heads. Capacity is the ratio of reported mean token counts. Recall denominator is the FP16-kept set. INT4=KIVI g64, INT2=OSCAR; larger capacity is not itself evidence of greater accuracy.

### 05. Pooling ablation

![Pooling ablation](05_pooling.png)

**Caption.** Pooling ablation with INT4 KV storage on Qwen2-VL-7B. Full Video-MME (3K/6K) and the development subset (12K) are shown separately.

**Source.** [slide 14](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1881608830_0)

**Notes.** The 3K/6K results use the kept-token INT4 path; the 12K result uses the equal-memory development setting. No cross-panel budget trend is implied.

### 06. Selection ablation

![Selection ablation](06_selection_ablation.png)

**Caption.** INT4 selection ablation relative to FP16 TaR+VaN at the same KV-byte budget (Qwen2-VL-7B, Video-MME dev, n=540; pooling off).

**Source.** [slide 20](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1430009920_0)

**Notes.** INT4=KIVI g64. Budget targets: 3K=159 MB, 12K=634 MB. TaR alone is the highest-average INT4 selection in this cohort; the contrary generalization on earlier slides is not imported.

### 07. MLVU memory–accuracy trade-off

![MLVU memory–accuracy trade-off](07_mlvu_tradeoff.png)

**Caption.** MLVU task-mean accuracy versus KV storage, with changes by task group relative to FP16 (Qwen2-VL-7B, n=2,174; no pooling).

**Source.** [slide 16](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.ha163961094d52d2_1_93), [slide 17](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1163197423_0)

**Notes.** 2b+O denotes INT2+OSCAR; 4b denotes INT4. Avg is the mean of seven task accuracies, not the unweighted mean of the three groups. Includes calibration-video questions; slide 17 separately reports calibration-excluded results. Memory units are decimal MB, not MiB. Figures use reported rounded scores.

### 08. Capacity and execution cost

![Capacity and execution cost](08_efficiency.png)

**Caption.** Retained-token capacity, per-sample latency and peak allocated GPU memory on MLVU (Qwen2-VL-7B, n=2,174). Ratios use FP16 at the same budget.

**Source.** [slide 17](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1163197423_0)

**Notes.** Latency is per sample, not per generated token. KV storage and total peak GPU allocation are different quantities. INT4/INT2+OSCAR have larger token capacity but higher latency in these reported runs. Values are means, with no supplied timing variance.

### 09. Fused-kernel trade-off

![Fused-kernel trade-off](09_fused_kernel.png)

**Caption.** Fused versus PyTorch dequantization/attention paths on Video-MME dev (Qwen2-VL-7B, n=540). Speedup uses mean decode latency per question.

**Source.** [slide 24](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API1048016832_0), [slide 25](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.SLIDES_API2142872112_0)

**Notes.** INT4=KIVI; INT2=OSCAR. 2b+O denotes INT2+OSCAR. Answer agreement ranges from 529/540 to 536/540; accuracy agreement does not mean identical answers. These 1.05–1.27× question-level speedups are distinct from the 14–40× layer microbenchmark on slide 35. No statistical equivalence is claimed.

### 10. Attention divergence and answer flips

![Attention divergence and answer flips](10_kl_answer_flips.png)

**Caption.** Last-prompt-token attention KL and paired answer flips under fixed token selection (Qwen2-VL-7B, Video-MME, n=2,700; 6K tokens).

**Source.** [slide 33](https://docs.google.com/presentation/d/1FSQI6zu68fT6__Yb3It4TtQ6f-oNf3-sGtNMtLG8Z_k/edit#slide=id.ha163961094d52d2_1_11)

**Notes.** KL is KL(FP16 || quantized), averaged over layers and query heads at the last prompt token. INT4 is explicitly interim min-max. These are aggregate values; the chart does not estimate a correlation or claim that KL predicts individual answer flips. FP16/INT4/INT2 accuracies are 62.19/62.15/62.52%.

## 재생성

Python 3, Matplotlib, NumPy, Pillow가 필요합니다. 압축을 푼 폴더에서 `python3 render.py`를 실행하면 포함된 `data/source_tables.json`만으로 10개 차트를 다시 생성합니다. 새 데이터로 교체할 때는 표별 출처와 평가 표본을 유지해야 합니다.
