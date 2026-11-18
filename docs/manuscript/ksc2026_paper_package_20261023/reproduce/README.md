# 그림·표 재생성

Python 3, Matplotlib, Pillow가 필요하다. 묶음의 루트에서 아래를 실행한다.

```bash
python3 reproduce/render_assets.py
```

`data/summary.json`과 `figures/F1_overview.png`를 입력으로 분석 그림 3개와 표 6개의 개별 파일을 재생성한다. 그래프 텍스트는 SVG에서 편집할 수 있다. LaTeX 표에는 `booktabs` 패키지가 필요하다.

이 코드는 집계값에서 도표를 다시 그린다. 모델 추론·원시 결과 집계·Word/PDF 원고 조판을 실행하지 않는다. 원시 실행 파일의 위치·해시·설정은 `data/source_manifest.json`, 문항 대응과 집계 기준은 상위 README에 있다. 원시 질문과 정답은 배포 묶음에서 제외했다.
