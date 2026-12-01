# 보고서 그림 소스

| 그림 | 소스 | 렌더 결과 |
|---|---|---|
| Figure 1 (대표 이미지, CVPR teaser 형식) | `teaser.tex` + `make_teaser_crops.py` | `../figure1_teaser.png`, `../figure1_teaser.pdf` |
| Figure 2 (시스템 구조, TikZ) | `architecture.tex` | `../architecture_tikz.png`, `../architecture_tikz.pdf` |

```bash
python assets/final/figures/make_teaser_crops.py      # 저장소 루트에서 실행, p_*.jpg 생성
cd assets/final/figures
pdflatex teaser.tex && pdflatex architecture.tex       # TeX Live: tikz, pgfplots, standalone, helvet 필요
pdftoppm -png -r 300 -singlefile teaser.pdf ../figure1_teaser
pdftoppm -png -r 300 -singlefile architecture.pdf ../architecture_tikz
```

- Figure 1의 막대 수치는 `results/final/comparison.csv`의 탐지 FN/FP를 손으로 옮겨 적은 값이다(23/134/23/185/185, 52/51/52/1,178/635).
- Figure 2의 각 상자는 `football_final/`의 `data.prepare`·`export_yolo`, `detector.Detector`·`pitch_keep`, `experiment.run`(BYTETracker)·`train`(갱신 검사), `evaluate.evaluate`·`compare`, `workflow.analyze_video`에 대응한다.
