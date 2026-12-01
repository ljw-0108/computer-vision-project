# 보고서 그림 소스

| 그림 | 소스 | 렌더 결과 |
|---|---|---|
| Figure 1 (대표 이미지, CVPR teaser 형식) | `teaser.tex` + `make_figure_assets.py` | `../figure1_teaser.png`, `../figure1_teaser.pdf` |
| Figure 2 (시스템 구조, TikZ) | `architecture.tex` + `make_figure_assets.py` | `../architecture_tikz.png`, `../architecture_tikz.pdf` |

```bash
python assets/final/figures/make_figure_assets.py     # 저장소 루트, 프로젝트 환경(OpenCV)에서 실행: 크롭·격자·필터 그림 생성
cd assets/final/figures
pdflatex teaser.tex && pdflatex architecture.tex       # TeX Live: tikz, pgfplots, standalone, helvet, pifont, booktabs
pdftoppm -png -r 300 -singlefile teaser.pdf ../figure1_teaser
pdftoppm -png -r 300 -singlefile architecture.pdf ../architecture_tikz
```

- Figure 1의 (d) 격자는 `results/final/run_*/associations.csv`에서 자동 생성한다(`grid_data.tex`). (b)(c) 아래 FN·FP·recall과 격자 아래 FP는 `comparison.csv` 값을 옮겨 적었다.
- Figure 2의 영역 필터 그림은 `football_final.detector.pitch_keep`를 frame 0에 실행한 결과이며, 스크립트가 저장된 `run_4` 결과와의 일치 개수를 출력한다(현재 129/129). 트랙 점은 `run_0/tracks.csv`, 갱신 막대(0/0/18)는 `experiments/manual-pilot/training_runs.json` 값이다.
- Figure 2의 각 상자는 `football_final/`의 `data.prepare`·`export_yolo`, `detector.Detector`·`pitch_keep`, `experiment.run`(BYTETracker)·`train`(갱신 검사), `evaluate.evaluate`·`compare`, `workflow.analyze_video`에 대응한다.
