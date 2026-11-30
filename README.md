# computer-vision-project

축구 경기 영상의 **선수 탐지 누락과 추적 ID 변경을 줄이기 위한 탐지 모듈 개선·파인튜닝 비교**를 진행하는 컴퓨터비전 수업 개인 프로젝트입니다. 이동 경로와 히트맵은 화면 좌표 기반 보조 자료입니다.

- [실제 파인튜닝 결과·한계](docs/FINETUNING_PILOT.md)
- [현재 구현·데이터 점검](docs/REPOSITORY_AUDIT.md)
- [11월 30일 마감 기준 실험 계획과 평가 규칙](docs/EXPERIMENT_PLAN.md)
- [최종 실험 실행 방법](football_final/README.md)
- [실행 검증 결과와 남은 작업](docs/VALIDATION.md)
- [그래프 축·단위·색상과 해석](docs/GRAPH_GUIDE.md)
- [기존 중간 구현](football_midterm/README.md)

원본 영상 3개를 확보해 AI 시각 검수 파일럿 라벨(학습 6장·검증 2장·평가 10프레임)로 실제 파인튜닝했습니다. 이 소규모 실험에서는 성능이 악화되어 개선 모델로 채택하지 않습니다. 공식 벤치마크 정답이나 독립적인 사람 검수는 아직 확보하지 못했습니다. 카메라 이동이 포함된 화면 좌표 히트맵은 실제 경기장 활동 영역이 아닙니다.

## 최종 제출판 — 2026-11-30 마감

[교수님 양식에 맞춘 최종보고서](final-report.md) · [실제 수치와 오류 근거](results/final/README.md)

```bash
bash scripts/setup_final.sh
source .venv/bin/activate
python scripts/download_weights.py
python scripts/acquire_football.py
python -m football_final analyze-video --video local/acquisition/08fd33_0.mp4 --output local/my-analysis
```

출력은 추적 영상, 위치 CSV, ID 통계, 화면 좌표 경로·히트맵이다. 파인튜닝은 실제 수행했으나 성능이 악화되어 기본 실행 모델은 사전학습 YOLO11s다. 실행 기능 완료와 성능 목표 미달성을 구분한다.
