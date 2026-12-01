# 최종 제출 안내 — 2026-12-01 마감

- **보고서:** `final-report.md` (교수님 양식 1~9절, 프로젝트 마감 12월 1일)
- **대표 시연:** `assets/final/demo_30s.mp4` (H.264, 750프레임)
- **수치 근거:** `results/final/` (모델 비교, 오류 이벤트, 학습 갱신 검사, 원본 3개 전체 처리 기록)
- **실행 코드:** `football_final/`, 테스트 22개 통과
- **최종 기본 모델:** 사전학습 YOLO11s. 파인튜닝 후보는 실제 학습했지만 성능 악화로 채택하지 않았다.

## 실행

검증 환경은 Linux/Python 3.12/CPU, `uv`와 FFmpeg가 있는 환경이다.

```bash
bash scripts/setup_final.sh
source .venv/bin/activate
export XDG_CACHE_HOME=/workspace/.cache
export YOLO_CONFIG_DIR=/workspace/.config/ultralytics
export MPLCONFIGDIR=/workspace/.cache/matplotlib
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
python -m football_final analyze-video --video local/acquisition/08fd33_0.mp4 --output local/my-analysis
python scripts/verify_final_submission.py
```

압축파일에는 현재 코드·보고서·이미지·비교 CSV, pretrained YOLO11s, 채택하지 않은 파인튜닝 가중치, 파일럿 프레임/라벨, 대표 원본 `08fd33_0.mp4`를 넣었다. 나머지 원본 2개는 `python scripts/acquire_football.py`, 비교 모델 YOLOv8s는 `python scripts/download_weights.py`로 다운로드한다. 전체 실행에서 생성한 대용량 중간 이미지와 가상환경은 제외했다.

`local/` 파일은 Git에서 제외되어 있으므로 GitHub에 코드만 올리면 모델/원본은 함께 올라가지 않는다. 압축파일에는 필요한 local 파일을 별도로 포함했다. 현재 작업 파일이 GitHub에 push되었다는 뜻은 아니다.

평가 라벨은 모델 보조·AI 시각 검수 파일럿이며, 공식 GT나 사람의 독립 검수가 아니다. 30초 원본 3개 전체 실행은 기능 검증이고 정확도 표는 10프레임·0.4초만의 탐색 결과다. 성능 목표 미달성과 화면 좌표 히트맵의 한계를 보고서에 명시했다.
