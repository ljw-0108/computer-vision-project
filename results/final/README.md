# 최종보고서의 수치 근거

최종보고서 작성일 2026-11-30, 프로젝트 마감 2026-12-01. 아래 10프레임 탐색 비교는 11월 25일 수행 기록을 보존한 것이다. 전체 3개 영상 실행은 별도의 `full_video_validation.json`으로 기록하며 정답 기반 정확도와 혼동하지 않는다.

- `comparison.csv/.json`: 같은 10프레임·200개 선수 관측에서의 모델 비교.
- `run_0`: YOLO11s 기준선, `run_1`: YOLOv8s, `run_2`: YOLO11s + 영역 필터, `run_3`: 실제 갱신 파인튜닝, `run_4`: 파인튜닝 + 필터.
- 각 run의 `detections.csv`, `tracks.csv`, `metrics.json`, `frames.csv`, `events.json`, `associations.csv`와 `run.json`으로 입력·설정·예측·정답 대응을 확인한다.
- `training_history.csv`, `training_plan.json`, `training_audit.json`, `training_completed.json`: 실제 파인튜닝과 가중치 갱신 증거. 성능 악화 모델을 채택했다는 뜻은 아니다.
- 라벨과 수정 기록은 `experiments/manual-pilot/`, 대표 이미지는 `assets/final/`, 원본·모델·전체 출력은 현재 환경의 `local/`에 있다.

평가 라벨은 모델 보조·AI 시각 검수 파일럿 라벨로, 공식 GT나 독립 사람 검수가 아니다. 예측 ID 수·관측 시간·내부 공백은 IDSW나 정확도가 아니다. 상세 정의와 한계는 `final-report.md`를 따른다.
