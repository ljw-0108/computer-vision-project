# 실제 영상 파인튜닝 파일럿

이 폴더의 JSON/CSV는 2026-11-25 실제 수행한 작은 파일럿의 검토용 기록이다. [해석과 전체 결과](../../docs/FINETUNING_PILOT.md)를 먼저 읽는다. **학습했지만 정확도 개선에는 실패했다.**

- `annotations.json`: 원본 프레임과 시각적으로 대조·수정한 모델 보조 라벨. 검수자는 Codex이며 독립 사람 검수나 공개 벤치마크 GT가 아니다. train/val의 ID는 프레임 내 검출 라벨용, test의 ID만 10프레임 동안 대응을 검수했다.
- `review_log.json`, `test_review_log.json`: 분류 수정, 중복 제거, 누락 추가와 박스 수정 기록.
- `sources.json`: 공식 튜토리얼 영상 3개 다운로드 출처·해시·영상 정보.
- `verified-run.json`: 최종 비교의 같은 공통 조건과 가중치 경로. 여기서 verified는 optimizer 갱신과 가중치 변경을 확인했다는 뜻이며 높은 정확도를 뜻하지 않는다.
- `comparison.csv/.json`: 유효한 가중치 갱신 실험을 사용한 비교. 예비 실험 단일 측정이다.
- `training_runs.json`: 실패·무효 실험까지 보존. optimizer가 갱신되지 않은 두 중간 실험은 무효로 표시했다.
- `run.json`: 초기 진단용 설정. 무효 실험을 포함하므로 최종 모델 선택에 쓰지 않는다.

원본·가중치·이미지·학습 로그·오류 이미지 등 큰 파일은 Git에 추가하지 않은 `local/`에 있다. 파일이 GitHub로 올라갔다거나 새 작업에서 복원됐다고 주장하지 않는다.

## 같은 파일럿 재실행

저장소 루트에서 실행한다. 출력 경로는 새 폴더를 사용한다. 영상 URL 접근이 허용되어야 한다.

```bash
bash scripts/setup_final.sh
source .venv/bin/activate
export XDG_CACHE_HOME=/workspace/.cache
export YOLO_CONFIG_DIR=/workspace/.config/ultralytics
export MPLCONFIGDIR=/workspace/.cache/matplotlib
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
python scripts/acquire_football.py
python scripts/restore_manual_pilot.py
python -m football_final validate --dataset local/manual-pilot/dataset.json --require-reviewed
python -m football_final train --dataset local/manual-pilot/dataset.json --weights local/weights/yolo11s.pt --output local/manual-pilot/training_repeat --epochs 20 --imgsz 640 --batch 2 --freeze 10 --warmup-epochs 0 --warmup-bias-lr 0.001 --head-mode coco-player --allow-temporal-pilot
```

가중치는 `python scripts/download_weights.py`로 준비한다. 저장한 `verified-run.json`을 별도로 복사해 파인튜닝 모델의 가중치 경로를 새 학습 출력으로 바꾼 뒤, 모든 비교군을 새 출력 폴더에서 실행한다. `python -m football_final run`, `compare`의 사용법은 상위 README를 따른다.

새 학습은 `nbs=batch`를 명시해 미니배치마다 optimizer를 갱신한다. `training_completed.json`은 전체 학습 optimizer 갱신이 1회 이상이고 선택된 가중치의 파라미터가 원본과 다를 때만 생성한다. 갱신 횟수는 **학습 전체** 횟수이며, 검증으로 선택된 best.pt의 epoch까지의 횟수와 같다고 가정하지 않는다.

`restore_manual_pilot.py`는 다운로드한 원본 SHA256과 추출 이미지 SHA256을 확인하고 기존 라벨 수정사항을 덮어쓰지 않는다. 같은 파일이 있어도 이미지/라벨 내용이 다르면 중단하므로, 사용자 수정은 별도 데이터셋으로 보존한다.
