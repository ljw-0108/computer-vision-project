# 최종 실험: 선수 탐지 모듈 개선과 정답 기반 비교

수정 목표는 **선수 탐지 누락과 추적 ID 변경 감소를 실제 정답으로 확인하는 것**이다. 경로와 히트맵은 보조 자료다. [실제 저장소 점검](../docs/REPOSITORY_AUDIT.md), [실험 계획·평가 정의·일정](../docs/EXPERIMENT_PLAN.md), [현재 검증 결과](../docs/VALIDATION.md), [그래프 설명](../docs/GRAPH_GUIDE.md)을 먼저 참고한다.

실제 원본 3개와 모델 보조·AI 시각 검수 라벨로 작은 축구 파인튜닝 파일럿을 수행했으며 성능이 악화됐다. [실제 결과](../docs/FINETUNING_PILOT.md)를 기준으로 상태를 확인한다. 공식 GT/독립 사람 검수와 긴 연속 평가 구간은 아직 필요하다. `local/`은 생성물·원본·가중치 보관용이며 Git에서 제외한다. 기존 `football_midterm/results`는 덮어쓰지 않는다.

## 1. 환경

아래 명령은 모두 **저장소 루트**에서 실행한다. Python 3.12, `uv`, CPU PyTorch 2.5.1 기준이다. Node나 웹 서버는 분석에 필요하지 않다.

```bash
bash scripts/setup_final.sh
source .venv/bin/activate
export XDG_CACHE_HOME=/workspace/.cache
export YOLO_CONFIG_DIR=/workspace/.config/ultralytics
export MPLCONFIGDIR=/workspace/.cache/matplotlib
export MPLBACKEND=Agg
mkdir -p "$XDG_CACHE_HOME" "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
python scripts/download_weights.py
python -m football_final --help
```

`setup_final.sh`는 공식 CPU 저장소와 PyPI에서 고정 버전을 설치하고 호환성·의미 있는 평가 테스트를 실행한다. `requirements-lock.txt`는 이번 인스턴스에서 사용한 해결된 버전이다. 다운로드 스크립트는 TLS와 SHA256을 확인한다. 모델이 없다고 임의의 다른 가중치로 대체하지 않는다.

## 2. 원본 복구와 프레임 추출

```bash
python scripts/download_sample.py
```

네트워크에 `drive.google.com`, `drive.usercontent.google.com` 접근이 필요하다. 실패하면 환경 설정에서 접근을 적용하거나 원본을 `local/sample.mp4`에 저장한다. 기존 결과 영상은 재학습·평가 입력으로 쓰지 않는다. 다른 원본은 다른 경로와 `source-id`를 사용한다. 같은 경기의 파일명을 바꿔 독립 데이터인 것처럼 분할하면 안 된다.

원본을 먼저 눈으로 보고 구간을 확정한다. 아래는 750프레임 원본에 대한 **제안된 시간 분할 예비 실험**이다. `start`는 포함, `end`는 제외, 프레임 번호는 0부터다. 반복 실행은 같은 clip-id를 덮어쓰지 않는다.

```bash
python -m football_final prepare --video local/sample.mp4 --dataset local/dataset.json --clip-id train --source-id sample_match --split train --start 0 --end 300 --every 10
python -m football_final prepare --video local/sample.mp4 --dataset local/dataset.json --clip-id val --source-id sample_match --split val --start 350 --end 450 --every 10
python -m football_final prepare --video local/sample.mp4 --dataset local/dataset.json --clip-id test_a --source-id sample_match --split test --start 500 --end 550
python -m football_final prepare --video local/sample.mp4 --dataset local/dataset.json --clip-id test_b --source-id sample_match --split test --start 650 --end 700
python -m football_final validate --dataset local/dataset.json
```

프레임은 오버레이 없는 원본 JPG로 저장되고 모두 `reviewed=false`, `objects=[]`에서 시작한다. `prepare`는 정답을 만들지 않는다. JPG 재압축 효과는 모든 모델에 동일하며 역사적 원본 직접 추론과 동일 입력이라고 주장하지 않는다. test는 모든 연속 프레임이 필요하다. train/val의 간격 추출은 탐지 학습용이며 희소 프레임을 연속 영상처럼 추적 평가하지 않는다.

## 3. 라벨 작성과 검수

`football_final/annotate.html`을 브라우저에서 연다. 파일 열기가 제한된 관리형 브라우저에서는 이 폴더를 로컬 정적 서버로 제공한 뒤 연다. 외부 서버나 API는 사용하지 않는다.

1. `local/dataset.json`을 선택한다.
2. 폴더 선택에서 `local/`을 선택해 원본 이미지들을 읽는다. 이미지는 업로드되지 않는다.
3. 전체 선수를 드래그 박스로 표시하고 실제 인물 ID, player/referee/other/ignore 역할을 부여한다. ID는 클립 내 실제 인물 기준이다.
4. “이전 프레임 박스 복사”는 수동 작업 보조다. 복사만으로 검수되지 않으며 좌표를 현재 영상에 맞게 수정한다.
5. 직접 확인 체크 후 각 프레임을 “검수 완료”로 만든다. 빈 프레임도 정말 선수가 없는지 검수해야 한다.
6. JSON을 내보내 `local/dataset.json`을 교체한다. 원본 백업을 보관한다.

```bash
python -m football_final validate --dataset local/dataset.json --require-reviewed
```

모든 대상 선수의 박스와 ID가 필요하다. 특정 3명만 라벨링하면 그 외의 올바른 탐지가 FP가 되어 precision이 잘못된다. train/val의 ignore는 YOLO 기본 학습에 대응하지 않아 거부된다. 그런 프레임은 제외하거나 모호함을 해결한다. GT 작성 규칙은 실험 계획 문서에 정의했다.

manifest 핵심 구조 예시는 아래와 같다. 값은 형식 설명용이며 이 예시 자체를 실측 정답으로 사용하지 않는다.

```json
{"schema_version":1,"clips":[{"id":"test_a","source_id":"sample_match","split":"test","video_sha256":"원본 해시","fps":25,"width":1920,"height":1080,"start_frame":500,"end_frame":501,"frames":[{"frame":500,"image":"images/test_a/000500.jpg","sha256":"이미지 해시","reviewed":false,"objects":[{"role":"player","id":1,"bbox":[100,200,130,270]}]}]}]}
```

## 4. 실제 파인튜닝

먼저 train/val을 전부 검수한다. test 정답은 학습 파일로 내보내지 않는다.

```bash
python -m football_final export-yolo --dataset local/dataset.json --output local/yolo-preview --allow-temporal-pilot
python -m football_final train --dataset local/dataset.json --weights local/weights/yolo11s.pt --output local/training --epochs 20 --imgsz 640 --batch 2 --freeze 10 --allow-temporal-pilot
```

첫 명령은 라벨 내보내기 확인용으로 선택 사항이다. `train`은 자체적으로 별도의 학습 데이터 내보내기를 수행한다. 두 출력 폴더 모두 새 폴더여야 한다. 같은 원본의 시간 분할이므로 명시적인 `--allow-temporal-pilot`을 요구한다. 이 플래그는 동일 프레임 누수를 허용하지 않는다.

`local/training/fit/weights/best.pt`, 학습 로그·곡선, `training_plan.json`, `training_completed.json`을 보관한다. Ultralytics 기본 val fitness로 best를 선택하며 test 결과로 epoch를 고르지 않는다. 3클래스 헤드의 player만 최종 추론 대상으로 쓴다. CPU 학습이 느리면 본 실험 전 정한 작은 epoch 예산을 기록한다. 합성 데이터 점검용 가중치를 이 경로에 복사하지 않는다.

## 5. 같은 평가 입력으로 모델 비교

`experiments/pilot.json`의 가중치 경로는 **설정 JSON의 위치 기준**이다. 설정을 복사할 때 경로를 함께 확인한다. 공통 조건을 고정한 뒤 실행한다.

```bash
python -m football_final run --dataset local/dataset.json --config experiments/pilot.json --model yolo11s_baseline --output local/runs/baseline
python -m football_final run --dataset local/dataset.json --config experiments/pilot.json --model yolov8s_comparison --output local/runs/v8s
python -m football_final run --dataset local/dataset.json --config experiments/pilot.json --model yolo11s_pitch --output local/runs/pitch
python -m football_final run --dataset local/dataset.json --config experiments/pilot.json --model yolo11s_finetuned --output local/runs/finetuned
# 선택: yolo11s_finetuned_pitch를 같은 방식으로 실행
```

출력: 각 클립의 박스·ID 표시 MP4, 필터 전 `raw_detections.csv`, 필터 후 `detections.csv`, `tracks.csv`, `timing.csv`, 해시·환경·설정을 담은 `run.json`. 마지막 완료 메타데이터가 없으면 완료 실험으로 평가하지 않는다. 출력을 덮어쓰지 않으며 재실행에는 다른 폴더를 지정한다. 모든 프레임에서 추적기 상태를 업데이트하고 클립 경계에서 초기화한다.

```bash
python -m football_final evaluate --dataset local/dataset.json --run local/runs/baseline --output local/evaluation/baseline
python -m football_final compare --dataset local/dataset.json --runs local/runs/baseline local/runs/v8s local/runs/pitch local/runs/finetuned --output local/comparison
```

비교는 같은 이미지 해시·프레임·추적기·공통 조건·패키지 버전·장치 정보인지 확인한다. 변경된 이미지나 예측 CSV도 거부한다. GT를 검수하지 않은 프레임이 있으면 정확도 계산을 거부한다. 완전한 정답 없이 수치를 추정해 채우지 않는다.

`comparison.csv/.png`는 측정한 비교표·그래프다. 각 run 평가 폴더에는 `metrics.json`, `frames.csv`, `associations.csv`, `events.json`, 오류 이미지와 `review.html`이 생긴다. IoU≥0.5 일대일 매칭과 명시한 IDSW 정의를 사용하며 mAP/IDF1/HOTA로 부르지 않는다. 라벨링의 질과 동일 영상 분할의 한계를 함께 보고한다.

## 6. 보조 경로·히트맵

새 실행의 보조 그래프는 클립과 예측 ID를 명시해서 만든다. 원본 시각은 frame/FPS, 발점은 박스 하단 중앙이다. 누락 구간을 연결하거나 시간으로 보간하지 않는다.

```bash
python -m football_final plot --dataset local/dataset.json --run local/runs/baseline --clip test_a --id 1 --output local/path-test-a-id-1
```

서로 다른 클립·실험의 동일 예측 번호를 같은 인물로 묶지 않는다. `path.csv`, `path_heatmap.png`, `plot.json`을 생성한다. 현재 예측 ID가 실제 한 선수인지 정답 대응으로 먼저 확인한다. 기존 결과 조회 코드는 유지한다.

```bash
(cd football_midterm && ../.venv/bin/python query_track.py --id 11 --start 0 --end 10 --output ../local/selected)
```

색상·축·단위 해석은 `docs/GRAPH_GUIDE.md`를 따른다. 카메라 이동을 포함한 화면 좌표 결과를 실제 경기장 활동 영역이라고 설명하지 않는다.

## 공개 정답 데이터로 진행할 때

[다운로드 시도와 현재 차단 상태](../docs/DATA_ACQUISITION_STATUS.md)에 실제 실행 결과를 기록했다. 원본 샘플 다운로드와 정답 배포처 접근 확인은 `python scripts/acquire_football.py`로 실행한다. 실패 기록도 `local/acquisition/acquisition_report.json`에 남는다.

SportsMOT 시퀀스의 `img1/`, `gt/gt.txt`, `seqinfo.ini`를 확보하면 `python -m football_final import-sportsmot --help`를 참고한다. 이 수입 단계는 공개 라벨을 `reviewed=false`로 가져오며, 프레임·ID 번호와 박스 좌표를 변환하고 출처를 보존한다. 실제 시각 검수가 자동으로 완료되는 것은 아니다. SoccerNet의 심판·공을 포함한 정답에는 이 선수 전용 수입기를 적용하지 않는다.


## 소량 학습의 실제 업데이트 확인

`train`은 `nbs=batch`를 명시해 미니배치마다 optimizer 갱신을 수행한다. upstream 기본 nbs=64와 batch=2를 그대로 쓰면 짧은 실험 전체가 32회 누적에 못 미칠 수 있다. 이 문제로 무효였던 중간 실험들은 보존하고 제외했다.

소량 파일럿에서는 다음 옵션을 사용했다.

```text
--warmup-epochs 0 --warmup-bias-lr 0.001 --head-mode coco-player
```

`coco-player`는 기존 80클래스 분류부 형태를 유지하고 class 0만 선수 대상으로 학습한다. 나머지 COCO 이름은 차원 보존용이며 해당 클래스들에 대한 정확도를 주장하지 않는다. 심판/other 라벨은 비선수 배경으로 취급하므로 별도 심판/other 분류기를 학습하는 3클래스 모드(`roles`)와 다르다.

`training_audit.json`에서 학습 전체의 `optimizer_updates`와 best.pt의 `changed_matching_parameter_tensors`를 확인한다. 두 값이 모두 양수일 때만 `training_completed.json`을 생성한다. 에포크·파일 존재·로그의 성공 메시지만으로 가중치가 학습됐다고 판단하지 않는다. 실제 가중치 갱신도 성능 개선을 보장하지 않는다.

## 11월 30일 최종 실행판

원본 MP4를 한 명령으로 처리한다. 기본값은 파인튜닝 후보보다 양호했던 사전학습 YOLO11s + ByteTrack이다.

```bash
python -m football_final analyze-video --video local/acquisition/08fd33_0.mp4 --output local/my-analysis
# 빠른 확인: --limit 25
# 추적기 선택: --tracker botsort
```

새 출력 폴더만 사용한다. `analysis/video.mp4`, `positions.csv`, `track_summary.csv`, `observations.png`, `selected/path_heatmap.png`, `summary.json`을 생성한다. 영상 출력은 전 프레임을 다시 디코딩해 입력 구간과 길이가 일치하는지 확인한다. `--weights`와 `--target`으로 다른 탐지 모델을 명시할 수 있으며, 채택하지 않은 파인튜닝 모델을 자동으로 고르지 않는다.

선택 ID는 기본적으로 관측 수가 많은 예측 ID다. 실제 선수나 끝까지 같은 인물임이 보장되지 않는다. 원본 전체 입력에 자동 생성하는 manifest는 모두 미검수 상태이며, 그래프·통계가 생성돼도 정확도 평가를 했다고 표시하지 않는다. `positions.csv`의 시간·발점 좌표와 `metadata.json`은 기존 `query_track.py`와 호환된다.

제출 문서는 [최종보고서](../final-report.md), 표·오류 이벤트·학습 증거는 [제출 결과](../results/final/)에 있다. 프로젝트 마감은 **2026-11-30**이다.
