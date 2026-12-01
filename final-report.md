# 축구 경기 영상 선수 추적 및 움직임 분석

> 한 줄 소개 : YOLO 탐지 모듈과 파인튜닝을 동일 조건으로 비교하고, 선수 후보 추적·좌표 저장·오류 확인을 연결한 축구 영상 분석 프로젝트

![Figure 1. 같은 평가 프레임에서 기준선과 파인튜닝 모델 비교](assets/final/figure1_teaser.png)

**Figure 1.** 탐지 모듈만 바꾸고 나머지 조건을 고정했을 때의 핵심 결과. (a) test 영상 `08fd33_0`의 frame 0 원본(경기장 부분). 가운데 상자처럼 **탐지기만 교체**하고 잔디 영역 필터·ByteTrack·conf 0.1·NMS 0.7·640 px는 모든 변형에서 같다. (b) 사전학습 YOLO11s는 최종 기본 모델로 유지했고, (c) optimizer 갱신을 확인한 파인튜닝 YOLO11s는 배경 오탐이 크게 늘고 선수 대부분을 놓쳐 채택하지 않았다. (b)(c)의 오류 표시는 초록 GT, 파랑 예측, 빨강 FN, 보라 FP이며, 왼쪽 아래 확대창은 점선 상자를 같은 위치에서 확대한 것이다. (d) 선수 20명(가로, GT ID 1~20) × 10프레임(세로)의 칸마다 해당 선수가 탐지·추적 모두에서 매칭됐는지(초록), 탐지만 됐는지(노랑), 추적만 됐는지(파랑), 둘 다 놓쳤는지(빨강)를 `results/final/run_*/associations.csv`에서 그대로 칠했다. 빨강+파랑 칸 수가 탐지 FN, 빨강+노랑 칸 수가 추적 FN과 일치한다(예: YOLO11s 23·62, 파인튜닝 185·194). 모든 수치는 같은 10프레임(0.4초)·선수 관측 200개, IoU ≥ 0.5 일대일 매칭 기준이며 AI 검수 파일럿 라벨을 정답으로 사용했다. mAP가 아니며 다른 경기로의 일반화 성능을 뜻하지 않는다. 그림 소스: `assets/final/figures/teaser.tex`, `make_figure_assets.py`.

# 1. 프로젝트 개요

## 1.1. 기본 정보

- 프로젝트 제목 : 축구 경기 영상 선수 추적 및 움직임 분석
- 작성일자 : 2026년 11월 30일
- 프로젝트 마감일 : **2026년 12월 1일**
- 학번 / 이름 : **20242406 / 이진우**
- 소속 : 데이터 사이언스 학과
- Task 종류 : 객체 탐지, 다중 객체 추적, 오류 평가, 영상 좌표 시각화
- 키워드 : `YOLO11s`, `YOLOv8s`, `ByteTrack`, `BoT-SORT`, `Fine-tuning`, `PyTorch`, `OpenCV`
- 저장소 : https://github.com/ljw-0108/computer-vision-project

## 1.2. 프로젝트 요약

- 문제 정의 : 축구 영상의 작은 선수, 가림, 카메라 이동 때문에 선수 탐지 누락과 추적 ID 변경이 발생한다. 일반 person 탐지에는 심판·스태프도 포함되므로 출력 박스 수만으로 정확도를 판단하기 어렵다.
- 핵심 방법 : 기존 YOLO11s 탐지·추적을 기준선으로 YOLOv8s, 프레임별 잔디 영역 필터, 실제 축구 데이터 파인튜닝을 비교했다. 같은 프레임·임계값·ByteTrack에서 탐지 입력과 추적 출력을 따로 저장하고, 검수한 파일럿 라벨과 일대일 매칭해 오류를 확인했다.
- 주요 결과 : 10프레임·선수 관측 200개의 파일럿에서 YOLO11s 기준선은 precision **77.29%**, recall **88.50%**, FN **23**, FP **52**였다. 실제 갱신을 확인한 파인튜닝 모델은 FN **185**, FP **1,178**로 악화되어 채택하지 않았다. 최종 기본 실행 모델은 YOLO11s다. 코드와 실행 흐름은 제출판으로 정리했으나, **선수 탐지·ID 유지 개선이라는 성능 목표는 미달성**이다.

라벨은 모델 후보를 AI 도구로 원본과 시각 대조·수정한 소규모 파일럿 라벨이다. 공식 벤치마크 정답이나 독립적인 사람 검수 결과가 아니며, 0.4초 평가를 전체 경기 성능으로 일반화하지 않는다.

# 2. 서론 및 배경

## 2.1. 배경

- 문제 정의 : 여러 선수를 프레임마다 직접 기록하기 어렵고, 한 인물이 다른 ID로 나뉘거나 서로 다른 인물이 같은 ID로 연결되면 후속 이동 경로 분석도 잘못될 수 있다. 움직이는 중계 카메라에서는 영상 좌표의 변화에 카메라 움직임이 섞인다.
- 제안 배경 : 중간 구현에서 30초 영상에 YOLO11s와 ByteTrack/BoT-SORT를 적용해 추적 영상·CSV·경로·히트맵을 만들었다. 이후 목표를 시각화 기능 확대보다 **탐지 모듈 변경과 파인튜닝을 통해 누락·ID 변경을 줄일 수 있는지 검증하는 것**으로 조정했다.

## 2.2. 기여점

- 기존 프로젝트와의 차별성 및 기여점 : 참고 Football Analysis Project의 팀·공·점유율·거리 분석 전체를 복제하는 대신, 탐지 모듈을 교체 가능한 형태로 분리하고 같은 평가 조건을 확인하는 실행·평가 흐름에 집중했다.
- 필터 전 탐지, 필터 후 추적 입력, 최종 추적 결과를 각각 저장해 오류가 탐지와 연결 중 어디에서 발생했는지 확인하도록 했다.
- 미검수 라벨, 중복 프레임, 다른 입력·설정의 비교를 거부하고 원본·가중치·CSV 해시를 기록한다.
- 파인튜닝 파일 생성만 확인하지 않고 실제 optimizer 갱신과 가중치 변화를 검사한다. 성능이 나빠진 모델과 무효 실험도 구분해 보존한다.

이는 새로운 신경망 구조나 손실함수의 발명이 아니라, 기존 모델을 이용한 모듈 수정·전이학습·재현 가능한 실험 설계의 구현이다.

# 3. 방법론

## 3.1. 시스템 아키텍처

- 파이프라인 : 원본 MP4 → FPS·프레임/해시 확인 → YOLO 탐지 → 선택적 프레임별 영역 필터 → 고정 추적기 → 추적 영상/CSV → 라벨 기반 평가 및 보조 시각화

![Figure 2. 파인튜닝·추론·평가 경로를 분리한 시스템 구조](assets/final/architecture_tikz.png)

**Figure 2.** 시스템 구조(TikZ). 그림 속 이미지와 그래프는 모두 실제 실행 결과다. **(A) 파인튜닝 파일럿:** 검수한 train 6장·val 2장 라벨만 내보내고(test 제외), COCO 분류부를 유지한 채 class 0을 선수 대상으로 YOLO11s를 미세조정한다(빗금은 동결한 앞 10개 모듈). 갱신 검사 막대는 `training_runs.json`의 optimizer 갱신 수로, nbs 64 설정의 중간 실험 2건은 0회라 무효 처리했고 최종 실험은 18회 갱신·텐서 154개 변경을 확인한 뒤에만 `best.pt`를 후보로 인정했다. **(B) 추론·영상 분석:** 탐지 모듈만 YOLO11s·YOLOv8s·파인튜닝 가중치로 교체한다. 영역 필터 그림은 프로젝트의 `pitch_keep` 함수를 frame 0에 그대로 실행한 결과로, 파인튜닝 탐지 129개 중 72개(초록)가 남고 57개(빨강)가 제거되며 저장된 `run_4` 결과와 129개 모두 일치한다. ByteTrack 그래프는 기준선 `run_0/tracks.csv`의 프레임별 예측 ID이고, 출력 히트맵은 원본 화면 픽셀 좌표다(경기장 좌표 아님). **(C) 통제된 평가:** 필터 후 탐지 결과와 추적 결과를 각각 IoU ≥ 0.5로 일대일 매칭해 탐지 FN/FP와 추적 FN·IDSW를 구분하고, 입력·설정·버전이 다른 실행끼리의 비교는 거부한다. 각 상자는 `football_final/`의 `data.prepare`·`export_yolo`, `detector.Detector`·`pitch_keep`, `experiment.run`·`train`, `evaluate.evaluate`·`compare`, `workflow.analyze_video`에 대응한다. 그림 소스: `assets/final/figures/architecture.tex`, `make_figure_assets.py`.

## 3.2. 모델 및 핵심 알고리즘

- 사용 모델명 : COCO 사전학습 YOLO11s, 비교 모델 YOLOv8s, YOLO11s 파인튜닝 모델.
- YOLO 탐지 : 원본 영상의 비율을 유지해 resize/padding한 입력에서 박스와 신뢰도를 얻는다. 기준선·비교 모델은 person, 파인튜닝 모델은 player 대상으로 출력한다.
- ByteTrack : 운동 예측과 박스 대응을 이용해 ID를 연결한다. 낮은 신뢰도 박스도 연결에 활용하는 방식이며 최종 탐지 모델 비교에서는 추적기 설정을 고정했다.
- BoT-SORT : 중간 실험에서 별도로 비교했고 최종 실행 명령에도 선택 가능하게 유지했다. 중간 실험의 두 추적기 출력 통계를 탐지 모델의 정확도 개선 근거로 사용하지 않았다.
- 영역 필터 : 매 프레임 320×180 HSV 영상에서 잔디 색 마스크를 만들고 큰 연결 영역을 채운 뒤 확장한다. 박스 하단 중앙점이 이 영역에 있는지 확인한다. 유효 영역이 너무 작으면 필터를 적용하지 않고 fallback을 기록한다. 카메라 이동 때문에 고정 다각형을 사용하지 않았다.
- 실제 파인튜닝 : 처음에는 player/referee/other 3클래스 헤드로 학습했다. 후속 비교에서는 기존 COCO 80클래스 분류부의 형태를 유지하고 class 0을 player 대상으로 미세조정했다. 후자는 심판·other를 비선수 배경으로 취급하며 별도의 심판 분류기를 학습한 것은 아니다.

참고 프로젝트 대비 수정 사항은 `model.track` 중심의 단일 호출을 **탐지–필터–추적**으로 나눈 점, 영역 후처리 추가, 선수 대상 전이학습, 오류·실험 무결성 검사다. 필터가 심판을 자동 분류하거나 실제 경기장 좌표를 복원하는 것은 아니다.

## 3.3. 입출력 인터페이스

- 입력 데이터 형태 : 1920×1080 MP4, 25 FPS. 학습/평가 라벨은 원본 픽셀 좌표의 `[x1,y1,x2,y2]`, 역할, GT 인물 ID, 검수 상태를 가진 JSON이다.
- 최종 출력 형태 : 박스·예측 ID 영상, `positions.csv`, ID별 관측 통계, 탐지·추적 CSV, 처리 시간, 해시·설정 메타데이터, 오류 이벤트와 이미지, 화면 경로·히트맵.
- 시간은 `frame/FPS`, 발점은 `((x1+x2)/2,y2)`로 계산한다. 예측 ID는 등번호나 실제 인물의 확정 신원이 아니다. 기본 선택 ID는 관측 수가 많은 ID이며 동일 인물 유지가 검증됐다는 뜻은 아니다.

# 4. 개발 환경

## 4.1. 데이터셋

- 데이터셋 이름 : Roboflow soccer 예제의 원본 영상 3개 및 프로젝트 파일럿 라벨.
- 데이터셋 출처 : [Roboflow sports](https://github.com/roboflow/sports/tree/main/examples/soccer), 원래 영상 출처 [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout).
- 데이터 규모 : `0bfacc_0.mp4`, `2e57b9_0.mp4`, `08fd33_0.mp4` 각각 30초·750프레임, 총 **90초·2,250프레임**. 원본 3개 합계 약 59 MiB. 파일별 정확한 해시·규모는 [출처 기록](experiments/manual-pilot/sources.json)에 있다.
- 데이터 특징 : 다른 경기 장면, 팬·줌, 크기가 작은 선수, 인물 가림, 심판·스태프 포함. 원본 전체에 정답이 제공된 것은 아니다.

| 분할 | 실제 사용 프레임 | 이미지 수 | 선수 박스 | 심판 박스 | 기타 박스 |
|---|---|---:|---:|---:|---:|
| Train | 두 영상 각각 0, 200, 400 | 6 | 123 | 18 | 54 |
| Val | 같은 두 영상 각각 650 | 2 | 40 | 5 | 16 |
| Test | 다른 영상의 [0,10) 연속 구간 | 10 | 200 | 30 | 42 |

- 데이터 분할 비율 : 이미지 수 기준 6:2:10 = 33.3%:11.1%:55.6%. test는 연속 프레임이므로 이 비율을 독립 표본의 비율로 해석하지 않는다. train/val도 같은 경기의 다른 시간 구간이어서 독립 경기 검증이 아니다.
- 라벨 검수 : YOLOv8s의 1280 입력 탐지 후보를 원본 전체 화면과 가림 부분 확대에 대조했다. 후보 중복 제거, 역할 분류, 합쳐진 박스 분리, test 4·9프레임의 누락 선수 추가, 10프레임의 실제 인물 대응 확인을 기록했다. 검수 주체는 Codex의 시각 분석이며 독립 사람 검수는 완료하지 않았다. 희소 train/val ID는 검출 라벨 식별용이고, 지속적 ID 대응은 test에서만 점검했다.
- 전처리 및 증강 : 모델 입력 imgsz=640, 비율 유지 resize/padding. 학습은 seed=42, horizontal flip 확률 0.5, mosaic=0, mixup=0을 명시했고 나머지는 기록된 Ultralytics 설정을 사용했다. 이미지·가중치 해시를 기록하고 test를 학습 파일로 내보내지 않았다.

SoccerNet/SportsMOT는 배포 경로를 조사했으나 아카이브 CDN 접근 제약으로 실제 학습에 쓰지 않았다. 이 보고서의 결과를 해당 데이터셋 성적으로 표시하지 않는다.

## 4.2. 실행 환경

- 개발 언어 및 프레임워크 : Python 3.12.14, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu.
- 라이브러리 : Ultralytics 8.3.221, OpenCV 5.0.0.93, NumPy 2.3.5, Pandas 2.2.3, Matplotlib 3.10.8, SciPy 1.16.3, lap 0.5.12. 전체 고정 버전은 `football_final/requirements-lock.txt`에 기록했다.
- 연산 환경 : Linux x86_64 클라우드 CPU(Intel Xeon Platinum 8573C로 기록), PyTorch 계산 스레드 2개, OpenCV 스레드 1개. GPU와 실시간 처리를 사용하지 않았다.
- 영상 출력 : OpenCV MP4V 결과를 검증하고 제출용 시연은 FFmpeg H.264로 변환했다.

# 5. 실험 및 결과

## 5.1. 실험 설정

- 평가 지표 : 고정 conf에서 IoU≥0.5 일대일 매칭의 TP/FN/FP, precision, recall, IDSW, fragment, 처리 FPS.
- 탐지 결과와 추적 결과는 각각 평가한다. 탐지에 성공해도 추적기가 반환하지 않을 수 있어 탐지 FN과 추적 FN은 다르다.
- IDSW : 같은 실제 GT ID에 마지막으로 대응한 예측 ID가 바뀐 경우. 누락 뒤 재연결도 포함하고 클립 경계에서 초기화한다. 직전의 유효 대응을 먼저 유지한 뒤 남은 박스를 대응시킨다. 공인 MOT 평가의 HOTA/IDF1과 같다고 부르지 않는다.
- 입력·설정 통제 : 같은 이미지 해시·프레임·해상도·conf=0.1·NMS IoU=0.7·imgsz=640·max_det=300·CPU·ByteTrack YAML을 사용했다. tracker 내부 frame_rate=30은 중간 구현과 맞췄으며 영상 저장과 시간 계산은 원본 25 FPS다.

| 항목 | 설정값 |
|---|---|
| Epoch | 최대 20, 실제 6, val 기준 best epoch 1 |
| Batch Size | 2, nominal batch(nbs)=2 |
| Optimizer / Learning Rate | AdamW / 1e-3 |
| 입력 해상도 | imgsz=640, 종횡비 유지 resize/padding |
| 동결 / 시드 | 앞 10개 모듈 / 42 |
| 워밍업 / 조기 종료 | warmup=0 / patience=5 |
| 학습 소요 시간 | 약 23.55초(6 epoch 훈련 기록), 초기화·전체 사후 작업과 구분 |
| 학습 증거 | 전체 optimizer 갱신 18회, best.pt의 일치 형태 파라미터 텐서 154개 변경 |

학습 소요 시간과 val AP는 [학습 이력](results/final/training_history.csv), 설정·가중치 해시는 [학습 계획](results/final/training_plan.json)과 [완료 검사](results/final/training_completed.json)로 확인할 수 있다. 18회는 전체 훈련 갱신 수이며 best epoch까지의 갱신 수라고 가정하지 않는다.

## 5.2. 성능 평가

- 결과 요약 : YOLO11s 기준선이 이 파일럿에서 비교 모델과 최종 파인튜닝 후보보다 양호했다. 영역 필터와 파인튜닝으로 누락·ID 변경이 줄었다는 결론을 얻지 못했다. 따라서 사용 가능한 기본 실행 모델로 기준선을 유지했다.

| 모델 | Precision | Recall | 탐지 FN | 탐지 FP | 추적 FN | IDSW | 비고 |
|---|---:|---:|---:|---:|---:|---:|---|
| 기준선 YOLO11s | 77.29% | 88.50% | 23 | 52 | 62 | 0 | 최종 기본 실행 모델 |
| 비교 YOLOv8s | 56.41% | 33.00% | 134 | 51 | 162 | 1 | 같은 입력/설정 |
| YOLO11s + 영역 필터 | 77.29% | 88.50% | 23 | 52 | 62 | 0 | 이 짧은 구간에서는 건수 동일 |
| 파인튜닝 후보 | 1.26% | 7.50% | 185 | 1,178 | 194 | 0 | 실제 갱신 확인, 성능 악화로 미채택 |
| 파인튜닝 + 영역 필터 | 2.31% | 7.50% | 185 | 635 | 194 | 0 | FP 일부 감소, 회복하지 못함 |

이 수치는 **AI 시각 검수 파일럿 라벨 10프레임**에 대한 탐색적 결과다. mAP가 아니며 신뢰구간·여러 경기 일반화·장기 ID 유지 성능을 평가하지 않았다. 초기 test 결과를 본 뒤 val와 훈련 로그로 설정을 보완했으므로, 새 holdout 없이 최종 개선을 주장하지 않는다. best checkpoint 자체는 val로 선택했다.

![같은 파일럿에서 모델별 누락·오탐·ID 변경](assets/final/model_comparison.png)

- 비교 그래프 : x축은 모델/모듈 변형, y축은 건수다. 붉은색은 선수 FN, 보라는 FP, 주황은 IDSW다. IDSW가 0이어도 파인튜닝 후보는 선수 관측 200개 중 추적에서 194개를 놓쳤으므로 좋은 추적이라고 해석할 수 없다.
- 학습 그래프 : 왼쪽은 epoch별 train 손실(단위 없음), 가운데는 val 분류 손실(과학 표기), 오른쪽은 val AP(0~1)다. 이 곡선은 val 2장의 기록이며 test 정확도가 아니다. val 손실의 큰 변동과 낮은 AP를 개선 실패의 증거로 보존했다.

![손실과 검증 AP 곡선](assets/final/training_curves.png)

### 전체 영상 기능 검증과 정확도 평가의 구분

2026-11-30에 최종 실행 경로로 원본 3개를 각각 끝까지 처리하고, 출력 영상을 전 프레임 다시 디코딩해 길이를 확인했다. 총 **2,250프레임**이다.

| 영상 | 입력/출력 프레임 | 좌표 관측 행 수 | 고유 예측 ID | 탐지+추적 FPS |
|---|---:|---:|---:|---:|
| 0bfacc_0 | 750 / 750 | 19,873 | 190 | 7.95 |
| 2e57b9_0 | 750 / 750 | 16,246 | 123 | 7.67 |
| 08fd33_0 | 750 / 750 | 17,432 | 103 | 7.23 |

근거: [전체 영상 검증 JSON](results/final/full_video_validation.json), [전체 영상별 좌표/통계](results/final/full_videos/). 원본 읽기·그리기·저장·사후 그래프는 표의 탐지+추적 FPS에서 제외했다. 전체 영상 3개는 **기능 검증**, 위 10프레임 표는 **제한된 라벨 기반 정확도 평가**다.

전체 영상에는 정답이 없으므로 출력 박스 수, 고유 ID 수, 같은 ID의 공백을 정확도·선수 수·IDSW로 바꾸어 쓰지 않는다. 처리 FPS도 단일 CPU 실행의 관측값이며 엄밀한 반복 속도 벤치마크가 아니다. 기능·데이터·평가·학습 갱신·전체 실행 경로의 테스트 **22개가 통과**했다.

## 5.3. 결과 예시

![박스·역할·실제 인물 ID를 검수한 파일럿 예시](assets/final/reviewed_labels.jpg)

검수 화면의 초록은 선수 GT, 주황은 심판, 보라는 기타 인물이다. 이 라벨과 모델 출력은 별도 파일이며 예측 ID를 그대로 정답 ID로 간주하지 않았다.

![기준선 오류 확인 예시](assets/final/baseline_errors.jpg)

![채택하지 않은 파인튜닝 후보의 오류 확인 예시](assets/final/finetune_errors.jpg)

오류 이미지 위쪽은 탐지, 아래쪽은 추적이다. GT 초록·예측 파랑·FN 빨강·FP 보라·IDSW 주황으로 표시한다. 잘못된 큰 배경 박스와 선수 누락을 직접 확인할 수 있다. 전체 이벤트는 `results/final/run_*/events.json`, GT→예측 ID 연결은 `associations.csv`에 저장했다.

![최종 실행의 예측 ID 6 경로와 화면 관측 시간 히트맵](assets/final/screen_path_heatmap.png)

`08fd33_0`의 예측 ID 6을 조회한 보조 결과다. 이 번호는 첫 파일럿 프레임의 GT 11에 대응했지만, 30초 전체의 동일 인물 유지가 검수된 것은 아니다. 관측이 많다는 이유로 자동 선택됐으며 실제 등번호가 아니다.

![프레임별 반환 추적 박스 수](assets/final/track_counts.png)

추적 수 그래프는 x축 원본 시각(s), y축 프레임별 반환 박스 수(개), 파란 선이다. 실제 선수 수나 정확도 곡선이 아니다. [30초 H.264 시연 영상](assets/final/demo_30s.mp4)도 함께 저장했다.

화면 좌표 그래프에서 x/y축은 원본 픽셀, 원점은 왼쪽 위다. 경로 점의 viridis 색은 원본 시각(s), 히트맵 magma 색은 관측 시간(s/화면 격자)이다. 누락 프레임을 체류시간으로 보간하지 않고 경로 공백을 연결하지 않는다. **카메라가 움직이므로 실제 경기장 활동 영역·미터 단위 거리·km/h 속도로 해석하지 않는다.**

# 6. 분석 및 고찰

## 6.1. 목표 달성도

| 목표 | 제안서/수정 목표 | 최종 결과 | 달성 여부 |
|---|---|---|---|
| 영상 입력·추적·CSV·조회 | 30초~1분 영상, 위치 저장과 ID별 확인 | 30초 영상 실행 및 CSV·영상·조회 흐름 구성 | 기능 달성, 인물 정확성 보장 아님 |
| 3~5개 영상 확인 | 최종 최소 3개 | 원본 3개, 전체 처리 검증 기록 | 기능 검증 달성 |
| 다른 모델 비교 | 같은 평가 입력에서 모델 비교 | YOLO11s·YOLOv8s 비교 | 달성, 표본 제한 |
| 기존 모듈 변경 | 선수 후보 정제 | 탐지/필터/추적 분리, 프레임별 영역 필터 | 구현 달성, 정확도 효과 미확인 |
| 파인튜닝 | 실제 학습·가중치 확보 | 실제 optimizer/파라미터 갱신 확인, 실패 모델 보존 | 수행 달성, 개선 실패 |
| 탐지 누락·ID 변경 감소 | FN 상대 10% 감소 시도, FP·IDSW도 확인 | FN/FP 악화, 장기 ID 평가 부족 | 성능 목표 미달성 |
| 경로·히트맵 | 추적 결과 보조 시각화 | 원본 픽셀 경로와 관측 시간 히트맵 | 화면 좌표에 한해 달성 |
| 경기장 거리·팀·공 분석 | 선택 기능 | 구현·검증하지 않음 | 범위 제외 |

## 6.2. 이슈 사항 및 해결 과정

- 선수 외 인물 포함 : COCO person은 심판·스태프도 탐지한다. 영역 필터를 구현하고 역할 라벨과 심판 오탐 항목을 마련했으나, 모든 심판을 제거하는 선수 전용 모델을 완성한 것은 아니다.
- 무갱신 학습 발견 : batch=2와 기본 nbs=64는 32회 누적을 요구했다. 워밍업을 끈 짧은 두 중간 실험은 총 18 iteration이라 optimizer가 실행되지 않았다. 원본과 동일한 파라미터도 확인해 무효로 표시했다. nbs=batch로 수정하고 optimizer 갱신 및 실제 파라미터 변화가 없으면 학습 완료를 거부하도록 회귀 검증을 추가했다.
- 소량 파인튜닝 악화 : 첫 3클래스 실험은 FN 11로 낮아졌지만 FP 2,811, IDSW 6이었다. 이 수치만 골라 누락 개선을 주장하지 않았다. 기존 분류부를 유지한 유효 학습도 최종 표처럼 악화돼 기준선을 유지했다. 소량 라벨, 학습률, 동결 상태의 통계 변화 등이 가능한 원인이지만 어느 요인이 얼마만큼 기여했는지 분리 검증하지 못했다.
- 다운로드 문제 : 원본 샘플 도메인을 허용한 후 3개를 확보했다. 공개 벤치마크는 실제 아카이브가 별도 CDN으로 이동해 확보하지 못했다. 오류 페이지를 데이터로 사용하거나 결과 영상·예측 CSV를 정답으로 재학습하지 않았다.

## 6.3. 한계점 및 향후 개선 방향

- 한계점 : 학습 6장·val 2장, 평가 0.4초, 모델 보조 라벨 편향과 사람의 독립 검수 부재, train/val의 같은 경기 상관, test를 보며 설정을 보완한 탐색적 절차, 카메라 보정 부재가 있다. 이 결과는 최종 사용자에게 신뢰할 수 있는 선수 전용 분석 정확도를 보장하지 않는다.
- 향후 개선 방향 : 공개 GT 포함 경기 확보 → 사람의 2차 검수 → 경기 단위 분할 → 학습 데이터 확대 및 val로 학습률/기간 선택 → 사용하지 않은 더 긴 연속 holdout에서 동일 조건 평가 순으로 진행한다. HOTA/IDF1은 표준 도구와 정답 정의를 갖춘 뒤 추가한다.

## 6.4. 느낀 점

영상 위에 박스가 잘 표시되는 것과 실제 인물을 정확히 탐지·연결하는 것은 다르다는 점을 배웠다. 특히 학습 로그가 종료됐다는 사실만으로 가중치가 갱신됐다고 판단할 수 없었고, 파인튜닝이 기준선보다 항상 좋은 것도 아니었다. 정답·분할·비교 조건과 실패 사례를 남기는 일이 그래프를 많이 만드는 것보다 결과의 의미를 설명하는 데 중요했다.

# 7. 실행 방법

## 7.1. 설치

검증한 환경은 Linux CPU/Python 3.12다. 명령은 저장소 루트에서 실행한다.

```bash
git clone https://github.com/ljw-0108/computer-vision-project.git
cd computer-vision-project
bash scripts/setup_final.sh
source .venv/bin/activate
export XDG_CACHE_HOME=/workspace/.cache
export YOLO_CONFIG_DIR=/workspace/.config/ultralytics
export MPLCONFIGDIR=/workspace/.cache/matplotlib
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"
python scripts/download_weights.py
```

## 7.2. 데이터 준비

```bash
python scripts/acquire_football.py
python scripts/restore_manual_pilot.py
python -m football_final validate --dataset local/manual-pilot/dataset.json --require-reviewed
```

`acquire_football.py`는 공식 샘플 3개를 `local/acquisition/`에 저장하고 데이터셋 배포처 접근 상태를 기록한다. 공개 벤치마크 압축파일까지 다운로드했다는 뜻은 아니다. `restore_manual_pilot.py`는 원본과 프레임 해시를 확인하고 저장한 파일럿 라벨을 복원하며 사용자 수정사항을 덮어쓰지 않는다. 새로운 영상은 `prepare` 후 라벨 편집기에서 검수해야 한다.

## 7.3. 학습 및 추론

```bash
# 최종 기본 실행: MP4 → 추적 영상·위치 CSV·ID 통계·보조 그래프
python -m football_final analyze-video --video local/acquisition/08fd33_0.mp4 --output local/my-analysis

# 파인튜닝 재현: 출력 경로는 새 폴더 사용, 이 설정의 개선은 보장되지 않음
python -m football_final train --dataset local/manual-pilot/dataset.json --weights local/weights/yolo11s.pt --output local/retrain --epochs 20 --imgsz 640 --batch 2 --freeze 10 --warmup-epochs 0 --warmup-bias-lr 0.001 --head-mode coco-player --allow-temporal-pilot

# 라벨이 있는 파일럿 추론
python -m football_final run --dataset local/manual-pilot/dataset.json --config experiments/manual-pilot/verified-run.json --model yolo11s_baseline --output local/recheck/baseline
```

`run`으로 각 모델을 별도 새 폴더에서 실행한 뒤 `compare --dataset ... --runs ... --output ...`로 비교한다. 입력·설정·패키지 버전이 다르면 비교를 거부한다. 원본 전체 분석에서 `reviewed=false`인 자동 생성 라벨을 정답으로 평가하지 않는다.

- 학습된 가중치 : 현재 환경의 `local/manual-pilot/training_retained_verified/fit/weights/best.pt`. SHA256은 `1e708b83e5c70385e1c410b4fb6f4f9df9d3fed72995c9f565bfd68227f2061d`이다. **성능 악화로 채택하지 않은 실험 가중치**이며 최종 기본값으로 자동 선택하지 않는다. 제출 압축파일에도 같은 경로로 동봉했다.
- 결과 조회 : `analyze-video`의 `positions.csv`, `track_summary.csv`, `selected/path_heatmap.png`, `summary.json`을 확인한다. `--track-id`로 ID를 선택하고 `--limit`으로 처리 프레임을 줄일 수 있다. `--tracker botsort`도 지원한다.
- 기존 ID·시간 구간 조회 : `football_midterm/query_track.py`에 `--csv`, `--metadata`, `--id`, `--start`, `--end`, `--output`을 지정한다. 최종 실행의 `positions.csv`와 `metadata.json`도 같은 방식으로 조회할 수 있다.

## 7.4. 프로젝트 구조

```text
computer-vision-project/
├── final-report.md             # 본 최종보고서
├── assets/final/               # 보고서 이미지·시연
├── results/final/              # 실제 비교 CSV·오류·학습 메타데이터
├── football_final/             # 실행·학습·평가·라벨 도구와 테스트
├── football_midterm/           # 보존한 중간 구현/결과
├── experiments/manual-pilot/   # 검수 라벨·분할·설정·실패 실험 기록
├── scripts/                    # 설치·다운로드·복원
└── local/                      # 원본·가중치·전체 출력 (Git 제외)
```

# 8. 수행 과정

## 8.1. 변경 사항

- 변경 전 : 선수 추적 후 이동 경로·히트맵을 만드는 기능과 팀/공/실제 거리 분석 등 확장 기능을 고려했다.
- 변경 후 : 누락·ID 변경 검증을 중심으로 탐지 모듈 변경, 다른 모델 비교, 실제 파인튜닝과 오류 평가를 우선했다. 개선 실패를 확인해 실행 기본값은 기준선으로 유지하고 시각화는 화면 좌표 보조 자료로 한정했다.
- 변경 사유 : 정답 부족·카메라 이동·짧은 일정에서 검증 가능한 범위를 확보하기 위해서다. 기존 12월 초 완성·12월 7일 발표 준비 가정 대신 제출 일정에 맞춰 **프로젝트 마감을 12월 1일**로 조정했다.

## 8.2. 실제 수행 일정

기존 중간보고서의 작업 단계와 기간을 기준으로 정리했다. 기존 12/1~12/2의 완성·보고서 정리를 11/30~12/1로 앞당기고, 프로젝트 마감을 12/1로 정했다. 일정표의 검토·준비 단계와 파일로 확인되는 구현·실험 완료 기록은 구분했다. 아래 간트차트는 직접 확인되는 주요 실행 기록을 표시한다.

| 중간보고서 기준 기간 | 수행 단계 | 최종 결과 및 확인 기록 |
|---|---|---|
| 10/28 | 기본 추적·데이터 분석 및 중간보고서 정리 | 30초 분석 결과 CSV·영상·보고서 기록 |
| 10/29~10/31 | 코드 이해·오류 사례 검토·중간 피드백 반영 | 선수 외 인물 포함과 추적 출력 통계의 한계를 정리 |
| 11/1~11/4 | 추가 영상 출처·개발/평가 구간 검토 | 중간 문서 수정 11/3 기록, 원본 추가 확보 완료는 후속 11/25 기록 |
| 11/5~11/9 | 영역 제한·추적 설정 비교 검토 | 최종적으로 프레임별 영역 필터와 고정 추적기 비교 구현, 11/25 결과 보존 |
| 11/10~11/13 | 평가 기준·오류 분석 검토 | 누락·ID 변경 정의를 마련하고 후속 파일럿 검수 수행. 계획했던 10초 사람 검수와 동일하지 않음 |
| 11/14~11/15 | 재현 경로·보고서 검토 | 중간 구현의 실행 조건·결과 해석과 최종 재현 경로로 연결 |
| 11/16~11/22 | 추가 영상 확보 추진 | 원본 3개 다운로드 완료는 11/25 실제 실행 기록으로 확인 |
| 11/23~11/26 | 필수 기능 마무리·피드백 반영 | 11/25 탐지 모듈 분리, 실제 파인튜닝·평가·검사 구현 및 파일럿 결과 |
| 11/27~11/30 | 설정 고정 평가·오류 수정 | 기존 동일 조건 결과 확인, 11/30 전체 영상 실행·테스트·제출 자료 정리 |
| 11/30 | 최종보고서·코드·실행 안내 정리 | 기존 12/1~12/2 완성 작업을 앞당겨 제출판 정리 |
| **12/1** | **발표자료·보고서 그림 보완 및 프로젝트 마감** | **발표자료 추가, Figure 1·TikZ 구조도 교체, 저장소 PR #1 병합** |

```mermaid
gantt
    title 실제 확인된 수행 기록 - 프로젝트 마감 12월 1일
    dateFormat YYYY-MM-DD
    axisFormat %m/%d
    section 중간 구현
    기본 추적 CSV 영상과 보고서 기록 :done, a1, 2026-10-28, 1d
    중간보고서 일정 문서 수정 :done, a2, 2026-11-03, 1d
    section 최종 실험
    원본 확보 라벨 검수와 모델 비교 :done, b1, 2026-11-25, 1d
    파인튜닝과 학습 갱신 오류 진단 :done, b2, 2026-11-25, 1d
    section 제출판 정리
    실행 경로 통합과 전체 영상 검증 :done, c1, 2026-11-30, 1d
    결과 분석 코드와 최종보고서 정리 :done, c2, 2026-11-30, 1d
    발표자료와 보고서 그림 보완 :done, c3, 2026-12-01, 1d
    프로젝트 마감 :milestone, deadline, 2026-12-01, 0d
```

# 9. 참고 문헌

- 논문 : Zhang 외, *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022. https://arxiv.org/abs/2110.06864
- 논문 : Aharon 외, *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022. https://arxiv.org/abs/2206.14651
- 논문 : Cui 외, *SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes*, ICCV 2023. https://arxiv.org/abs/2304.05170 (조사 자료, 실험 데이터로 사용하지 않음)
- 오픈소스 저장소 : Football Analysis Project. https://github.com/abdullahtarek/football_analysis
- 오픈소스·모델 문서 : Ultralytics YOLO11 / YOLOv8. https://docs.ultralytics.com/models/yolo11/ / https://docs.ultralytics.com/models/yolov8/
- 데이터·예제 : Roboflow sports soccer. https://github.com/roboflow/sports/tree/main/examples/soccer
- 원본 데이터 출처 : DFL Bundesliga Data Shootout. https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout
- 조사한 공개 GT 배포처 : https://github.com/MCG-NJU/SportsMOT / https://github.com/SoccerNet/sn-tracking
- 최종보고서 양식 : https://github.com/hsmu-jeongeun/computer-vision-practice/blob/main/project/final-report.md (2026-11-30 확인)
