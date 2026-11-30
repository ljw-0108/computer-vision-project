# 저장소 실제 상태 — 2026-11-25 점검

> 상태 업데이트: 아래는 환경 게시 전의 점검·계획 또는 초기 시도 기록이다. 이후 원본 3개 다운로드와 실제 소량 파인튜닝을 진행했다. 현재 결과와 한계는 [실제 파인튜닝 파일럿](FINETUNING_PILOT.md)을 따른다. 성능 개선에는 실패했다.
점검 시작 HEAD: `207c452` (`Update project timeline and task descriptions`). 시작 시 작업 트리는 깨끗했고 `AGENTS.md`는 없었다. 아래의 **기존 상태**와 이번에 추가한 기능을 구분한다.

## 기존 구현과 실행 방법

| 파일 | 확인한 실제 역할 |
|---|---|
| `football_midterm/analyze.py` | `YOLO.model.track`으로 사람 탐지와 ByteTrack/BoT-SORT를 순차 실행. CSV·결과 영상·ID별 통계·화면 경로/히트맵 생성 |
| `football_midterm/query_track.py` | 저장 CSV에서 ID와 시간 범위를 선택하고 화면 좌표 그래프 생성 |
| `football_midterm/render_evidence.py` | 원본+CSV로 ID 표시 영상을 FFmpeg로 재렌더링 |
| `football_midterm/results/` | 두 추적기의 기존 결과 CSV, 4개 대표 프레임, 영상·그래프·메타데이터 |
| `football_midterm/results/first_frame.jpg` | 오버레이 없는 첫 프레임. 이번 실제 모델 연결 확인에만 사용 |
| `mid_report.md`, 제안서, 참고 보고서 | 프로젝트 목표·한계·당시 실행 방법 기록. 계획 항목을 완료 실적으로 간주하지 않음 |

기존 실행 위치는 `football_midterm/`이다.

```bash
cd football_midterm
../.venv/bin/python analyze.py --video data/sample.mp4 --weights ../local/weights/yolo11s.pt --output ../local/legacy-rerun
# 전체 실행 대신 --limit 50으로 연결 확인 가능
../.venv/bin/python query_track.py --id 11 --start 0 --end 10 --output ../local/selected
```

`analyze.py`의 기본 `results` 출력은 기존 결과를 덮어쓰므로 새 폴더를 지정한다. 기존 메타데이터 기록은 아래와 같으며 **이번에 30초 전체 영상을 재실행한 수치가 아니다.**

- 원본: 1920×1080, 25 FPS, 750프레임, 30초, 20,341,580바이트.
- 원본 SHA256: `077985a55b61fe2ca413221c082711655b7ba736a3bbd8ff97b4dfc0e5b03c57`.
- 모델: COCO YOLO11s, `person=0`, `imgsz=640`, `conf=0.1`, NMS IoU=0.7, CPU, 프레임 생략 없음.
- ByteTrack: 17,455행, 고유 ID 152개. BoT-SORT: 17,809행, 고유 ID 115개.
- 이 ID 수, 공백 수, 관측 시간은 **출력 통계**다. 선수 수·미탐지율·ID 변경 횟수·추적 정확도가 아니다.

## 원본·라벨·학습 상태

작업 공간 전체에서 확인한 결과, 기존 원본 `sample.mp4`, YOLO 가중치, 선수 박스/실제 ID 정답, train/val/test 분할, 학습 코드·파인튜닝 가중치·정답 기반 평가 코드는 없었다. MP4 2개는 이미 박스와 글자가 그려진 `tracking_preview.mp4`였다. 이 영상을 원본 대신 재학습·평가에 사용하지 않았다. 기존 `positions.csv` 역시 모델 출력이며 정답이 아니다.

기존 공개 영상 출처는 [Football Analysis Project](https://github.com/abdullahtarek/football_analysis)의 [Sample input video](https://drive.google.com/file/d/1t6agoqggZKx6thamUuPAIdN_1zR9v9S_/view)다. 현재 인스턴스에서 Drive 요청은 프록시 CONNECT 403으로 차단되었다. 두 다운로드 도메인을 설정 초안에 추가했으나, 초안 저장은 런타임 적용이나 게시 완료를 의미하지 않는다.

사용자는 별도 영상이 없다고 답했다. 따라서 당장의 범위는 **단일 공개 영상의 시간 구간 분할 예비 실험**이다. 서로 다른 구간이라도 같은 경기·카메라이므로 독립 경기 평가나 일반화 성능으로 표현할 수 없다.

## 이번 추가 구현

`football_final/`에 원본 프레임 추출, 오프라인 라벨 편집기, 검수/데이터 누수 검사, 3클래스 파인튜닝, 탐지 모듈 교체와 영역 필터, 동일 조건 실행, IoU 기반 정답 평가, 오류 이미지·ID 연결 기록·비교 그래프를 추가했다. 기존 중간 실험은 보존했다. 실행 절차는 `football_final/README.md`, 검증 증거와 한계는 `docs/VALIDATION.md`를 참고한다.
