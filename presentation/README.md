# 최종 발표자료

| 파일 | 내용 |
|---|---|
| `football_tracking_final.pptx` | 발표 슬라이드: 본문 12장, 부록 4장(A 전체 지표, B 학습 실험 기록, C 시연 영상 정지 화면, D 참고 문헌). 발표자 노트와 `assets/final/demo_30s.mp4` 시연 영상 포함 |
| `football_tracking_final.pdf` | PDF 미리보기 (LibreOffice 렌더, 영상은 정지 화면으로 표시) |
| `presentation_script.md` | 발표 대본: 슬라이드별 대본·시간 배분(약 7분), 부록 사용 안내, 예상 질문 10개와 답변 |
| `review.md` | 수치·주장·디자인·발표 검수 결과표와 아직 확인하지 못한 항목 |

- 슬라이드의 모든 수치는 `results/final/`, `experiments/manual-pilot/`의 CSV·JSON과 대조했다.
- 평가는 AI 시각 검수 파일럿 라벨 10프레임(0.4초)에 대한 탐색적 결과이며, 전체 2,250프레임 처리는 기능 검증이다.
- 2026-11-30 `python -m pytest -q` 재실행 결과 22 passed (소프트웨어 검증이며 모델 정확도 근거가 아님).
