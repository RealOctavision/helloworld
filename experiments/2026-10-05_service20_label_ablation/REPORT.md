# 서비스 수·라벨·독립 소형 모델 비교 결과

완료한 고정 실험 216개. 수치는 3개 seed의 2025년 3월 macro-F1 평균 ± 표준편차(%).
3월은 이전 프로젝트에서 이미 관찰한 월이므로, 완전히 새로운 최종 테스트가 아닌 시간차 재평가이다.

| 구성 | 패킷 | 선생 | A | B | C | D | E | S: 완전 독립 | L: 소량 정답 독립 | P: 소량 정답 사전학습 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference6 | 5 | 87.97 ± 0.44 | 81.64 ± 1.40 | 86.03 ± 1.29 | 81.88 ± 2.02 | 87.29 ± 0.60 | 87.32 ± 1.01 | 81.32 ± 2.52 | 72.26 ± 4.84 | 75.98 ± 0.46 |
| reference6 | 30 | 97.02 ± 0.85 | 91.90 ± 0.56 | 88.05 ± 2.31 | 92.52 ± 0.72 | 89.82 ± 2.19 | 89.26 ± 2.29 | 89.45 ± 1.03 | 81.80 ± 1.37 | 86.52 ± 1.65 |
| diverse15 | 5 | 75.43 ± 1.56 | 63.47 ± 0.98 | 69.76 ± 0.19 | 67.23 ± 0.37 | 73.42 ± 0.60 | 71.99 ± 0.34 | 67.27 ± 2.49 | 54.38 ± 1.49 | 52.56 ± 1.20 |
| diverse15 | 30 | 89.31 ± 0.80 | 70.85 ± 0.91 | 75.10 ± 0.62 | 71.62 ± 1.13 | 75.66 ± 1.07 | 75.69 ± 1.09 | 73.44 ± 1.26 | 60.00 ± 3.44 | 58.72 ± 0.76 |
| diverse20 | 5 | 67.41 ± 1.23 | 56.91 ± 1.24 | 61.87 ± 1.09 | 59.22 ± 0.48 | 64.75 ± 1.54 | 63.78 ± 0.65 | 59.44 ± 1.07 | 46.53 ± 1.77 | 43.28 ± 1.55 |
| diverse20 | 30 | 83.84 ± 1.71 | 64.02 ± 1.75 | 69.86 ± 1.06 | 63.37 ± 2.01 | 71.15 ± 0.77 | 71.04 ± 0.51 | 67.37 ± 2.00 | 55.17 ± 3.10 | 53.04 ± 2.65 |
| google20 | 5 | 39.96 ± 1.65 | 33.18 ± 1.10 | 36.19 ± 0.36 | 35.30 ± 0.70 | 39.17 ± 0.22 | 37.86 ± 0.96 | 33.16 ± 0.52 | 25.07 ± 2.10 | 23.82 ± 1.35 |
| google20 | 30 | 65.98 ± 1.25 | 44.86 ± 0.47 | 51.80 ± 1.31 | 43.77 ± 1.54 | 52.26 ± 1.25 | 53.01 ± 1.31 | 47.65 ± 0.13 | 33.62 ± 1.29 | 29.86 ± 2.29 |

A~E는 동일한 사전학습 패킷 임베딩 초기값을 사용한다. S/L은 모든 학습 가중치를 무작위로 초기화한다.
정답이 있는 행은 입력 특징으로 정답을 전달하지 않고 손실 계산의 목표값으로만 사용한다.
상세 서비스별 F1·혼동행렬, 공통 6개 서비스 성능, 구글 내부 오분류율과 paired 차이는 readout.json에 저장한다.

조건과 해석상의 제한:

- diverse15 contains 14 single-provider categories and a five-provider DoH aggregate, not 15 strictly independent vendors
- diverse20 adds five Facebook/Microsoft sibling categories to diverse15; Google subdivision appears only in google20
- Class cohorts are different tasks, not a causal isolation of provider similarity
- Benchmark curator uses known class membership for identical balanced input selection in all arms; A/B hide extra labels only during optimization, not a strict end-to-end annotation-cost claim
- Classes/sample counts fixed from January/February availability before new model scores
- Macro-F1 and per-class confusion are primary; shared-six-service performance is reported across all four tasks
- Same input IDs for 5/30 packets; unique first-five-packet input/label pairs; cross-label ambiguities retained
- February and March exclude first-five-packet matches from earlier months, a conditional novel-input cohort
- March has been studied in prior project work; this is retrospective temporal evaluation, not a globally untouched final test
- All arms match occurrences and updates within a cohort; compute grows with class count
- 200 unique rows/class is lower than previous 800-row experiments because minor services lack support
- Every selected row repeated eight times; manual rows retain GT in every arm
- Fixed architecture and inherited hyperparameters are a benchmark, not a guarantee of each method best possible performance
- MPS is not bitwise deterministic
