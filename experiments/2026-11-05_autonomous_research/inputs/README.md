# 2026-11-05 E2/E1 고정 입력

`../data.py`로 생성했다. 원본 HDF5·기존 Q1·기존 평가 파일은 수정하지 않았다. 새 학습이나 다운로드는 하지 않았다.

## E2: 최근성 대 시간 분산

- 클래스 순서: `manifest.json.classes`, 기존 `google_only20`과 동일한20개.
- `e2_january_s401/s402.npz`, `e2_march_s401/s402.npz`, `e2_q1mix_s401/s402.npz`.
- 각3,847행: Hangouts47개, 다른19서비스는각200개. 세기간·두seed의 클래스별 개수 동일. 부족분 복제 없음.
- Q1 혼합은 서비스별 가용 범위 안에서 월 균등: 보통1월67/2월67/3월66, Hangouts는24/0/23.
- 각 기간 안의 라벨만 사용해 정확 PPI 중복을 축약하고 교차 라벨 충돌을 격리했다. 따라서1월 단독은3월 라벨 정제를 사용하지 않는다. 시점별 정제 정보 차이도 포함한 비교다.
- 공통 검증 `e2_validation_march_late.npz`: 자연 빈도55,089행. 20서비스 모두 존재하며 Hangouts25개.
- 실제 절대시각을 검사했다: 모든 학습의 TIME_LAST는 검증의 최소 TIME_FIRST인2025-03-25 00:00 UTC보다 작다. 원본 source-table 날짜와 UTC 경계가 달라 학습 일부의 원본 day가3월25일일 수 있으나 절대시각 순서는 지켜진다.
- train/validation ID와 canonical PPI 교차0, 각 훈련 내부 정확 PPI 고유성 확인. 이전 평가·검증 입력의 ID/PPI도 훈련에서 제외했다.
- 점수를 보지 않은 입력 배제지만, 이미 확보한4·5월 PPI를 사용한 후향적 분리다. 새 blind test를 만든 것은 아니다.

## E1: 기존 Q1 모델의 자연 빈도 보정

기존 Q1 seed301/302의 실제 학습 ID·PPI 합집합, 기존 검증, 기존 세과제의 모든 평가 ID·PPI를 제외했다. label별 quota는 사용하지 않았다.

| 파일 | 실제 행 수 | sampling 이전 가용행 | 시간 범위 |
| --- | ---: | ---: | --- |
| `e1_natural_fit_pre0325.npz` | 100,000 | 711,924 | TIME_LAST<3월25일00UTC |
| `e1_natural_tune_0325_0328.npz` | 31,081 | 31,081 | 원본3월25~28일 및 절대시각25~29일 |
| `e1_natural_holdout_0329_0331.npz` | 16,223 | 16,223 | 원본3월29~31일 및 절대시각29일~4월1일 |

fit는 라벨과 무관한 균등 flow 비복원 추출이며 tune/holdout은 전부 사용한다. 같은 canonical PPI가 다른 블록에 나타나면 후반 블록의 자연 반복을 보존하고 앞선 블록에서 그룹 전체를 제외했다. 블록 사이 ID/PPI 교차0과 실제 시각 순서를 검사했다.

**희소 서비스 한계:** Hangouts는 fit/tune/holdout=1/1/0개, Photos26/5/5개, Drive51/16/5개다. 원래20클래스 기준 점수와 support/present-class 점수를 구분해야 한다. 희소 서비스를 채우려고 oversampling하지 않았다. sample 이전의 전체 eligible class counts는 `manifest.json.e1.blocks_before_subsampling`에 있다. prior는 표본100k 대신 이 모집단 counts에서 계산할 수 있다.

이 prior는 **제외 규칙을 만족한 flow의 조건부 prior**다. 원본 Q1 prior와 배포 prior를 동일시하면 안 된다. 비교용 원본 Q1 counts도 manifest에 있다. 기존 Q1 모델이3월31일까지 학습했으므로, 이 세블록은 모델보다 미래인 새 평가가 아니라 기록·정확 PPI가 분리된 후향 보정이다.

## 스키마·검사

모든 입력은 `X:float32[N,3,30]`(IPT ms, DIR, SIZE bytes의 canonical raw값), `y:int64`, `id:int64`, `day:int32`, `month:int32`, `time_first/time_last:float64`다. padding은 DIR=0 및 세채널0이다. SNI·IP·CID는 입력에 포함하지 않았다.

- `manifest.json`: 클래스 순서·실제 지원수·기간·정제·SHA256·한계.
- `verification.json`:10개 입력의 SHA/타입, 감사 원본 ID→APP 라벨·day 대응,15개 분리·시간검사 통과.
- `evaluation_202501_days.npz`, `evaluation_202504_days.npz`, `evaluation_202505_days.npz`: 기존 Google20 평가 예측 순서와 같은 ID의 원본 source-table day. UTC 날짜로 바꾼 값이 아니다.
- `evaluation_days_manifest.json`: 위 day mapping의 SHA와 원본 평가 순서 출처.

정제·예산·검증 선택 조건은 학습 runner의 protocol과 함께 해석한다. 서로 다른 E1/E2 연구가 같은 개발 flow를 공유할 수 있으며 독립 반복 연구가 아니다.
