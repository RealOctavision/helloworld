# 혼합20 3블록 실험 재현 방법

이 폴더는 훈련 결과와 모델 선택을 포함한다. 원 파일의 SHA-256이 선택의 근거이므로 결과가 들어있는 폴더에 학습 스크립트를 재실행하면 기존 잠금에서 중단되도록 했다. 기존 결과를 검토할 때는 잠금을 유지한다. 처음부터 재생할 때는 프로젝트와 과거 데이터 경로를 유지한 별도 프로젝트 복사본에 이 폴더의 스크립트·프로토콜을 옮기고 새 출력 경로를 사용한다. 기존 보관본을 수정하지 않는다.

## 입력과 계산

1. 저장소의 연구 Python은 `research/2026-09-22_plan_support/.venv/bin/python`이다. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`와 torch CPU 1스레드·NNPACK 비활성을 사용했다. 데이터 및 공식 과거 선택은 `side_experiments/2026-11-05_temporal_robustness/mixed20/`와 그 상위의 `data_manifest.json`, `protocol.json`에 있다.
2. `cache_targets.py`가 시드 301,302의 훈련 116,058행을 읽는다. 순서는 recent, 202406, 202408, 202410이다. 각 행의 y/ID/월을 대조하고, 선택된 실제 다월 하이브리드 교사 soft 확률과 미세조정 CNN 3번째 블록 위치표상을 `cache/`에 저장한다. 블록별 매번 고르게 고른 32개를 실제 모델 순전파와 비교한다. 일부 과거 feature는 저정밀 캐시이므로 검증 오차와 SHA를 `receipt_s*.json`에 보관했다.
3. 원 두 시드 학습 당시 `train.py`의 바이트 단위 복사본은 `provenance/train_original.py`다. 처음 재생할 때 이 파일의 내용을 `kd/train.py`에 두고 `train.py → lock_dev.py` 순으로 실행하면 원본 해시의 물리적 위치가 재현된다. 실제 사용한 학습은 3가지 손실 각각 1,500회다. 잠금 후 현재 `train.py`로 바꾼 차이는 마지막 난수·파일 목적지 지정과 재학습 파일 보호이고 학습 연산은 동일하다. 정책 A/B/C 기록 및 개발 배포 판정은 `lock.json`에 있다.
4. `crossed/run.py → crossed/lock.py`로 교사·부모 시드 2개 × 최종 학습 난수 5개 × 손실 3개의 체크포인트를 생성·검증한다. 원 대각선 6개는 재활용하고 추가로 24개를 학습한다. 동일 셀의 세 손실이 미니배치, 증강한 실입력, dropout RNG 각 바이트 SHA를 공유해야 잠긴다. 상대 L2·최대절댓값과 실제 예측 불일치로 과거 2스레드 보관 모델과 이번 B 재현을 따로 비교한다.
5. `representations/fit.py`가 학생 내부표현에 직접 접근하는 추가 가설을 훈련한다. 2개 출발점 각각 4개 입력조합 × 2개 손실의 별도 head를 3,000회 훈련한다. 매 조건에 균등한 3개 step × 3개 잔차강도 후보와 고정 비교점(1,500,0.5)을 제공한다. 미사용 입력군을 표준화 후 0으로 만들어 동일 규모와 동일 학습예산을 유지한다. 네 방법 모두 이미 정한 학습행만 더 사용한다. 7·11·3월 개발에서 한 설정을 결정하고 `representations/lock.json`에 전체 후보 SHA와 검증 점수를 보관한다.
6. 모든 학습·선택이 잠긴 뒤 `confirm.py → representations/assess.py → representations/benchmark.py → crossed/score.py → strict_audit.py → weight_audit.py`를 순차 실행한다. 훈련되지 않은 모델을 시험으로 고르는 경로가 없다. 9월 strict, 12월 raw, 4·5월 공통 reference, S May의 경로·SHA는 `confirm.py`가 source 확인 잠금과 대조한다. 4·5월 reference는 각 행의 날짜를 원 학교 준비물에서 ID 순서로 대조한다. S는 동일 CESNET의 다른 표집이고, 독립기관의 현장 테스트와 구분한다.
7. 4·5월 및 S에서는 3블록·다월 교사 301+302 훈련·선택행과의 canonical 패킷 정보 또는 ID 일치를 제거해 민감도를 다시 측정한다. 공통 감사는 `../compact/audit/ready.json`, 조인 결과는 `strict_sensitivity.csv`다. 원 행 빈도 분포에 대해 제시한 점수와 이 감도를 따로 표시한다.

## 지표 읽기

- `natural`은 각 서비스 F1을 단순평균한 일반 Macro-F1이다. 클래스별 역추출 설계가 있는 9·12월 및 S는 먼저 모집단 빈도로 혼동행렬을 복구한다. `uniform`은 그 혼동행렬의 실제 서비스별 총량을 똑같게 만든 뒤 각 서비스 F1을 평균한다. 샘플 전체 정확도와 둘은 다른 수치다. CSV는 모두 100점 단위이며 paired 차이는 퍼센트포인트다. 개발 잠금 원 JSON만 F1 분수(0–1)를 보관한다.
- `teacher−student` 양수는 교사 우위다. `KD−CE` 양수는 같은 입력·같은 출발 학생 마지막 단계에서 교사 확률이 이득이라는 뜻이다. A의 출발 학생도 그 전에 증류되었기 때문에 전체 생애의 증류 유무는 비교하지 않는다. 신규 힌트는 교사의 한 분기 한 층만 사용했다. 한 가지 힌트 가설 실패를 중간증류 전체 실패로 해석할 수 없다.
- `crossed/results/pooled.csv`의 both는 2개 서로 다른 훈련 소스(교사·학생·최근 표본이 함께 다름) 각각에서 5개의 최종 난수 시드 평균을 동일하게 합친 값이다. 원 2개 초기사례, 5개 난수, 10개 셀과 30개 체크포인트를 독립 교사 10개 또는 독립 평가 월 10개로 바꾸어 읽으면 안 된다. 날짜 구간은 흐름 단위 IID 대신 관측 날짜를 2,000번 함께 재추출하여 계산했으며 두 교사·관측 월에 조건부다.
- 3블록 원 학생 443,528개와 추가 읽기층 학생 461,236개를 같은 다월 교사 2,547,814 신경망 계수와 비교한다. 교사의 고정 투영계수 36,864와 트리 301에서 5,200개·302에서 3,400개, 두 모델의 실제 버퍼·가중치 파일·측정 처리시간에 유의한다. 원 중간발표 695,593개 교사 대비 예산 139,118개는 별도 질문이다.
- `results/confusions.npz`와 `representations/results/confusions.npz`는 원시 표본에서 행=정답, 열=예측 순 혼동행렬을 저장한다. 같은 팩의 `services`에는 정확한 서비스 순서가 들어 있다. `scores.csv`, `services.csv`, `paired.csv`/`effects.csv`, `day_sensitivity.csv` 및 raw hard prediction bank로 다른 서비스·지표를 재계산할 수 있다. 재표집 평가에서 CSV의 FP 표본 개수와 가중 정밀도를 구별한다.

## 외부 평가에 사용하기

새 Python 프로세스에서 `kd/`를 `sys.path` 맨 앞에 둔 뒤 `from frozen_kd import load_student, predict`를 가져온다. `load_student(source_seed=301,training_seed=301,method="selected")`에서 평가할 체크포인트를 읽고 `predict(model,X)`를 호출한다. X는 float32 `[N,3,30]`, 채널 간격·방향·크기 순이며 원데이터와 같은 단위와 0 패딩을 쓴다. 원 두 시드와 교차한 301…305를 지원한다. `method`에 CE, KD, hint 또는 archive를 지정하면 고정 대조를 직접 부를 수 있다. `representations/`를 앞에 둔 별도 프로세스의 `from repr_model import load_representation, predict`도 같은 형식을 받으며 `load_representation(301,"selected")`가 검증에서 한 번 고른 확장 학생을 반환한다. 외부에서 사용한 원 20개 클래스 순서는 `side_experiments/2026-11-05_temporal_robustness/protocol.json`의 `cohorts.mixed20.classes`이다.

추가 진단 순서는 `verify_soft_bank.py`(두 교사의 전체 232만개 확률씩 재검산), `reproduce_two_threads.py`(과거 원 코드의 2스레드 복원), `weights/rollback/intervene.py`(원 부모와 KD 사이 단일 블록 교체)이다. 원 코드 복원의 실제 600/1,500회 저장과 보간 파일이 `provenance/two_threads/mixed20/`에 남는다. 원 체크포인트의 SHA와 비교한다. 추가 champion 교사 실험은 검증 파일들의 새 복사본에서 `champion_transfer/cache_new.py → fit_pair.py → confirm_transfer.py`로 실행했다. `confirm_transfer.py` 후반은 중복된 비싼 교사 추론을 피하기 위해 이미 예약된 교사 팀의 공식 파일을 기다리고 원 행 및 SHA로 조인한다. 새 학생 가중치는 `champion_transfer/frozen_transfer.py`의 `load_student(seed,method)`, `predict(model,x)`로 부른다. `method`는 `selected`, `B`, `Bprime`, `M_old`, `M_new`다.

새 전체 봉인 S4월과 기존 S5월, 별도 XS 4/5월의 조건부 혼동/서비스 빈도 분해는 `../review/drift_explain/`에 별도 있다. 이 계산은 모델을 다시 맞추지 않고 두 달의 실제 측정치·조사 가중·ID를 사용한다.
