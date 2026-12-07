# 재현 방법과 파일 읽는 순서

모든 명령은 캡스톤 프로젝트 루트에서 실행한다. 실험 데이터와 모델은 이 폴더 아래에만 기록한다. 선행 프로젝트의 정규화·모델 정의와 공개 체크포인트는 읽기 전용으로 재사용한다. 아래 명령에는 다운로드나 외부 학습 장비가 필요하지 않다.

```sh
dir=experiments/2026-11-07_overnight_bridge/temporal_labels
data_py=research/2026-09-22_plan_support/data/.venv/bin/python
ml_py=research/2026-09-22_plan_support/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
# A. 혼합20 날짜·표본 잠금, 고정 W46 교사와 OOF 적합, 동일 학생 학습과 모두 잠근 후 시험
"$data_py" -u "$dir/prepare.py"
"$ml_py" -u "$dir/linear.py"
sh "$dir/run_after_linear.sh"
"$ml_py" -u "$dir/brief.py"
"$ml_py" -u "$dir/verify.py"
# B. 실제 U/D 지불 1k·4k·16k (2시드), 공통 행과 구입 비용 기록
sh "$dir/run_paid.sh"
"$ml_py" -u "$dir/paid_labels/brief_paid.py"
# C. 실제 U/D 4k만 새 세 시드를 더해 5시드 짝비교
sh "$dir/run_paid_replication.sh"
# D. 2/3 고정, 11월의 재추출/2월 교체 대조
sh "$dir/run_swap.sh"
"$ml_py" -u "$dir/weight_audit.py"
"$ml_py" -u "$dir/brief.py"
```

- **A**의 data/manifest.json에는 원천 H5 SHA와 학습·시험 분리, 클래스 지지도, 필터 비용이 있다. 72개 모형은 freeze.json, 학습 및 OOF는 weights/, 원시 예측은 predictions/에 있다. scores.csv의 query는 모집단 빈도를 복원한 UTC 층화표본이다. common_all은 기존 공통 평가행, common_strict는 UTC와 PPI 노출도 통제한 공통 행이다.
- **B·C**는 실제 전체 서비스 입력으로 후보를 만든 뒤 정답을 구입한다. candidates.py가 읽는 H5 필드는 ID와 TIME_FIRST/LAST, PPI뿐이다. 구매 순서를 고정한 후 reveal.py가 그 좌표의 APP만 조회한다. 원래 두 시드에서 4k는 고정된 16k 순서의 첫 4k이며 해당 조건의 적합 코드는 인덱스가 4k 미만인 행만 사용한다. 신규 세 시드는 실제 구매도 4k에서 끝낸다. 순서별 SHA는 ordering.json에 있다.
- **D**는 기존 결과를 보고 추가한 설명 실험이다. 비교 A는 1월 cutoff의 4k 모델 그대로, N/F는 12·1월 행과 학습 인덱스까지 보존한 새 모델이다. 11월 N과 2월 F의 같은 서비스별 비교로 데이터 월과 단순 재추출을 구별한다.
- A~D의 영문 원천 서비스 코드는 유지한다. 상대적 변화율(%)과 점수 차이(%p)를 섞지 않는다. 서로 다른 A~D 표의 마스크와 모집단은 별도로 고정되어 있어 각 표 안에서 같은 행으로 짝비교한다. 논문에는 과제 적합에 들어간 고유 라벨·후보 분류를 위해 읽은 라벨·공개 사전학습·평가용 정답을 구별한다.
