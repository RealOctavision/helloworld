# 재생 방법

루트에서 아래 순서로 실행한다. 입력 원천은 2022년 10월 자료가 아니라 2022년 11월 W47의 보관 표본이다. 10월은 이 프로젝트가 표본을 만들고 이미 분석했던 작업 시점이다. 네트워크 접속 없이 저장한 40MB 아카이브와 기존 원천·가중치만 검증한다.

```sh
d=experiments/2026-11-07_overnight_bridge/earlier_release_only
py=research/2026-09-22_plan_support/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
# 첫 실행에서만 잠금 기록 신규 생성. 이미 존재하는 lock은 재생 시 유지.
if test ! -f "$d/lock.json"; then "$py" -u "$d/lock.py"; fi
sh "$d/run_models.sh"
"$py" -u "$d/exposure.py"
"$py" -u "$d/score.py"
"$py" -u "$d/report.py"
"$py" -u "$d/rule_sensitivity.py"
"$py" -u "$d/report.py"  # 후속 분해 표 링크도 포함
```

8개 모델은 각자의 과거 파이썬 import 환경을 격리한 별도 **순차 프로세스**에서 저장된 파일을 읽는다. 혼합20 교사와 학생은 원 probability의 argmax와 고정된 자연 보정 효용의 argmax를 모두 저장한다. all53은 추론에서 53출력을 모두 열어 둔 원 argmax를 저장한다. 원 source_id 순서를 검증한 pred*.npz와 SHA를 묶고 이후 마스크·측정을 적용한다. 순차 모델 실행과 중복검사 파일 생성은 서로 다른 단계이므로 W47 라벨이나 중복 수로 가중치를 고르지 않는다.
