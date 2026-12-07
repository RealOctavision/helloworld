# 혼합20 압축 실험 실행·복원

저장소 루트의 Python 환경은 `research/2026-09-22_plan_support/.venv/bin/python`을 사용했다. PyTorch CPU 1스레드, NNPACK 비활성이다. 확장 교사·이전 학생의 가중치와 2024–2025 canonical PPI가 로컬에 있는 환경 기준이다. 학습자료 및 출력 참조는 [공통 경로](shared.py)와 [fit·선택 자료 명세](audit/sources.csv)에 있다. 프로젝트 밖으로 데이터를 보내는 단계는 없다.

## 학습·선택·채점 순서

아래에서 `E=experiments/2026-11-07_overnight_bridge/compact`, `PY=research/2026-09-22_plan_support/.venv/bin/python`이다. 같은 코드·자료에서는 이미 저장한 체크포인트를 SHA-256으로 대조한다. 완전히 새 독립 반복은 원 자료를 읽기 전용으로 둔 별도 실험 디렉터리에서 수행한다.

1. 인접 `kd/cache/targets_s301.npz`와 `targets_s302.npz`는 고정 교사의 20차원 확률·ID·정답·학습월이다. [해당 생성 코드](../kd/cache_targets.py)에서 복원한다. 각 학생 실행에서 원래 fit 행의 ID·정답·월 순서와 일치하는지 전행 대조한다.
2. `$PY $E/overlap.py`로 양 시드 학교/Q1/다월의 학습·선택 노출을 검사한다. 시간-라벨 연구의 학습 ID 및 공통 UTC 경계는 [인접 시간축 연구](../temporal_labels/PROTOCOL.md)의 산출물을 사용한다.
3. `$PY $E/train.py prefix2`, 이어 `rank227`, `rank139`를 실행한다. 각 실행은 301·302에서 정답만/강한 교사 확률을 함께 쓰는 방법을 같은 순서로 학습한다. `$PY $E/selection.py base`가 역사월과 3월만 사용해 기본 대표 및 후속 발동을 잠근다.
4. `$PY $E/residual.py`는 [개발자료 발동 규약](ESCALATION.md)을 따르고, `$PY $E/tiny.py`는 [별도 극소형 연구](TINY.md)를 수행한다. `$PY $E/selection.py final`로 주 대표·절제군·극소형을 해시와 함께 잠근다. `$PY $E/early_gate.py lock`은 확률 문턱을 7·11·3월 자료로만 잠근다.
5. `$PY $E/benchmark.py`로 상태 패키지를 만들고 원래 모델과 복원 모델의 확률·예측을 확인한다. `$PY $E/evaluate.py`와 `$PY $E/evaluate.py --summarize`가 4월/5월/S 원래 행, 양 시드 이전 노출 공통 제외, 추가 모든 실험노출 제외, XS의 양 끝 UTC 동일월 민감도를 작성한다.
6. `$PY $E/prefix_eval.py`와 `$PY $E/early_gate.py confirm`은 같은 가중치에 10/20/30패킷과 1초 제한을 적용한다. `$PY $E/restarts.py fit` 및 `confirm`이 2개 교사×최종단 5개 최적화 시드의 결과를 작성한다.
7. [조건부 두 인코더](DUAL_CONDITION.md)와 [기존 초소형 복구](TINY_RECOVERY.md)는 각각 `dual_repair.py train` → `dual_repair.py confirm`, `tiny_recovery.py train` → `tiny_recovery.py confirm` 순서다. 두 인코더 첫 실행은 `dual.py train`으로 시작·인코더를 저장한 뒤, 읽기층 학습 전 공유 정규화 함수가 902차원만 처리해 중지됐다. [수정 기록](dual/normalization_repair.json)과 [재실행 코드](dual_repair.py)에 같은 fit 평균·분산을 2,524차원에서 계산하는 수정 및 검산을 남겼다. 복원할 때는 시작 영수증과 이미 검산한 인코더를 보존한다. `start.json`, `skipped.json` 또는 `partial_budget.json`으로 그 시간 안에 실행된 범위를 판정한다. 새 학습을 수행할 때 현재 날짜를 원 실행일로 가장하지 말고 새 날짜·설계를 기록한다.
8. `$PY $E/cost_recheck.py`로 모델과 시드의 실행순서를 함께 무작위화한 지연을 기록한다. `$PY $E/conditional_prefix.py`는 사전에 고정된 10/20/30개 및 1초 정책을 두 조건부 모델에도 적용한다. `$PY $E/final_audit.py`는 가중치에서 다시 만든 결정, 원래 점수의 독립 집계, 정확히 같은 행의 이전 노출·날짜 재표집 민감도를 검사한다. `$PY $E/report.py`와 `$PY $E/choices.py`는 완료한 수치를 [한국어 결과](RESULTS.md)와 [배포용 비교표](STUDENT_CHOICES.md)에 반영한다. 비교표는 인접 실험의 교사·학생 수치도 읽으므로 마지막에 다시 생성한다.
9. `$PY $E/serving_latency.py`로 실제 시연용 `student_support/portable/student_{seed}.pt`와 확장 교사 ZIP·동결 보정기 전체의 단건 추론을 따로 잰다. 개발 입력 한 건에서 두 모델 모두 일반 최고점과 보정 최고점 서비스 ID를 동시에 내보낸다. 실제 배포 지연 측정이 끝나면 `report.py`와 `choices.py`를 갱신한다.

## 저장된 모델로 예측하기

다음 예시는 루트에서 실행한다. Python 코드·모델 클래스·서비스 목록·네이티브 기능 변환 등 공용 런타임은 기존 프로젝트를 사용하며, `deployment/*.pt`는 실제 추론 가중치와 고정 상수를 포함한다. *py 파일 하나와 가중치만 옮기고 나머지 가상환경을 생략하는 배포 패키지*는 별도 작업이다. 공개 원재료의 재배포 범위는 원 라이선스를 따른다.

```python
from pathlib import Path
import sys
import numpy as np
import torch

study = Path("experiments/2026-11-07_overnight_bridge/compact")
sys.path.insert(0, str(study.resolve()))
from shared import setup
from benchmark import load_package

setup()
student = load_package(study / "deployment/representative_s301.pt")
teacher = load_package(study / "deployment/teacher_s301.pt")
source = Path("side_experiments/2026-11-05_temporal_robustness/mixed20/val_202503.npz")
with np.load(source) as batch:
    ppi = batch["X"][:8].astype("float32")
with torch.inference_mode():
    student_prob = student(torch.from_numpy(ppi)).softmax(1).numpy()
teacher_prob = teacher.prob(ppi)
assert student_prob.shape == teacher_prob.shape == (8, 20)
print(student_prob.argmax(1), teacher_prob.argmax(1))
```

각 단건 입력은 `[3,30]`이며 열 하나가 패킷 하나다. 첫 행은 직전 패킷과의 정수 밀리초 차이(첫 패킷 0), 둘째는 ±1 방향, 셋째는 전송 페이로드 바이트 크기다. 뒤쪽 패딩은 세 채널 모두 0이다. 원자료 canonical 과정에서 간격은 0~65,000, 실제 패킷 크기는 1~1,500으로 제한했다. 첫 1초는 첫 패킷부터 간격을 누적해 계산하고 정확히 1,000ms 도착도 포함한다. Linux/macOS CPU 및 설치한 모델/네이티브 라이브러리에 따라 실측 속도는 달라진다. [CESNET 공식 PPI 자료 사양](https://raw.githubusercontent.com/CESNET/cesnet-datazoo/main/docs/features.md)
