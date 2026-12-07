# 교사 실험 재현·추론

저장소 루트에서 실행한다. 기존 모델과 자료는 절대로 수정하지 않는다. scripts는 이 teacher 폴더 안에서 새 결과를 생성한다. Mac 로컬 CPU에서 BLAS·PyTorch 스레드 수를 1로 고정했다. HDF5 읽기만 해당 프로젝트의 별도 data/.venv를 사용하며 스크립트가 자동으로 전환한다. 기존 선택 파일을 다른 프로토콜/코드로 덮어쓰지 않도록 잠금 해시를 확인한다.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
tp=experiments/2026-11-07_overnight_bridge/teacher
py=research/2026-09-22_plan_support/.venv/bin/python
"$py" "$tp/drive.py" matrix prepare
"$py" "$tp/drive.py" replicates prepare
"$py" "$tp/drive.py" march_only prepare
"$py" -u "$tp/drive.py" matrix fit
"$py" -u "$tp/drive.py" retrieval fit
"$py" -u "$tp/drive.py" extended_data
"$py" -u "$tp/drive.py" extended fit
"$py" -u "$tp/drive.py" replicates fit
"$py" -u "$tp/drive.py" march_only fit
"$py" -u "$tp/drive.py" overlap
"$py" -u "$tp/drive.py" retrieval test
"$py" -u "$tp/drive.py" extended test
"$py" -u "$tp/drive.py" evaluate
"$py" -u "$tp/drive.py" replicates test
"$py" -u "$tp/drive.py" march_only test
"$py" -u "$tp/drive.py" analyze matrix
"$py" -u "$tp/drive.py" analyze retrieval
"$py" -u "$tp/drive.py" analyze extended
"$py" -u "$tp/drive.py" weight_audit
"$py" -u "$tp/drive.py" historical
"$py" -u "$tp/drive.py" resources
"$py" -u "$tp/drive.py" service_effects
```

`matrix_lock.json`, `replicate/matrix_lock.json`, `march/matrix_lock.json`은 각각 8·12·5개의 학습 조합과 각 3개 readout의 실제 파일에 연결된다. `extended/champion_lock.json`에 3월 기준으로 고른 최고 교사와 모든 대조가 들어 있다. 원 135,421개 overflow 데이터와 확장 자료는 동일 행이 겹치는 중첩 설계다. 파일을 합산해 고유 샘플 수라고 부르지 않는다.

```python
from pathlib import Path
import sys
tp = Path("experiments/2026-11-07_overnight_bridge/teacher").resolve()
sys.path.insert(0, str(tp))
import matrix
import drive
drive.bind()
from extended import Teacher

matrix.setup()
teacher = Teacher(301, family="champion")  # 302도 별도 학습 모델
baseline = Teacher(301, family="baseline")
p = teacher.prob(X)  # [N, 3, 30], float32 또는 정수: IAT 밀리초, 방향 ±1, UDP payload bytes
pred = p.argmax(1)
```

입력이 짧으면 뒤를 0으로 패딩하고, canonical 코드로 유효 패킷 크기 1~1500·IAT 0~65000으로 맞춘다. 서비스 이름·월·IP·정답은 추론 함수의 인수가 아니다. 혼합20 목록과 출력 순서는 `side_experiments/2026-11-05_mixed_nongoogle_transfer/mixed20/data.json`의 classes와 같다. 혼합20에는 Hangouts와 Meet 클래스가 없으므로 이 실험 결과를 두 서비스의 개선 근거로 사용할 수 없다. 기존 외부 Tehran 표본은 과거 공개 추출의 hash-검증 로컬 임시파일이 필요하다. 원 소스 및 추출 절차는 원 연구 review/external_tehran에 기록했다.

package_teacher.py는 모델 상태를 패키지화하고 package_benchmark.py는 같은 loader의 배치1 지연을 측정한다. report.py는 확정 표에서 RESULTS.md를 생성한다. 배포물은 package_teacher.PackedTeacher(zip파일경로).prob(X)로 읽는다.
