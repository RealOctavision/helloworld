# 재실행 결과 회수 인계

대상은 이번 재실행뿐이다. 원격 `/content/overnight_scaling_retry_20261102`, 로컬 `experiments/2026-11-02_overnight_scaling/retry_20261102/`. 이전 실패 시도의 `runtime_release.json`을 이번 해제 증거로 사용하지 않는다. 사용자 전체 상한은 **2026-11-02 10:55:06 UTC(19:55:06 KST)**, 학습 상한은 **10:10:00 UTC(19:10 KST)**다.

## 1. 회수 시작 조건

기존 tab9의 실행 셀 `cell-s2MvD-ClbEU1`을 읽기만 한다. supervisor PID10848, formal child10926은 시작 당시 식별자이므로 재개 후에는 상태 파일의 실제 PID를 따른다. **`SUPERVISOR_TERMINAL` 및 셀 실행 종료**를 확인한다. `results/status.json`만 terminal인 시점에는 supervisor가 최종 `operations.zip`을 다시 쓰고 있을 수 있다. 실행 중 다른 셀·모두실행·런타임 재시작 금지.

종료 상태는 `completed`, `budget_limited_queue`, `budget_stopped`, `failed`다. 마지막 세 상태도 원본을 회수한다. 첫 두 상태가 각각48개 완료라는 뜻은 아니므로 실제 `completed_fits`를 읽는다.

## 2. 회수 위젯과 파일

종료 후 다음 셀을 실행한다.

```python
exec(open('/content/overnight_scaling_retry_20261102/recovery_widget.py').read())
```

출력 `RECOVERY_INDEX`를 로컬 `recovered_archives/recovery_index.json`에 원문 JSON으로 보존한다. 최대48개 `<job_id>.zip`과 `operations.zip`이며 실제 존재하는 파일만 회수한다. 각 항목은 `name`, `bytes`, `sha256`이다. 별도 보충 파일을 만들더라도 이 index에 임의 ZIP을 추가하지 않는다. 검증기는 등록 job ZIP과 operations ZIP만 허용한다.

위젯의 `회수 요청 JSON`에 `{"file":"operations.zip","index":0}` 형식으로 입력하고 `결과 조각 읽기`를 누른다. `#recover-meta`의 파일명·조각번호·bytes·조각SHA·전체SHA를 확인한다. 2MiB 바이너리 조각은 base64가 약2.8MB이므로 `#recover-data`를 **read-only DOM으로131072문자씩** 나누어 읽는다. 전체 value를 한 번에 반환하면 잘릴 수 있다. 조각을 디코딩하여 길이와 SHA256 확인 후 합치고, 전체 bytes/SHA256 일치 뒤 최종 ZIP 이름으로 저장한다. index 범위는0부터 `ceil(bytes/2097152)-1`까지다.

완료 ZIP은 `best.pt`, `last.pt`, 실제 도달 milestone들, `history.json`, 원본 train/validation 예측, `metrics.json`, `job_status.json`, `file_hashes.json`을 보존한다. 완료 job의 `resume.pt`는 ZIP에서 제외된다. 부분중단 ZIP은 optimizer·RNG가 있는 `resume.pt`도 보존한다. `operations.zip`에는 protocol·manifest·실행코드·상태·로그·환경·pip freeze·nvidia-smi·smoke·supervisor 증거가 들어간다.

48개 전부 최대epoch에 도달했을 때 초기 state 파일 크기로 계산한 가중치 컨테이너 합계 추정은 약99MB(압축 전 proxy)다. 예측·history·메타데이터는 별도이며 실제 크기나 전송시간을 보장하지 않는다. terminal index의 실제 총량으로 판단한다.

## 3. 원본 ZIP 검증 → A100 해제

프로젝트 루트에서 실행한다. 이것은 학습이 아니라 파일·체크포인트·저장 지표 검증이다.

```sh
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-02_overnight_scaling/retry_20261102/postprocess_local.py verify --index experiments/2026-11-02_overnight_scaling/retry_20261102/recovered_archives/recovery_index.json --archives experiments/2026-11-02_overnight_scaling/retry_20261102/recovered_archives
```

`postprocess_local.py`는 업로드된 `postprocess.py`와 별도다. 기존 검증을 유지하면서 runner의 `budget_limited_queue` 상태를 허용하는 수정만 추가했다. 정확한 차이는 `postprocess_local_patch.json`에 있다. 원격 오버레이·input manifest는 변경하지 않았다. 최종 입력 manifest는33개 파일이다.

확인할 출력은 `recovery_verification.json`의 `verified:true`, 완료·부분·미시작 수량, remote terminal의 완료 수 일치다. 검증에는 ZIP 전체SHA/bytes, CRC, 안전경로, 내부 정확한 파일 목록/해시, 원격·로컬 소스 일치, source ID/입력/초기값, epoch/update 수, best 선택 규칙, 체크포인트 shape/유한값, 저장 예측에서 지표 재계산을 포함한다.

**원본 ZIP과 검증 파일이 실제 로컬에 보존된 후 해당 A100만 해제하고 비연결 UI를 확인한다.** 해제 시각·화면·방법을 이번 retry 폴더 `runtime_release.json`에 기록한다. 로컬 후처리 중 GPU를 유휴 유지하지 않는다. 해시 불일치나 미회수 파일이 있으면 런타임을 삭제하지 말고 해당 조각/파일만 다시 회수한다. 다른 Colab 세션은 건드리지 않는다.

## 4. 로컬 후처리와 보고서

검증 및 A100 해제 후 기존 Apple MPS로1·4·5월 평가, 그다음 CPU1 추론 비용, 여유가 있으면 고정 크기 교란 검사를 순서대로 실행한다. 새로운 학습은 없다. MPS가 없으면 전체 CPU 평가로 조용히 전환하지 않고 실패를 기록한다.

```sh
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-02_overnight_scaling/retry_20261102/postprocess_local.py all --robustness --deadline-utc 2026-11-02T10:55:06Z
research/2026-09-22_plan_support/.venv/bin/python reports/2026-11-02_overnight_scaling/retry_20261102/build_report.py
```

`all`은 월별 평가→CPU 비용→선택 교란→summary 순서다. 월별 평가가 기한으로 중단되면 CPU 측정을 억지 실행하지 않는다. 기한 전 재호출은 일치하는 저장 결과를 재사용하며 중복 측정하지 않는다. 기한을 연장하여 임의로 계속하지 않는다. 필요하면 학습·평가 없이 이미 보존된 결과만 `summarize`하고 보고서를 갱신한다. 보고서는 summary가 없으면 집계 대기만 표시하며 가짜 결과를 만들지 않는다.

이전 실제600건 월별 MPS 평가469.1초,200모델 CPU 측정238.7초였다. 이번 최대144평가·48CPU의 평가 모집단은 이전과 같으므로 학습 표본 증가 자체가 월별 평가 크기를 늘리지 않는다. 회수 시간을 제외하면45분 여유는 충분할 가능성이 높지만 확약하지 않는다. 전송량과 현장 속도로 판단한다.

## 5. 실패·부분 완료 원칙

- 중간에 멈추면 raw로그·status·checkpoint를 먼저 보존한다. 기한 전 동일 입력/코드/초기값/절대deadline을 유지하는 명시적 `launch_retry.py --resume`만 허용하며 원인을 확인하지 않은 반복 재시작은 하지 않는다.
- runtime이 비어 있으면 자동으로 처음부터 재학습하지 않는다. 소실 범위와 마지막 로컬 회수 상태를 알린다.
- 검증 무결성 실패는 체크를 완화하지 않고 해당 파일 전송·manifest·실행 정체성을 확인한다. 기존 회수 원본을 덮어쓰지 않는다.
- 부분 모델은 보존하지만 완료 모델 성능 표에 섞지 않는다. 누락 seed를 추정하거나 복제하지 않는다.
- `budget_limited_queue`는 남은 시간으로 다음 fit을 시작하지 않은 정상 예산 종료일 수 있다. 준비48개와 완료 수를 구분한다.
- 미회수 자료가 있는 상태에서 자동 런타임 삭제를 강행하지 않는다. 최종 알림에는 실제 완료 수와 남은 범위를 기재한다.
