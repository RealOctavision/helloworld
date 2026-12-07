# E9 평가기 사용법

현재는 평가기 준비 상태다. 정식 GPU 6 fit의 성과 보고서는 생성하지 않았다. `preparation/self_test.json`은 학생 4행·교사 2행 로딩과 유한 logits, 독립 F1/NLL, 초기 교사 hash, baseline785 schema, 작은 파일 변환, preflight 거부만 검증한다. 정식 체크포인트 감사와 GPU/CPU parity 전체 경로는 실제 회수 파일로 실행해야 한다.

저장소 루트에서 실행한다. Python은 `research/2026-09-22_plan_support/.venv/bin/python`을 사용한다.

```sh
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-05_autonomous_research/evaluate_e9.py \
  --checkpoint-dir experiments/2026-11-05_autonomous_research/recovered_e9 \
  --results-out experiments/2026-11-05_autonomous_research/e9_evaluation/formal
```

`recovered_e9/`에 실제 원격 `protocol_snapshot.json`, `campaign_identity.json`, `environment.json`과 `e9_teacher_s401/` 등 job 폴더가 필요하다. `jobdirs/<jobID>/` 배치도 허용한다. 각 fit은 `metrics.json`, `identity.json`, `file_hashes.json`, initial/best/last/resume 및 8개 `update_*.pt`, GPU training/validation logits를 포함해야 한다. 남아 있는 `<jobID>.zip`과 `.zip.json`은 추가 SHA·CRC 확인 대상이다. 외부 zip이 없으면 이를 검사했다고 주장하지 않는다.

완료된 fit만 평가하고 나머지는 `status.json`에 대기 상태로 남긴다. 단일 완료 fit의 첫 실행에는 `--only-job e9_teacher_s401`을 추가한다. 이후 같은 출력·옵션으로 `--resume`을 붙여 계속한다. 예:

```sh
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-05_autonomous_research/evaluate_e9.py \
  --resume --only-job e9_ce_s401
```

기본 경로를 바꿨다면 증분 명령에도 같은 두 경로를 지정한다. 입력·평가기·선택 정책이 달라진 기존 출력은 재사용하지 않는다. 불완전하게 작성된 job 출력은 자동으로 덮어쓰지 않고 오류를 낸다. 이전 디렉터리를 보존한 채 새 `--results-out`으로 다시 실행한다. 원격 실행이 재개되어 `environment_resume_*.json`이 추가되는 것은 허용하며 실제 메타데이터 hash를 `remote_environment_evidence.json`에 기록한다.

원 55,089행 March 검증의 추가 진단이 필요하면 **첫 평가 호출부터** `--full-march-diagnostic`을 지정한다. 이 옵션은 선택을 바꾸지 않는다. 선택785와 별도로 `march_full55089`, `march_remaining54304`를 저장하고 두 학습 seed 모두와 ID/PPI 교차가 없는지 확인한다. 기존 결과에 나중에 옵션을 붙이려면 새 출력 경로를 사용한다.

출력은 각 job의 `audit.json`, `parity.json`, 각 population의 full `predictions.npz`(ID/y/day/logits), `metrics.json`, `classes.csv`, `false_positive_sources.csv`다. 검증785는 원 GPU logits와 CPU argmax 불일치 수·최대 logit 차이를 남기며, 차이가 있어도 원래 선택한 epoch를 유지한다. CPU float32, 2 threads/interop1, NNPACK 실제 off를 사용한다.

동일3847 support의 기존 E4 public448D 1NN/linear **검증된 hard predictions**를 재사용하며 재학습하지 않는다. Hard-label cache의 NLL은 비워 둔다. 6 fit이 모두 완료되어야 `summary.json`, `aggregate.csv`, `paired_differences.csv`, `paired_class_differences.csv`, `paired_day_bootstrap.csv`가 생성된다. 주 비교는 KD−CE, teacher−KD, public1NN−KD이며 natural/uniform F1, accuracy, balanced accuracy와 가능한 NLL을 제공한다. 날짜 paired bootstrap은 같은 날짜 복원추출을 모델·2 seed에 공유한다(기본2,000회, `--bootstrap`). CI는 관측 날짜와 고정된 2 seed에 조건부이고 학습 seed·미래 domain·다중비교 불확실성을 포함하지 않는다.

직접 label은 seed당 train3847+selection785=4632이며 두 seed ID union을 별도 집계한다. 사전학습·기존 개발·전체 label 기반 curation 비용은 제외되어 있다. teacher8+KD8 선택과 CE8 선택의 자유도가 다르고, 과거에 본 월별 readout이므로 새 blind 확인이 아니다. 단일 full-finetune/LD recipe 결과를 일반적 pretraining 성공·실패로 확대하지 않는다.

자체 점검을 다시 하려면 새 preparation 경로를 명시한다. 정식 회수 파일·GPU environment를 합성하지 않으며 optimizer는 실행하지 않는다.

```sh
research/2026-09-22_plan_support/.venv/bin/python experiments/2026-11-05_autonomous_research/evaluate_e9.py \
  --self-test --results-out experiments/2026-11-05_autonomous_research/e9_evaluation/preparation_new
```
