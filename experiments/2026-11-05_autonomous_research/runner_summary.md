# 자율 실험 runner 사용 기록

2026-11-05 KST. `models.py`, `train_campaign.py`, `tests_or_smoke.py`를 작성했고 원래 실험 코드는 변경하지 않았다. GPU 학습은 root가 별도 동결한 protocol과 bundle로 실행한다.

```bash
python train_campaign.py --protocol e2_protocol.json --device cuda --output results_e2
python train_campaign.py --protocol e2_protocol.json --device cuda --output results_e2 --resume
```

`--resume`는 같은 protocol 파일·소스·데이터·device type에서 사용한다. CUDA가 없을 때 CPU로 자동 전환하지 않는다. GPU 이름은 protocol.allowed_cuda_names의 부분 문자열과 일치해야 한다(기본 T4/L4). CPU CLI 학습은 `allow_cpu_smoke=true`이며 각 job이 10update 이하인 경우에만 허용된다.

Protocol 필수 구조:

```json
{
  "classes": ["동결한 20개 클래스 순서"],
  "allowed_cuda_names": ["T4", "L4"],
  "deadlines": {
    "no_new_job_utc": "2026-11-04T22:30:00+00:00",
    "training_stop_utc": "2026-11-04T22:45:00+00:00",
    "recovery_deadline_utc": "2026-11-04T23:00:00+00:00"
  },
  "expected_sha256": {"inputs/example.npz": "실제 SHA-256"},
  "jobs": [{
    "id": "e2_january_s401",
    "train_path": "inputs/e2_january_s401.npz",
    "validation_path": "inputs/e2_validation_march_late.npz",
    "seed": 401,
    "variant": "ce",
    "max_updates": 3000,
    "warmup_updates": 150,
    "eval_every": 250,
    "checkpoint_every": 1000,
    "batch_size": 128,
    "lr": 0.003,
    "weight_decay": 0.0001,
    "gamma": 1.0,
    "selection_metric": "uniform_macro_f1"
  }]
}
```

위 classes와 hash는 설명용 자리표시자다. 실제 protocol에는 전체 클래스 순서와 실제 해시가 필요하다. 상대 경로 기준은 protocol 파일의 부모 폴더다. 위 deadline은 KST 11/05 07:30 신규 시작 중단, 07:45 optimizer 중단, 08:00 회수 기준이다. 회수 deadline은 상태에 기록하며 실제 전송·회수는 root의 감독 작업이다.

`initial_checkpoint`에 `{model: state_dict}` 파일을 지정하면 그 canonical CPU 텐서를 strict load한다. `expected_initial_state_sha256`도 지원한다. 지정하지 않으면 CPU seed+10000에서 초기화하고 실제 initial state를 저장한다. 원래 Q1 hybrid와 같은 생성 순서·state key·연산이며 20클래스에서 32,956파라미터다.

`variant`는 `ce`, `kd`, `label_smoothing`이다. KD는 `teacher_checkpoint`와 필요시 `teacher_seed`를 지정한다. 기존 Q1 teacher의 train ID/PPI/y 배열 해시와 클래스 순서, seed가 실제 train NPZ와 일치해야 한다. 원래 선택 checkpoint를 stable GeM Teacher에 strict load하고 eval/frozen으로 사용한다. `alpha` 기본 .5, `temperature` 기본1이다. Label smoothing은 전용 variant에서만 `label_smoothing`(기본 .1)을 사용한다. 해당 파라미터는 protocol에 명시하는 것이 좋다.

학습 가중치는 `w_c ∝ n_c^(−gamma)`, 평균1 정규화다. CE/KL 모두 실제 라벨 `y`의 표본 가중치를 곱하고 같은 batch 가중치 합으로 나눈다. KD에는 T²를 적용한다. Jitter 기본값은 on이며 독립 Generator(seed+40000)를 사용한다. 학생과 교사는 한 번 만든 동일 jittered input을 공유한다. 순서 RNG는 CPU Generator(seed×100000+pass index)로 따로 고정한다.

학습은 epoch 대신 정확한 update 수를 기준으로 한다. warmup 이후 max_updates까지 cosine이며 max_updates 연장은 다른 schedule이다. 3000update 결과를 본 뒤 10000update를 수행하면 root가 별도 사전 규칙에 따라 모든 조건을 같은 initial state에서 새 protocol로 시작해야 한다. 기존 output에 max_updates만 바꿔 resume할 수 없다.

각 fit은 학습 전에 protocol/source/data/initial/teacher identity를 기록한다. train/validation source ID와 정확 canonical PPI 겹침도 거부한다. 데이터는 finite float32 X[N,3,30], 정수 y/id, IPT0–65000, DIR−1/0/+1, 유효 SIZE1–1500, padding0이어야 한다. 클래스는 모두 train support가 있어야 한다.

산출물은 `initial.pt`, `best.pt`, `last.pt`, `resume.pt`, 주기별 update checkpoint, `history.json`, `identity.json`, `metrics.json`, `status.json`, train/validation의 전체 `id,y,logits` NPZ, fit별 ZIP+SHA다. resume.pt는 optimizer/scheduler/RNG/cursor와 best payload를 포함한다. best는 지정한 validation F1→낮은 CE→이른 update 순으로 선택한다. optimizer 횟수·노출 예시 수·pass cursor를 기록한다. 시간 중단은 partial이며 완료 fit에 합산하지 않는다.

학습 중 SIGINT/SIGTERM 또는 training_stop 시 마지막 정상 상태를 저장한다. 강제 kill/런타임 소실은 마지막 저장 이후 업데이트를 잃을 수 있다. max_updates 이후 train/validation 추론·ZIP 생성 시간이 추가된다. 07:45는 optimizer 중단 상한이며 자동 외부 전송이나 Colab 종료를 수행하는 코드는 아니다.

검증은 [smoke_local_v1/checks.json](smoke_local_v1/checks.json)에 저장했다. 합성 20클래스 train40/validation20에서 2pass·4updates·80예시 학습, 2update 중단 후 resume가 연속 실행의 최종 weights 및 train/validation logits와 정확히 일치했다. 원래 hybrid의 initial/forward 일치, stable teacher의 기존 선택 checkpoint 4행 forward 일치, weighted KD 식과 α=0, 공유 jitter/padding도 확인했다. 연구 성능이나 GPU throughput을 검증한 smoke는 아니다. 실제 GPU 100update preflight는 별도 protocol/output에서 warmup<100으로 root가 실행한다.

소스 동결 SHA-256:

- models.py: `0815313606e8d06d93b053a3358b6001e81046a73e050e9713af15cf33262680`
- train_campaign.py: `520c4d69e030d53f0fffdf02af6f73fbe98bca0bd6268d6149d2010efb3f6610`
- tests_or_smoke.py: `0eef42fcae4b37df996dab007321b9bd69828e6a34e8145367d65fd933ed7ab3`
