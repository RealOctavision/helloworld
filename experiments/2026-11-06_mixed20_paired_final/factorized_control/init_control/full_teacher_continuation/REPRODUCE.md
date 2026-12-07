# 추가 학습 교사 및 긴 CE 대조 재현

필요한 상위 산출물은 원 M2 체크포인트·1월 4,000개/2월 4,000개 원 입력, 원 M2 January logits, 저랭크 `init_control`의 `training_lock.json`·`evaluation_verified.json`, 4·5월 학교 원본 및 S_May와 기준 예측이다. 기존 실험 결과를 보호하도록 `freeze`와 `fit`이 완성 파일 덮어쓰기를 거부한다. 아래 명령은 상위 입력을 보존한 깨끗한 실험 사본에서 저장소 루트 기준으로 실행한다. 각 `queue`는 CPU 1스레드 × 최대 2작업으로 다섯 시드 학습과 최종 봉인을 마친다.

```sh
py=research/2026-09-22_plan_support/.venv/bin/python
parent=experiments/2026-11-06_mixed20_paired_final/factorized_control/init_control
full="$parent/full_teacher_continuation"
ce="$parent/long_ce"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$py" "$full/train_full.py" freeze
"$py" "$ce/train_ce.py" freeze
"$py" "$full/train_full.py" queue
"$py" "$ce/train_ce.py" queue
"$py" "$full/assess_full.py" infer
"$py" "$full/assess_full.py" summarize
"$py" "$full/report_full.py"
```

계산을 분할할 때 `assess_full.py infer --shard 0` 및 `--shard 1`을 별도 프로세스로 실행하고 두 작업 모두 완료된 뒤 `summarize`를 호출한다. 저장된 가중치에서 재평가할 때는 `infer`부터 실행한다. 기존 행별 예측과 원 체크포인트 해시를 확인해 이미 만들어진 일치하는 셀을 재사용한다.
