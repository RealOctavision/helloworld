# 학생 모델 학습과 평가를 다시 실행하는 방법

배포 ZIP은 각각 독립적으로 실행된다. 아래 순서는 프로젝트 안의 기존 체크포인트와 같은 실험 자료로 학생을 다시 만들 때 사용한다. 실행 환경은 macOS arm64, Python 3.12.14, PyTorch 2.14.0, NumPy 2.5.3, XGBoost 3.4.1, LightGBM 4.6.0, SciPy 1.18.1, cesnet-models 0.4.1이었다. 로컬 CPU로 진행했다.

## 학습 자료와 교사

프로젝트 루트에서 실행한다. 작업용 디렉터리에는 모델의 학습용 중간 점수와 특징을 저장한다. 원천 데이터 파일은 수정하지 않는다.

```sh
run_dir=experiments/2026-11-24_distill53
python_bin=research/2026-09-22_plan_support/.venv/bin/python
launcher=experiments/2026-11-15_weak8_colab/model_bundle/macos_python.py
export QUIC_DISTILL_CACHE="$(mktemp -d)"
export MPLCONFIGDIR="$QUIC_DISTILL_CACHE"

"$python_bin" "$run_dir/teacher_targets.py" all
"$python_bin" "$launcher" "$run_dir/cache_scores.py"
"$python_bin" "$run_dir/compact_table.py"
```

고정한 교사는 11월 23일의 도메인 분해 CNN 4개와 넓은 분류층 CNN 3개, 공유 XGBoost, 재판정기 v2다. 학습 때 교사의 53개 앙상블 점수와 재판정 후 1위 서비스를 사용했다. 희귀 서비스 보강 집단을 포함한 학습 행을 추출할 때 기존 주 시험·별도 확인·검증 자료의 흐름 ID와 패킷 패턴은 빼고, 해당 평가 라벨은 학생 학습에 전달하지 않았다. 최종 시험은 과거 연구에서도 여러 차례 열었던 같은 수집 기간의 시험이다.

## 학습, 검증 선택, 내보내기

```sh
"$python_bin" "$run_dir/fit.py" g1 compact accurate g3
"$python_bin" "$run_dir/development.py"
"$python_bin" "$run_dir/export_models.py" g1 compact accurate g3
"$python_bin" "$run_dir/factor_head.py"
"$python_bin" "$run_dir/repack.py"
"$python_bin" "$launcher" "$run_dir/hybrid.py"
```

학습된 FP32 보정층과 판정 계수는 `checkpoints/`에 남겼다. 배포 모델 파일에는 추론에 필요한 전체 CNN과 보정층이 함께 들어 있다.

개발 특징을 만들 때 도메인 CNN의 기존 점수에서 원래 트리의 기여를 빼고 1.77 MB 모델에서 복원한 트리 대체 신경망의 기여를 더했다. 내보낼 때 CNN 체크포인트를 불러 입력에서 직접 추론한 점수를 이 계산과 대조했다. 학생은 기존 CNN을 유지하고 추가 신경망의 가중치를 학습한다. 가중치를 파일에 압축 저장해도 CPU 계산은 FP32로 수행한다. 4비트와 6비트 비교는 **단일 도메인 CNN의 큰 행렬**에 한정했다.

## 전수 평가와 배포 확인

```sh
"$python_bin" "$run_dir/evaluate.py" g1 compact accurate single_small
"$python_bin" "$launcher" "$run_dir/evaluate_pair.py"
"$python_bin" "$launcher" "$run_dir/build_release.py"
"$python_bin" "$launcher" "$run_dir/verify_release.py"
"$python_bin" "$run_dir/measure_all.py"
"$python_bin" "$run_dir/report_results.py"
```

재판정기를 포함한 도구에서는 macOS용 런처가 OpenMP 라이브러리 경로를 설정한다. 두 3-CNN 구성은 같은 중간 점수를 공유하므로 전수 평가에서도 CNN을 한 번만 실행한다. 배포 검증은 ZIP을 새 디렉터리에 풀고 별도 프로세스에서 실행한다. 최적화 교사는 저장된 원래 교사의 판정과, 학생 및 3-CNN 결합형은 프로젝트에서 읽은 같은 모델의 판정과 대조한다.

- [11월 23일 기준 모델과 평가 집단](../2026-11-23_final_result/결과.md)
- [이전 1.77 MB 모델과 증류한 트리](../2026-11-19_app_classifier/deploy/사용법.md)
- [결과와 모델 다운로드](결과.md)
