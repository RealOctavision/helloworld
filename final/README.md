# 최종 모델: 53종 QUIC 서비스 분류 (Macro-F1 92.25%)

1조 OctaVision · 2026년 11월 23일 확정, 11월 28일 정리

암호화된 QUIC 흐름을 내용, IP, 서버 이름(SNI) 없이 **처음 30개 패킷의 크기·방향·간격과 흐름 통계**만으로 53개 범주(서비스 50 + 배경 3)로 분류합니다. 데이터는 공개 [CESNET-QUICEXT-25](https://zenodo.org/records/17249078)(체코 CESNET3 망, 2024.6~2025.5)입니다.

대표 모델은 **도메인 분해 CNN 3개 + XGBoost + 재판정기 v2**입니다.
- 주 평가 2,371,448건(학습 때 본 적 없는 패킷 배열만 사용): **Macro-F1 92.25%**
- 끝까지 열지 않은 별도 확인 556,687건: **92.33%**

이 판단을 증류한 **3.68MB 경량판은 90.88%**이고, 처리량은 약 10배입니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| [`model_figures/`](model_figures) | 모델 구조 그림 2장 (PNG·PDF): `fig1` 대표 모델, `fig2` 경량판 |
| [`data/DATA.md`](data/DATA.md) | 데이터셋, 라벨이 붙은 방식, 입력 필드, 학습·평가 자료를 나눈 방법 |
| [`data/code/`](data/code) | 다운로드·추출·분할 코드 5개 |
| [`code/`](code) | 대표 모델과 경량판의 학습·평가 코드 (아래 "코드 지도") |
| [`results/`](results) | 서비스별 F1 표 2개 (CSV) |

코드는 실험 폴더에서 그대로 가져온 연구용 코드입니다. 원래 실험 폴더 구조와 중간 캐시를 전제로 하므로 **읽기용**입니다. 원래 위치는 다음과 같습니다.
- `code/domain_cnn/`: [`experiments/2026-11-22_domain_cnn`](../experiments/2026-11-22_domain_cnn)
- `code/reranker_v2/`: [`experiments/2026-11-22_reranker_v2`](../experiments/2026-11-22_reranker_v2)
- `code/distill53/`: [`experiments/2026-11-24_distill53`](../experiments/2026-11-24_distill53)

확정 기록은 [`experiments/2026-11-23_final_result/결과.md`](../experiments/2026-11-23_final_result/결과.md)에 있습니다.

## 모델 구조

| 부품 | 크기 | 하는 일 |
|---|---|---|
| 도메인 분해 CNN × 3 | 모델마다 548만 파라미터 | CESNET 공개 30pktTCNET_256에서 미세조정. 패킷 표현 1792 → 넓은 분류층(2048) → SNI 도메인 묶음 390개 → 서비스 53. 흐름 통계 분기를 잔차로 더함 |
| XGBoost | 깊이 9, 400라운드 | 흐름 통계 69개로 53개 점수. CNN 점수와 75:25로 결합 |
| 판정 보정 | 패킷 수 4구간 × 53 | 드문 서비스를 반복 학습해 생긴 치우침을 실제 빈도에 맞게 되돌림 (재학습 없음) |
| 재판정기 v2 | LightGBM 53개 + 패턴 빈도표 | 상위 후보 6개만 다시 비교. 덩어리·QUIC 헤더 특징 사용 |
| **경량판** | 594만 파라미터, 3.68MB | CNN 1개(큰 행렬 4비트 저장) + 트리 대체 신경망(19.8만) + 증류 보정층(26만) |

SNI 도메인은 **학습 정답**(도메인 묶음 라벨)으로만 쓰고 입력에는 넣지 않았습니다.

![대표 모델](model_figures/fig1_representative_model.png)

**그림 1. 대표 모델.** 왼쪽은 전체 흐름(아래 → 위)이고, 오른쪽 두 패널은 왼쪽 블록을 확대한 것입니다.
- 입력은 처음 30패킷의 간격·방향·크기 **x**, 흐름 통계 **s**(37개 → 69개 특징), QUIC 헤더 필드 **h**입니다. SNI·IP·포트는 쓰지 않습니다.
- Packet CNN 3개(시드 815·816·817)의 평균 점수와 XGBoost 점수를 0.75 : 0.25로 더하고, 학습·실제 빈도 차이를 보정해 **z**를 만듭니다.
- 도메인 분해 CNN: FC가 SNI 도메인 묶음 390개의 점수를 내면, 서비스마다 log-sum-exp로 모아 53개 서비스 점수를 만듭니다.
- 재판정기 v2: **z**에서 상위 6개 후보를 고르고, 후보별 LightGBM 판정기와 공통 패킷 패턴 순위기의 보정값을 더해 다시 고릅니다.

![경량 모델](model_figures/fig2_lightweight_model.png)

**그림 2. 경량판 (3.68MB).** 대표 모델의 CNN 하나(시드 815)와 XGBoost를 흉내 낸 Tree-MLP는 고정하고, Residual MLP 하나만 교사(CNN 7개 + XGBoost + 재판정기 v2, 92.34%)의 점수 분포·최종 선택·정답으로 학습합니다. 파라미터의 75%인 FC 두 층은 64개 묶음마다 FP16 scale + 4비트 정수로 저장합니다.

## 결과

**대표 모델까지의 단계** (주 평가 2,371,448건, Macro-F1)

| 단계 | 주 평가 | 차이 |
|---|---:|---:|
| 흐름 통계 결합 모델 | 89.81% | — |
| + 분류층 넓히기 (256 → 2048) | 90.50% | +0.69%p |
| + 도메인 분해 (시드 815) | 90.94% | +0.44%p |
| + 도메인 분해 모델 3개 점수 평균 | 91.64% | +0.70%p |
| **+ 재판정기 v2 = 대표 모델** | **92.25%** | +0.61%p |
| 참고: 모델 7개 + 재판정기 (경량판의 교사) | 92.34% | +0.09%p |

- 대표 모델의 흐름 정확도는 94.99%입니다.
- 도메인 분해 효과는 시드 3개 짝 비교에서 +0.46%p입니다 (95% 구간 +0.36 ~ +0.56, 3번 모두 상승).
- 신뢰구간은 361개 수집일 단위 재표집 1,000회로 계산했습니다.

**같은 주 평가 자료에서 비교한 다른 모델**

| 모델 | Macro-F1 |
|---|---:|
| 공개 MM-CESNET-v2 미세조정 (같은 학습 표본·순서·판정 보정) | 84.51% |
| LightGBM (첫 30패킷 특징 + 흐름 통계) | 81.30% |
| 초기 모델 (처음 30패킷만, 흐름 도중 판정용) | 87.00% |

**경량판**

| 모델 | 크기 | 주 평가 | 별도 확인 | 초당 처리 흐름 (Mac CPU 2스레드) |
|---|---:|---:|---:|---:|
| 교사 (CNN 7개 + 재판정기) | 280.88MB | 92.34% | 92.56% | 947 |
| CNN 3개 + 재판정기 (트리는 작은 신경망으로) | 41.36MB | 92.13% | 92.02% | 2,954 |
| **단일 CNN · 4비트 저장 (대표 경량판)** | **3.68MB** | **90.88%** | **90.67%** | **9,819** |
| 최소 학생 | 0.64MB | 86.81% | 86.21% | 25,883 |

[`results/per_service_f1.csv`](results/per_service_f1.csv)는 대표 모델의 서비스별 F1·정밀도·재현율입니다. [`per_service_f1_teacher_and_students.csv`](results/per_service_f1_teacher_and_students.csv)는 교사와 경량 모델들의 서비스별 F1입니다.

**한계**
- 같은 망, 같은 12개월 안의 결과입니다. 과거 달로만 학습하면 이후 달에서 14.40%p 낮았고, 다른 모바일 망에서는 정확도가 16.03%였습니다.
- 라벨은 SNI 도메인 규칙으로 붙은 것이라, 하는 일이 비슷한 Google 계열끼리의 혼동이 남은 오답의 대부분입니다. 회사 단위로 묶으면 99.0%를 맞힙니다.

## 코드 지도

**대표 모델 (`code/domain_cnn/`, `code/reranker_v2/`)**

| 순서 | 파일 | 하는 일 |
|---:|---|---|
| 1 | `domain_cnn/groups.py` | 학습 자료의 SNI 도메인으로 묶음 390개 만들기 (서비스마다 상위 25개, 300건 이상) |
| 2 | `domain_cnn/runner.py` | 한 시드의 학습 전체: 1단계 CNN 48,000회 → 2단계 통계 분기 16,000회 → XGBoost → 판정 보정 → 평가. `GROUPS=1 SEED=815 python runner.py all53` |
| 3 | `domain_cnn/core.py` | CNN(`Classifier`, position readout, `GroupHead`), 판정 보정(`calibration`), 지표(`metric`) |
| 4 | `domain_cnn/context_model.py` | 통계 분기를 붙인 `ContextClassifier` |
| 5 | `domain_cnn/features.py` | 흐름 통계 37 → 69 (`stats69`), 덩어리 특징 |
| 6 | `domain_cnn/fit_bias.py` | 판정 보정: 학습·실제 빈도 차이 α 격자 → 서비스별 bias 좌표 탐색 → 패킷 수 구간별 bias |
| 7 | `domain_cnn/score_v2.py`, `ens_v2.py` | 시드별 결합 점수(0.75 CNN + 0.25 XGBoost + bias) 계산과 평균 |
| 8 | `reranker_v2/train.py` | 서비스별 LightGBM 판정기 53개 학습 (`ENRICH=1 FEATS=1`) |
| 9 | `reranker_v2/reference.py` | 패킷 패턴 빈도표, 패턴 순위기, 가중치 선택, 평가 |
| 10 | `domain_cnn/final_runs.sh`, `reranker_v2/run_variant2.sh` | 7~9를 묶어 실행한 스크립트 (`ens_g3` = 대표 모델) |

설정값(학습 단계, 학습률, 자료 크기, sha256)은 `domain_cnn/protocol.json`에, 도메인 묶음은 `groups.json`에 있습니다.

**경량판 (`code/distill53/`)**: 실행 순서는 [`REPRODUCE.md`](code/distill53/REPRODUCE.md)에 있습니다.

| 파일 | 하는 일 |
|---|---|
| `teacher_targets.py`, `cache_scores.py` | 교사의 53개 점수와 재판정 후 1위 서비스 저장 |
| `network.py` | 학생 구조 (`DomainBase`, 증류 보정층 `Residual`, 보조 특징 335) |
| `fit.py` | 보정층 학습 (KD 0.48 + 교사 선택 0.34 + 정답 0.18), 검증 자료에서 선택 |
| `export_models.py`, `repack.py` | 모델 파일 저장, 4/6/8비트 선택 |
| `serve.py` | 배포용 실행기 |

**실행 환경**: Python 3.12, PyTorch 2.14, XGBoost 3.4.1, LightGBM 4.6.0, cesnet-models 0.4.1. CNN 학습은 Colab NVIDIA L4, 나머지는 Apple M5 Mac CPU에서 했습니다.

## 포함하지 않은 것

- 원본 데이터 (M만 17.66GB): [`data/DATA.md`](data/DATA.md)의 링크와 `acquire.py`로 받을 수 있습니다.
- 학습된 가중치, 경량판 실행 묶음, 중간 점수 캐시, 실제 흐름 예시: 공개 저장소에는 넣지 않았습니다 ([PUBLICATION.md](../PUBLICATION.md#omitted-artifacts)).
