# 취약 8종 후속 실험

목표는 50개 서비스와 3개 배경을 모두 포함한 일반 Macro-F1 90% 이상이다.
학습은 Colab CLI의 L4에서 수행한다. 기존 최고 87.2046%는 이전 M 확인셋 결과이며,
이번에 이 시험 결과를 진단에 사용하므로 같은 시험셋의 후속 점수는 참고 결과로 표기한다.

## 데이터 및 평가

- 첫30 SIZE/DIR 해시 그룹과 기존 train0 규칙, 클래스당 30,000개 상한의 실제 행을 그대로 사용한다.
- CNN 기존 100,000개 상한 모델은 동결한다. 모든 보완 모델의 학습 행 합집합은 기존 CNN 학습 행에 포함된다.
- 기존 XS calibration은 판정 보정에 사용한다.
- M hash1 중 전체 XS의 입력 그룹과 겹치지 않는 모든 행을 새 selection으로 고정한다.
- M hash2 중 전체 XS의 입력 그룹과 겹치지 않는 모든 행을 새 confirmation으로 먼저 예약한다.
- 새 확인셋은 같은 공개 코퍼스의 새로운 패턴 집합이다. 원래 전체 분포와 난도가 다를 수 있으며,
  외부 수집처·미래 월 일반화 또는 코퍼스 전체를 처음 본 시험이라고 주장하지 않는다.
- 새 confirmation은 후보·결합 비율·보정 선택을 모두 고정한 뒤 채점한다. 그 결과를 보고 추가 조정하지 않는다.
- 후보 선택은 전체53 Macro-F1이다. 취약8/Google/월별 점수는 보조 지표이며 전체 목표를 대체하지 않는다.
- 패킷 내용, IP, 도메인/SNI, 포트, QUIC/TLS 식별자, 월/절대시각/행ID는 입력에 사용하지 않는다.

## 1차 비교

1. 기존 전체흐름 통계69 특징의 독립 트리 (동일 조건 대조군).
2. 첫30의 위치별 크기·방향, 방향별 요약, 연속방향 묶음, 시간 특징의 트리.
3. 2 + 전체흐름 통계의 트리.

모두 같은 train30k, 400 boosting rounds, depth7, seed4815 및 기존 XGBoost 설정을 사용한다.
시간 유/무를 각각 실행한다. 첫30과 전체흐름 관측 예산은 분리한다.
기존 동결 CNN과의 결합은 validation에서 결정한다. 개선이 있으면 후속 용량/전문가 실험을 추가하되
학습 데이터 증가 효과, 추가 연산 효과, 입력 특징 효과를 구분한다.

## 사전 진단

이미 공개한 이전 확인셋에서 취약8의 FN/FP, 길이별·월별 성능, 맞은/틀린 사례의 관측 특성을 조사한다.
관측된 상관관계를 서비스 동작의 확정적 원인으로 단정하지 않는다. 기존 학습 입력 충돌률도 함께 참조한다.

## 추가 비교 — 확인셋을 열기 전에 결정

특징 확장만으로 기존 최고 모델을 넘지 못한 중간 검증에 따라 다음 두 가설을 추가한다.
확인셋은 아직 채점하지 않았으며, 모든 선택을 마친 뒤 한 번 평가한다.

- **취약8 전문가:** 각 서비스 대 나머지52종의 이진 트리 8개. 기존 train30k 행을 그대로 사용한다.
  양성 가중치 합은50%, 음성은 나머지52클래스에 동일 비율로 총50%를 배분한다.
  전문가마다 가중 양자화 구간을 다시 만든다. 500회, 깊이7, seed5815.
  이진 임계값은 calibration에서만 학습하고, 결합 강도0/.25/.5/.75/1은 selection으로 고른다.
  모든 입력에 8개 점수를 계산하며, 정답을 이용한 분기 없이 전체53종이 경쟁한다.
- **CNN 대표 패턴 1개 대4개:** 동일한 기존 position CNN에서 시작해 train30k, batch128,
  8,000회, 동일 샘플 순서로 추가 학습한다. backbone LR5e-5, 중심벡터 LR5e-4, seed6815.
  기존 출력에 다중 중심 cosine 점수의 .25배를 더하고, 두 조건 모두 같은 보조 손실을 사용한다.
  조작 변수는 클래스당 중심 수다. 추가 학습의 효과를 모두 구조 효과로 해석하지 않는다.
  초기 중심은 두 조건에서 같은 클래스당 최대512개 학습 표본을 사용하고,
  8회 spherical Lloyd 군집화로 정한다. 검증/시험 표본은 초기화에 쓰지 않는다.
  SoftTriple의 다중 중심 아이디어를 참고한 변형이며, 원 논문 전체 손실의 재현이나
  새로운 원천 알고리즘을 발명했다는 주장은 하지 않는다.

관련 원문: [SoftTriple, ICCV2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Qian_SoftTriple_Loss_Deep_Metric_Learning_Without_Triplet_Sampling_ICCV_2019_paper.html).
기반 CNN·공개 초기화의 출처: [CESNET Models](https://github.com/CESNET/cesnet-models),
[CESNET transfer learning](https://github.com/CESNET/tc-transfer).

이후 개발 검증 점수가91% 미만이면 마지막으로 **통계 간 비율 특징**을 시간 유/무 한 쌍만 비교한다.
기존 통계69 변환에 방향별 평균 바이트/패킷, 송수신 비율, 크기 히스토그램의 형태를 추가한다.
시간 포함 조건에서만 전송률·시간/패킷·IPT 히스토그램 형태도 추가한다(저장 차원84/97).
동일 train30k·400회·깊이7의 통계 트리와 비교하므로 자료 증가와 학습 횟수 증가를 섞지 않는다.
91%는 추가 실험의 개발용 실행 기준일 뿐이며, 사용자 목표90%나 시험 달성 판정 기준을 바꾸지 않는다.

## 패킷 크기의 범주형 표현 대조군

확인셋을 열지 않은 상태에서, 수치 크기의 범위 분할만으로 놓치는 위치별 패킷값을
범주형으로 학습하는 CatBoost를 추가한다. 기존 hybrid 입력에 signed-size30 값을
덧붙이며, 동일한 값을 수치형/범주형으로 표현하는 두 조건을 비교한다.
학습 행은 같은1,307,507개,600회,깊이8,학습률.06,seed7815이며 시간 유/무를 각각 실행한다.
모든 타깃 통계는 학습 Pool 안에서만 만들고 validation/test는 fit에 전달하지 않는다.
범주형 값은 패킷 위치별 방향×크기이며 주소·도메인·행ID가 아니다.
CatBoost 대 XGBoost 차이는 학습기와 연산량 차이가 함께 있으므로 순수 표현 효과로
해석하지 않고, CatBoost 수치형 대 범주형 쌍에서만 표현 효과를 비교한다.
본 학습 전 train30k의1/8표본으로20회 실행해 GPU 호환성과 자원 사용을 확인한다.
공식 구현: https://catboost.ai/docs/en/concepts/python-features-data__desc .

## 취약8의 결합 비율 보정

확인셋 채점 전, 전체 calibration을 이용해 취약8 각각의 CNN/트리 결합 비율을
0/.25/.5/.75/1 중에서 고정된 두 번의 좌표 탐색으로 정한다. 나머지45의 결합 비율은
기존 전체 공통값을 유지한다. 모든 예측에서53출력을 계산하며 정답으로 분기하지 않는다.
같은 모델·자료에서 전체 공통 결합과 서비스별 결합을 full selection으로 비교한다.
채택 여부는 전체53 Macro-F1이며, 이 효과는 모델 구조·자료 증가가 아니라
보정 자료에서 학습한 추가 결합 매개변수의 효과다. 새 확인셋에서는 재조정하지 않는다.

## 통계 모델의 자료량 효과를 따로 확인

구조/특징 대조군은 기존 train30k 행을 유지한다. 별도의 자료량 대조군으로 통계69 트리만
기존 CNN이 이미 사용한 train100k 전체3,388,608행으로 학습한다.30k/100k는 중첩된
동일 우선순위 표본이며400회·깊이7·seed4815·나머지 하이퍼파라미터를 유지한다.
트리가 보는 배경과 흔한 서비스의 다양성은 증가하고 Usercentrics/Messenger/Joinhoney처럼
기존 보유량이30k보다 작은 서비스는 양성 사례가 그대로다. 이는 새 알고리즘 효과가 아니라
통계 모델의 학습 자료 및 연산량 증가 효과이며, CNN까지 포함한 사용 라벨의 합집합은 증가하지 않는다.
이 비교도 새 확인셋을 열기 전에 결정하며 시간 유/무를 함께 실행한다.

## 배경 노출량을 바꾸는 CNN 학습 대조군

과도한 희귀 클래스 반복과 배경 다양성 부족 가설을 검증하기 위해, 동일 positionCNN에서
train100k·8,000업데이트·batch128·LR5e-5·seed8915로 추가 학습한다.
균등 클래스 샘플링과 원 학습 분포의 제곱근에 비례한 샘플링을 비교한다.
희귀 클래스를 완전히 무시하는 자연 빈도 학습이 아니라 배경/흔한 서비스 노출을 완만하게 늘린다.
두 조건의 사용 가능 행·초기 모델·업데이트 수·손실은 같고, 뽑는 빈도가 다르므로 실제 배치 행은 다르다.
보정 시에도 각각의 실제 샘플링 사전확률을 사용한다. 이것은 구조 효과가 아니라 샘플링/추가 학습 효과다.
먼저 시간 포함 한 쌍만 확인하고, 기존 최고 첫30 CNN보다0.2%p 이상 나으면 시간 제외에도 반복한다.
확인셋을 열기 전에 결정하며, 개선하지 못하면 더 확대하지 않는다.

## 공식 전체 자료에서 학습 표본 추가 — 확인셋 개봉 전 결정

M 5천만 행보다 큰 공식 ORIG 194,296,462행 자료를 확인했다. 기존 학습 3,388,608행을
모두 보존하고, 기존 크기·방향 그룹 해시의 학습 구간0에 속하는 추가 행만 사용한다.
서비스당 최대100,000행, 배경3개는 각각 최대200,000행으로 제한한다.
모든 기존 학습 ID의 라벨·첫30패킷·전체 흐름 통계가 원본과 일치해야 진행한다.
추가 행 수와 새로운 패턴 그룹 수를 별도로 기록하며, 새 행이 모두 독립적인 표본이라고 가정하지 않는다.
보정·개발 검증·새 확인셋·기존 참고 시험은 그대로 둔다.

자료 증가 효과는 동일 positionCNN 초기 모델에서 M/확장 자료로 각각16,000업데이트,
batch128·LR5e-5·weight_decay.01·seed8916, 마지막 체크포인트 고정으로 비교한다.
샘플링 방식은 앞선 M의 시간 포함8,000업데이트 대조군에서 검증 점수가 높은 방식을
두 자료 조건 및 시간 유/무에 공통 적용한다. 클래스 추출 순서의 해시가 같아야 한다.
실제 행 추출 순서는 자료 풀이 달라 다르다. 샘플링 사전확률은 기존 M 분포에 고정한다.
두 조건 모두 기존 모델의 추가 학습이므로 기존48,000업데이트 모델과의 차이를 순수 자료 효과로 부르지 않는다.

통계 트리도 M100k/확장 자료에서 같은400회·깊이7로 비교한다.
각 시간 조건에서 CNN자료2종×트리자료2종의 고정 출력 결합을 .25/.5 비중으로 비교한다.
자료 효과와 결합 효과를 나누어 기록하고 최종 선택은 전체53 Macro-F1로 한다.
확인셋 채점은 이 비교와 전체 보정자료를 사용한 최종 선택이 끝난 뒤 한 번 진행한다.

추가 확인셋은 ORIG의 해시 구간2이면서 고정 ID 우선순위<.25, 기존 M·XS 전체에
없던 행으로 미리 예약한다. 클래스당 수를 맞추지 않고 XS와 같은 패턴 그룹도 제거하지 않는다.
기존 M의 새 확인셋은 XS 패턴을 제외한 조건부 코호트이므로, 이 추가 확인셋으로
그 제외 조건 없는 자료에서 확인한다. 여전히 같은 공개 수집 환경이므로 외부 위치 검증은 아니다.
이 추가 확인셋의 라벨·점수는 모델 선택에 사용하지 않고, 이전 모델과 최종 후보를 모두 고정해 평가한다.

## 복호화 없이 보이는 QUIC 헤더 정보의 추가 대조군

공식 스키마와 RFC9000의 long header/Initial 형식을 확인하고, 전체흐름에만
QUIC_CLIENT_VERSION, QUIC_VERSION, QUIC_TOKEN_LENGTH, QUIC_ZERO_RTT 네 필드를 추가한다.
버전은 0/1/v2/기타의 원핫, 토큰 길이·0-RTT 수는 log1p 및 존재 여부로 총12차원이다.
토큰 값·Connection ID·SNI·User-Agent·TLS 확장·IP·포트는 추가하지 않는다.
0-RTT는 패킷 유형의 관측 수이며 패킷간 시간간격이 아니다. 시간 제외 조건에도 넣는다.
이는 원래 크기·방향·시간 통계에 더 많은 입력 정보를 주는 조건이며 구조 개선과 구분한다.

확장 자료의 통계69 트리와 동일한 행,400회·깊이7·seed4815·나머지 조건으로
시간 유/무 한 쌍만 학습한다. 같은 기존 CNN+트리25%에서 특징 추가 효과를 비교한다.
추가 학습한 CNN과의 .25/.5 결합도 같은 검증으로 선택하며 확인셋을 열기 전에 확정한다.
공식자료의 네 필드만 명시적으로 추출하여 ID로 맞추고, ID는 정렬·정합 검증에만 사용한다.
새 모델이 이 입력을 필요로 하면 배포 API에서 해당 네 필드를 명시적으로 요구한다.

출처: https://cesnet.github.io/cesnet-datazoo/features/ ,
https://www.rfc-editor.org/rfc/rfc9000.html#section-17.2 .

## Joint packet/flow residual extension, declared before confirmation

Four Colab-only candidates: stats69 and stats69+visible12, each time±.
Start the same original positionCNN checkpoint as expanded_control/data.
Same augmented eligible IDs, sqrt(M prior) class sampling, seed8916, batch128,
16000 additional updates, base LR5e-5 cosine schedule, weight decay.01.
New metadata128 and packet128 projections feed a residual256→53 head,
zero-initialized final layer; added-head LR5e-4. No early stopping.
Exact per-batch row and label hashes must match expanded_data.
Compare stats vs visible for the extra-header effect, and joint vs late-fused
CNN/tree for fusion architecture; latter also changes optimizer/model family.
Do not call first30-only vs context a pure same-input architecture comparison.
All choices use existing calibration/selection; no new confirmation access.

## Visible first30 packet-type sequence extension (before confirmation)

The dataset QUIC_PACKETS[30] bitmap has public-header flags Initial1,0-RTT2,
Handshake4,Retry8,VersionNegotiation16 and the QUIC bit128. Each position
is split into6bits; append6counts and6first-occurrence positions =192features.
No token/CID values or TLS contents. QUIC_MULTIPLEXED is explicitly excluded
because current exporter detection consults SNI. These are additional inputs,
not a pure same-input architecture improvement. Original/source ID, label and
PPI are checked for every prepared row; all partitions remain unchanged.

Compare first30 CNN +type-sequence residual head, and whole-flow CNN +
stats69+visible12+type-sequence head, each time±. Same original positionCNN
start, augmented eligible pool, sqrt(M prior), seed8916, batch128,16k updates,
baseLR5e-5/headLR5e-4 as context controls; fixed-final checkpoint. Exact draw
hashes must match expanded_data. The first30 condition uses neither whole-flow
counters nor the full-flow4visible fields. First-occurrence feature uses1 for
absence; raw event positions do not assume exact PPI alignment.

Source: https://github.com/CESNET/ipfixprobe/blob/master/src/plugins/process/quic/src/quic_parser.hpp
(flags blob78f30c4c6d91fd88e1b2fe15cfbf737dfacc1a9c),
https://github.com/CESNET/ipfixprobe/blob/master/src/plugins/process/quic/src/quic_parser.cpp
(parser blob7f01f83015833761f44b10e453053a3c7a685080),
https://cesnet.github.io/cesnet-datazoo/features/ .

Before confirmation, also compare fixed .25/.5 tree blends for context_stats+stats,
context_visible+visible, and context_events_full+visible, each time±. These keep
the union of observed inputs equal to the corresponding joint model; no extra
model training. First30 event model+stats/visible is a whole-flow condition.

## Bounded capacity control added before freeze (2026-11-16 KST03:14)

After the event probes, select the strongest augmented depth7 stats/visible
candidate separately for time± using development probe only. Train its tree
again at max_depth9, keeping exact training IDs, sample weights, seed4815,
400 rounds, eta.05, max_bin128 and every other tree parameter unchanged.
Keep its neural checkpoint fixed and compare tree weights.25/.5. Original
MLP/position CNN blends remain controls through the existing experiment runner.
This changes model capacity and computational cost, not data size or updates.
No confirmation results are used to choose the scope/checkpoint. Two tree fits,
not an unbounded depth/round search. Full candidate review waits for both.

## Expanded-data sampling control (before freeze)

The sqrt-prior16k continuation saw only271,784 newly added source rows despite
a pool expansion of1,345,801. Add exactly two uniform-class continuations,
time±, to isolate exposure allocation on the expanded pool. Preserve the
original positionCNN start, same augmented row IDs, seed8916,16k final updates,
batch128, AdamW/LR schedule/weight decay. Change class probabilities only.
Compare each against expanded_data (sqrt sampling) and with the strongest
available augmented tree, fixed weights.25/.5. No early stopping; intermediate
validation observations do not choose checkpoints. Replay actual coverage,
checking saved batch hashes. Run after the two depth controls; all remain
development probes. Final model review waits for uniform_experiments.tar.gz.
