# 패킷 보존 + 유형 입력 CNN 비교

고정한 M2 구조와 학습 조건에서 실제 유형과 흐름 내 무작위 유형을 비교했다. 아래 수치는 5개 단일 모델의 평균이며 앙상블 결과가 아니다. ±는 시드 표준편차다.

| 학습→평가 | 흐름 수 | 기존 CNN | 실제 유형 | 무작위 유형 | 실제−기존 (%p) | 실제−무작위 (%p) |
|---|---:|---:|---:|---:|---:|---:|
| 202501→202504 | 379,194 | 53.835 ± 1.736 | 53.756 ± 1.454 | 53.798 ± 1.661 | -0.078 [-0.496, +0.340] | -0.041 [-0.397, +0.315] |
| 202407→202411 | 651,644 | 54.412 ± 0.759 | 54.445 ± 0.829 | 54.513 ± 0.773 | +0.033 [-0.081, +0.146] | -0.068 [-0.286, +0.151] |
| 202407→202412 | 354,804 | 55.205 ± 0.582 | 55.221 ± 0.660 | 55.267 ± 0.602 | +0.016 [-0.137, +0.170] | -0.046 [-0.274, +0.181] |

차이 뒤의 구간은 같은 시드끼리의 차이에 대한 paired-t 95% 구간이다. 5개 시드의 불확실성이며 새 기관·새 월 전체의 불확실성은 아니다.

## 사전 고정한 판단

Advance as a promising paper-method candidate only if typed improves raw mean Macro-F1 by >=2 percentage points in EACH November and December target, paired seed t95 lower >0 versus BOTH raw and shuffled in EACH month, and April typed-raw mean >=0. This is a screening rule, not proof of novelty or publication readiness. Otherwise report size/sign and reject or downgrade accordingly.

통과: **False**.

## 입력과 학습

- 원래 첫 30개 PPI의 크기·방향·IPT·순서·패딩을 모두 보존한다. 제거, 재배열, 보충을 하지 않는다.
- 공개 QUIC22 사전학습 M2의 32차원 패킷 임베딩에 7개 유형 채널의 선형 임베딩을 더한다. 새 224개 가중치는 0으로 초기화한다. 원본 695,593개, 실제/무작위 695,817개 파라미터다.
- 유형: Initial, 0-RTT, Handshake, Retry, Version Negotiation, fixed bit, 유효 위치의 기록 비트 없음. 복수 유형을 동시에 표시한다. 128을 확정 1-RTT로 해석하거나 인증서/응용 바이트를 추정하지 않는다.
- 무작위 대조군은 같은 흐름의 유효 위치끼리 완전한 유형 벡터를 순열한다. 유형별 개수와 조합을 보존하므로 서비스와 상관된 흐름 수준 정보는 남는다. 학습/검증/평가의 순열은 독립이며 epoch마다 재추첨하지 않는다.
- 각 학습 월에서 모델/시드당 20개 서비스 × 200개 = 4,000개 학습, 별도 2,000개 검증. 공개 사전학습을 제외한 추가 라벨 예산은 모델 한 번의 학습과 검증을 합쳐 6,000개다. 시드마다 학습 표본이 달라 전체 실험의 고유 라벨 수가 6,000개라는 뜻은 아니다. 기존 source-month curation을 그대로 재사용한다.
- 시드 801–805, AdamW lr=1e-4, batch 128, 50 epochs/1,600 updates, warmup 5 epochs + cosine. BN running stats 고정, affine/GeM p 포함 전체 가중치 학습. source validation Macro-F1, CE, 더 이른 epoch 순 선택.
- 기존 raw 10개 체크포인트를 해시로 고정해 재사용하고 실제/무작위 20회를 새 학습했다. 기저 초기 가중치, 학습·검증 ID, 라벨, 배치순서, 총 업데이트를 대조했다. 1월→4월 raw 예측은 이전 실행과 행별로 정확히 일치한다.
- 20회 학습 완료 후에만 45개 미래월 예측을 실행했다. 평가 결과에 따라 구조·학습률·유형 정의를 바꾸지 않았다.

## 중복 제외와 유형별 결과

common_unseen은 해당 시드 source 학습 또는 검증의 원본 PPI와 완전히 같은 평가 입력을 세 모델에서 공통 제외한다. 사용자·장치·세션 독립성을 보장하는 조건은 아니다.

| 학습→평가 | 중복 제외 실제−기존 | 중복 제외 실제−무작위 | 0-RTT 관측군 실제−기존 | 비관측군 실제−기존 |
|---|---:|---:|---:|---:|
| 202501→202504 | -0.078 | -0.041 | -0.091 | -0.076 |
| 202407→202411 | +0.033 | -0.068 | +0.024 | +0.013 |
| 202407→202412 | +0.016 | -0.047 | +0.085 | -0.015 |

유형별 부분집합에 없는 서비스는 full-20 Macro-F1에서 0으로 계산한다. 서비스별 지지 수 및 존재 클래스 수는 JSON에 기록했다. 비관측군을 완전 핸드셰이크/인증서 전송군이라고 부르지 않는다.

## 시간 검증 범위

July to November and December 2024, not used to select this method or its hyperparameters. Both months are evaluated and reported; neither is used to select the other.

All 12 months type prevalence already inspected. Other historical project experiments used November and December. These are held out from this method comparison/selection and source training, NOT completely untouched data, an external institution, or prospective validation.

1월→4월은 이미 본 재현 구간이다. 7월→11월·12월은 이번 방법 선택과 모델 학습/체크포인트 선택에서 제외한 시간 구간이지만, 프로젝트 전체에서 완전히 처음 보는 데이터는 아니다. 한 수집망, 한 pretrained CNN, 한 예산에 대한 후향 확인이다.

## 재현 산출물

protocol.json, preflight.json, prepared/manifest.json, fits/*/best.pt 및 history.json, evaluation/*_pred.npz, scores.csv, services.csv, summary.json. 초기 preflight의 type_signal_after_update는 train-mode dropout도 포함하므로 유형 효과의 증거로 사용하지 않는다. 별도 eval-mode 입력 민감도 검사를 verification.json에 기록한다.

추가 학습 20회의 기록 시간 합: 46.4분. 최종 연구 판단은 REVIEW.md 참조.
