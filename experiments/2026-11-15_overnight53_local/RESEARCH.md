# 이번 로컬 실험에 반영한 연구 근거

2026-11-15 확인. 논문 수치의 데이터셋·분할·지표가 우리 53범주 자연 빈도 Macro-F1과 다르면 직접 비교하지 않는다. 아래는 재현했다고 주장하는 목록이 아니라 후보 선정 근거다.

| 연구 | 확인한 핵심 | 이번 실험에 적용/보류 |
|---|---|---|
| [Universal Embedding Function… (TNSM 2026)](https://arxiv.org/html/2502.12930v2) | QUIC 메타데이터의 공개 임베딩과 전체 미세조정. downstream에서 BatchNorm 통계를 고정. 단순 입력 공간 분류기도 강할 수 있음 | 공개 QUIC22 초기화, frozen-BN 미세조정 대조군. 과거 QUICEXT에 학습된 자체 가중치 재사용 금지. 패킷 원형 특징 대조군 추가 |
| [The Split Protocol Decides the Result (2026-11 preprint)](https://arxiv.org/abs/2611.06290) | 분할 축의 영향이 코퍼스마다 다름. 일부 데이터에서 같은 capture의 흐름이 양쪽에 섞이면 점수가 크게 변함 | SIZE/DIR 정확 입력 그룹 분할. 이것만으로 세션/서버/수집 위치 독립성을 입증한다고 해석하지 않음 |
| [Understanding Self-Supervised Representation Learning… (2026-11 preprint)](https://arxiv.org/html/2611.07452v1) | 관측 가능한 구조와 cross-view 감독이 중요. 암호화된 바이트의 문맥 예측에 한계가 있음 | 원본 바이트가 없는 현재 PPI에 byte-BERT를 억지로 적용하지 않음. 자체 사전학습은 감독 학습과 같은 구조의 대조군을 둘 때만 유용성 판단 |
| [FlowCLIP (2026)](https://arxiv.org/html/2606.17746v4) | 도메인 텍스트와 메타데이터 표현을 정렬하는 사전학습. SNI를 추론 입력으로 사용하지 않는 설정 | 기존 자체 FlowCLIP 시도는 읽기층 이득은 있었지만 자연 빈도 성능이 낮았음. 새 분할을 이미 본 과거 encoder를 재사용하지 않고, 대규모 재사전학습은 우선순위를 낮춤 |
| [When Handshakes Go Dark / FLARE (2026-11 preprint)](https://arxiv.org/html/2611.12442v1) | 패킷 의미 구조와 방향성 길이를 융합. 메타데이터만 있는 CESNET에서는 길이 경로만 사용 | 내용 복호화·IP/SNI 입력 없이 길이/방향의 위치 구조를 보존하는 읽기층 실험. 논문의 균등 표본 47종 실험과 우리 자연 빈도 53종 결과는 동등 비교하지 않음 |
| [Maximum Likelihood with Bias-Corrected Calibration… (ICML 2020)](https://proceedings.mlr.press/v119/alexandari20a.html) | label shift 추정에서 보정의 중요성 | 먼저 정적 class-prior 판정 보정. 현재 단계에서는 시험 데이터를 이용한 EM 적응을 넣지 않아 고정 모델의 효과를 분리 |
| [Long-tail Learning via Logit Adjustment (ICLR 2021)](https://arxiv.org/abs/2007.07314) | class prior를 고려한 판정/학습 조정 | 이미 클래스 균등 학습한 모델이 희귀 서비스를 과예측하므로, 희귀 클래스를 또 무조건 증폭하지 않음. train natural prior와 실제 sampler prior의 차이를 보정하고 강도는 calibration에서 선택 |
| [Decoupling Representation and Classifier (ICLR 2020)](https://arxiv.org/abs/1910.09217) | 표현과 최종 분류기의 학습 문제를 분리하는 관점 | CNN 구조를 바꾸기 전에 판정 보정과 linear→MLP 읽기층 효과를 분리해 측정 |
| [TabM (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html), [공식 구현](https://github.com/yandex-research/tabm) | 파라미터를 공유하는 MLP 앙상블과 수치 특징 임베딩으로 tabular 모델의 성능/비용 개선 | 위치별 크기·방향·선택적 시간 특징을 입력으로 하는 대조군 후보. 공식 tabm0.0.3, rtdl-num-embeddings0.0.12를 추가했고 실제 학습 결과로 채택 여부 판단 |

우리의 구조 제안은 첫30패킷 CNN의 전역 GeM 읽기층에 앞/중간/뒤 세 구간 평균을 추가하는 것이다. 같은 backbone을 사용하면서 전역 pooling이 버리는 거친 위치 정보를 남긴다. 사전학습 구조가 이 데이터에 최적이라고 가정하지 않는다. 이 조합의 실용적 효과를 검증하는 것이 목적이며, 완전히 새로운 학술 알고리즘이나 전역 최적 구조라는 주장은 하지 않는다.

추가 대조군으로 `PacketMLP`는 크기 이산 임베딩과 위치별 dense 읽기를 사용한다. 외부 사전학습 없이 학습한 모델과 공개 크기 임베딩만 초기화한 모델을 구분한다. 시간 입력이 늘면 입력층 파라미터 수도 늘기 때문에 이 모델의 유무 차이를 파라미터가 완전히 같은 CNN ablation과 혼동하지 않는다.

[GraphMux 연구진의 프로젝트 설명](https://chenhajaj.github.io/projects/encrypted_traffic/)과 [공식 실험 저장소](https://github.com/ArielCyber/graph-mux)는 패킷 시간·방향·길이의 관계를 그래프로 표현하는 연구를 제공한다. 그 모델을 재현했다고 주장하지 않고, 별도의 `PacketGraph` 후보를 만들었다. 첫30패킷을 노드로 두고 시간 순서의 인접 패킷과 같은 방향의 앞/뒤 패킷을 별도로 집계하는 4개 residual block을 사용한다. 전역 masked mean과 3개 위치 구간을 읽고, 파라미터는701,193개로 기준 CNN710,410개와 비슷하다. 공개 초기화를 사용하는 경우 크기·시간 임베딩만 가져오며 CNN 블록 가중치는 사용하지 않는다. 방향 연결을 시간 순서 연결로 바꾼 동일 파라미터 대조군도 가능하도록 구현했다. 성능을 확인하기 전에는 방향 그래프의 이득을 주장하지 않는다.

판정 보정은 calibration에서만 정하고 모델/업데이트/보정 축소 강도는 별도 selection에서 고른다. 최종 test는 마지막에 고정 후보를 평가할 때만 점수를 계산한다. 문헌의 아이디어를 도입했다고 해서 그 논문의 수치를 재현한 것은 아니다.

[FlowSem-MAE (2026-03 preprint)](https://arxiv.org/html/2603.10051v1)는 필드 의미를 유지하는 임베딩과 예측 가능한 정보의 선별을 강조한다. 해당 논문의 프로토콜 필드 전체를 현재 PPI 데이터에서 얻을 수 없으므로 그대로 재현하지 않는다. 메타데이터 타입을 분리하고 관측 불가능한 암호문 재구성을 목표로 삼지 않는 설계 판단에 참고했다.

시간 강건성 후보로 첫30패킷의 양수 IPT 기하평균을16ms에 맞추는 상대시간 입력을 추가했다. 이는 특정 논문의 재현이 아니라 이번 과제의 네트워크 지연 배율 우려에서 도출한 가설이다. 전체 흐름에 같은 배율을 곱했을 때(입력 측정/클리핑 오차가 없으면) 상대시간은 동일하지만 절대 지연이 제공하는 분류 정보는 사라진다. raw IPT와 동일 구조·학습 조건으로 비교한다. 독립 지터, 패킷 손실, 다른 수집 환경에 자동으로 강건해진다는 뜻은 아니다.

원본HDF의PPI dtype은int32이고 IPT는ms이다(첫날 원본768행에서첫IPT0,소수부없음 확인). 현재 기본배율/지터검사는변환후소수값을그대로쓰고0..65000ms로clip한다. 실제exporter의ms양자화까지모사한검사는아니므로, 상대시간모델이유망하더라도이상적배율불변성을실제네트워크불변성으로확대해석하지않는다.

CNN의 지역 연결이 충분한지도 확인하기 위해 `PacketTransformer`를 대조 후보로 추가했다. Graph와 같은 크기·시간 임베딩,32차원 토큰→192차원,2개 pre-norm attention 층(6head,FFN384),masked mean+3구간 읽기층을 사용한다.850,953파라미터로 Graph/CNN과 완전히 같은 용량은 아니다. 공개 초기화는 토큰 임베딩에만 쓰며, 언어모델이나 byte-level 사전학습을 사용하지 않는다. FLARE 등의 패킷 간 의존성 모델링 관점을 참고하되 논문 모델을 재현했다는 주장은 하지 않는다.

[SoftTriple (ICCV2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/Qian_SoftTriple_Loss_Deep_Metric_Learning_Without_Triplet_Sampling_ICCV_2019_paper.html)의 클래스당 여러 중심을 두는 관점도 검토했다. 한 서비스에 여러 트래픽 모드가 있고 배경 클래스가 특히 이질적이므로 후속 읽기층 후보가 될 수 있다. 현재 성과가 나온 CNN/Graph·학습 데이터 확대·시드 재현을 우선하며, **SoftTriple은 구현/재현한 결과가 아니다**.

추가 검토(06:00 KST): [Curv-Tail (2026-09 preprint)](https://arxiv.org/html/2609.32242v1)은 길이의 이산 토큰과 pooling 전 토큰 보존 보조 목적을 제안한다. 현재 CNN/Graph도 정확한 길이 임베딩을 사용한다. 논문은 최대64패킷과 양방향 바이트를 사용하고5패킷 미만 흐름을 제거하므로, 첫30 메타데이터·짧은 흐름 유지 조건의 우리 결과와 직접 비교하지 않는다. 보조 목적과 Lorentz prototype은 이번에 구현하지 않았다. [MambaNetBurst (2026-05 preprint)](https://arxiv.org/abs/2605.11034)는 사전학습 없는 Mamba-2의 가능성을 보이지만 입력이 raw byte여서 현재 PPI-only 실험의 바로 교체 가능한 모델이 아니다. 최신 모델명을 추가하는 것보다 관측 가능한 입력과 동일 평가 조건을 맞추는 것을 우선했다.

밀리초 관측 조건을 별도 확인하기 위해 `stress.py --suite measurement`를 추가했다. 배율 후 정수ms 반올림, 또는 첫IPT/패딩을 제외한 구간에 가산 Gaussian 지터를 주고0..65000ms clip/반올림한다. 기존 multiplicative 검사는 관측된0ms를0으로 보존하지만 가산 검사는0ms→양수 변화도 허용한다. 10k 상대시간 모델은 이상적×4에서약0.045%p만하락했으나,×.25반올림에서는약2.69%p,가산σ10ms에서는약7.36%p하락했다. 같은raw CNN은각각해당반올림조건약9.93%p,가산σ10ms약12.78%p하락했다. 모두selection_probe230207행의합성민감도이며실제외부망성능으로해석하지않는다.

최종 평가 준비 중 추가 검토: [FG-SAT (IEEE TIFS2025, 저자 공개 원문)](https://weihang-wang.github.io/papers/FG-SAT.pdf)는 전송계층 관계 그래프와 환경 간 분포가 안정적인 특징 선택을 다룬다. TCP window/ACK 관계와 L2–4 필드가 포함되어 첫30 QUIC 메타데이터만 가진 현재 입력에 그대로 옮길 수 없다. 이 논문은 기존 실험 이후 읽었으므로 우리 PacketGraph의 사전 설계 근거였다고 소급 주장하지 않는다. 후속 환경 검증에서는 분류에 유용한 특징인지와 환경에 안정적인 특징인지를 구분해 볼 근거다. 이번에 FG-SAT/JSD 선택기를 구현하지 않았다.

[Matched-View Cross-Domain Evaluation… (2026-08 preprint)](https://arxiv.org/html/2608.30000v1)은 동시에 모은 WireGuard 안/밖의 대응 흐름을 비교한다. 같은 트래픽의 표현 변화와 다른 세션의 행태 변화를 분리하려는 수집 설계는 유용하다. 다만 해당 논문은 같은 underlying flow의 두 view를 학습/평가하므로 그 점수를 미관측 세션 일반화로 읽으면 안 된다. 우리가 후속으로 직접 수집한다면 **같은 활동의 네트워크 조건 대응 측정**과 **서로 다른 날짜/기기/세션 홀드아웃**을 함께 갖추는 것이 적절하다(우리의 제안이며 이번에 수행한 실험은 아님).
