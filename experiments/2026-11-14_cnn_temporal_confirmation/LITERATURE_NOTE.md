# 방법 차별성에 대한 추가 확인

2026-11-14, 모델 학습 중 확인. 실험 조건은 이 검색 전 이미 고정했으며 결과에 따라 변경하지 않는다.

- Zhan et al., **Website Fingerprinting on Early QUIC Traffic**, Computer Networks / arXiv:2101.11871v2 (2021), §4.3은 프로토콜별 핸드셰이크 차이를 없애기 위해 핸드셰이크 다음 패킷부터 대화 끝까지 트래픽을 잘라 사용한다. §5.2는 그 이후 패킷 순서 및 시간 간격 특징을 설명한다. 따라서 QUIC에서 핸드셰이크를 제거하고 뒤의 순서를 이용하는 발상 전체를 최초라고 주장할 수 없다. 이 연구는 제어된 웹사이트 방문 실험으로, 현재의 첫 30개 데이터그램 예산·0-RTT 혼재·실제 ISP 서비스 시간 변화 실험과 동일하지는 않다. [원문](https://arxiv.org/html/2101.11871#S4.SS3)
- Okonkwo et al., **A Graph Representation Framework for Encrypted Network Traffic Classification**, Computers & Security 148:104134 (2025), 데이터 처리에서 핸드셰이크를 제거한 뒤 패킷 순서를 이용하는 그래프를 구축한다. 일반 암호화 트래픽의 제거 전처리가 기존 발상이라는 추가 근거이며, 현재 QUIC 비트 마스크 규칙의 선행 구현이라고 단정하지 않는다. [저자 공개 원고](https://zhehou.github.io/papers/A-Graph-Representation-Framework-for-Encrypted-Network-Traffic-Classification.pdf)
- Luxemburk et al., **Encrypted traffic classification: the QUIC case**, TMA 2023, §VI-A는 초기 8개 PPI를 0으로 하는 기준선이며 흐름 통계는 유지한다. 현재 비교의 zero8은 같은 제거 아이디어를 PPI-only CNN에 적용한 통제 기준선이다. 기존 논문의 전체 시스템을 그대로 재현한 것이 아니다. [원문](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf)

이 확인은 모든 문헌을 망라한 체계적 조사나 신규성 보증이 아니다. CNN·시간 구간 재현에 성공하더라도 가능한 기여는 제한된 관측 예산에서 유형별 제거의 효과·손실·적용 조건을 실증하는 쪽으로 좁혀야 한다.
