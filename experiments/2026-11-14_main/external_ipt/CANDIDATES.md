# 외부 공개 데이터 점검 — 2026-11-15

목적은 실제 수집 환경 변화에서 첫 최대 30패킷의 시간간격(IPT)이 분류에 도움이 되는지 확인하는 것이다. 공개 데이터가 있다는 것과 우리 20개 서비스 모델을 그대로 평가할 수 있다는 것은 다르다.

| 후보 | 직접 확인한 자료 | 이번 결정 |
|---|---|---|
| ITC-Net-Blend-60 | 원저자 A·B·E 배포본에서 6개 관련 앱 후보를 점검. 원본 PCAP 및 배포 SHA256 확인. 기기·사용자·지역·ISP·앱 버전이 다른 시나리오 제공 | 3개 앱에 대해 새 동일 구조 CNN의 IPT 대응 비교 실행. A 학습/캡처 단위 검증, B·E 외부 시험 |
| UC Davis QUIC | 원저자 Drive의 script-triggered ZIP 7,128,213바이트, human-triggered ZIP 4,208,250바이트 확보. 각각 150개/83개 라벨별 흐름 텍스트. 시각·상대시간·길이·방향 4열 | 사용 행태 변화의 보조 후보로 보존. 이번 네트워크 환경 검증에는 ITC 우선. 현재 확보 텍스트만으로 QUIC 버전·원본 패킷 헤더·환경별 세부 분할을 확인할 수 없음 |
| CESNET-QUIC22 | 현재 공개 사전학습 가중치의 원천 자료 | 독립 외부 검증으로 사용하지 않음 |

ITC는 앱 실행에 귀속된 트래픽 라벨이다. CESNET의 연결 서비스/도메인 범주와 같다고 간주하지 않는다. 따라서 기존 20종 분류 헤드 대신 3종 앱 헤드를 새로 학습한다. 이는 **외부 데이터에서 입력 특징 효과를 재현하는 실험**이며, 기존 CESNET 모델의 무적응 전이 성능 검증은 아니다.

## 원본 점검에서 드러난 제약

- Discord·Spotify: B/E에서 다운로드한 해당 앱 캡처의 UDP와 인식 가능한 QUIC 헤더를 점검했다. 이번 추출 기준을 만족하는 QUIC 표본을 확보하지 못했다. 해당 앱이 일반적으로 QUIC를 사용하지 않는다는 뜻은 아니다.
- Snapchat: B에는 Q050과 v1, E에는 v1이 관찰됐다. 이번 범위를 YouTube·Instagram·Google Play Store로 제한했다.
- Instagram E는 v1이 아니라 `0xfaceb002`(mvfst)였다. 최초 v1 중심 점검의 미검출을 무트래픽으로 취급하지 않았다. 알려진 버전과 공개 Initial 구조·응답 CID 대응을 확인해 포함했다.
- 수많은 패킷 또는 논문의 1초 단위 흐름 조각을 독립 학습 연결 수로 세지 않았다. 각 캡처의 UDP 양방향 튜플에서 시작 Initial부터 첫 최대 30개를 한 번만 사용했다.
- 클라이언트 Initial, 이에 대응하는 서버 Initial, 최소 10개 패킷이 있는 연결만 유지했다. 패킷 내용은 복호화하지 않았다. 버전이 섞이거나 클라이언트 CID가 바뀌는 튜플, 잘린 데이터그램, 시간 역전은 제외한다. 이동/튜플 재사용을 완전히 복원하는 범용 QUIC 추적기는 아니며 보수적으로 표본을 제한한다.
- A에서 앱당 1,000/2,000개를 확보할 수 없다. 마지막 유효 캡처를 검증으로 분리하면 학습 후보는 Google Play 29, Instagram 94, YouTube 104개다. 공통 예산 **29개/앱**으로 비교하므로 소규모 예비 외부 검증이다.
- 같은 사용자·기기·ISP·앱 버전 등이 함께 바뀐다. 결과를 위치 또는 IPT만의 인과 효과로 해석하지 않는다. 버전은 입력에 넣지 않지만 패킷 패턴에 영향을 줄 수 있다.

## 고정한 비교

- A: 앱별 마지막 유효 캡처를 검증(10/31/31개)으로, 앞선 캡처를 학습 후보로 사용한다. 캡처를 잘라 학습/검증에 섞지 않는다.
- B: Google Play 25 / Instagram 120 / YouTube 51 = 196개 외부 시험.
- E: Google Play 20 / Instagram 22 / YouTube 67 = 109개 외부 시험.
- 두 군 각각 29개×3앱, 시드 701·702, 2,000회 업데이트·128,000개 표본 노출·50회 동일 검증 기회. 원래 CESNET의 20종/1,000개/15,650회 실험과는 **다른 외부 소규모 조건**이다.
- 같은 공개 backbone·새 3종 헤드 초기값·학습 데이터·배치 순서를 사용한다. 차이는 학습 첫 배치부터 IPT 채널을 사용하는지 여부다.
- 시험 데이터는 Colab 학습 묶음에 포함하지 않는다. 모든 모델 선택 후 가중치를 내려받아 동일 로컬 CPU에서 B/E를 평가한다. 시험 점수로 재학습하거나 설정을 조절하지 않는다.
- 매 환경/시드에서 +1%p 이상 개선하고 합산의 대응 캡처 bootstrap 구간이 0을 넘으면 포함을 지지하는 외부 근거로 해석한다. 반대이면 제외를 지지한다. 엇갈리거나 불확실하면 미확정으로 남긴다. 이 규칙도 3개 앱 밖에 대한 보장은 아니다.

## 원출처

- [ITC 데이터 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC11179189/)
- [공식 상세 수집 설명](https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/29f63c94-5481-4bdc-bfc6-31442606f005)
- 공식 배포: [A](https://data.mendeley.com/datasets/ssv23kfcgs/3), [B](https://data.mendeley.com/datasets/3zggb53m4x/3), [E](https://data.mendeley.com/datasets/gdtnnfyr7s/3)
- [UC Davis 원저자 저장소](https://github.com/shrezaei/Semi-supervised-Learning-QUIC-), [공개 자료](<private-drive-link>), [논문](https://arxiv.org/abs/1812.09761)
- [CESNET 입력 정의](https://cesnet.github.io/cesnet-datazoo/features/), [QUIC v1 헤더 규격](https://www.rfc-editor.org/rfc/rfc9000.html#section-17.2), [Zeek의 mvfst 버전 매핑](https://docs.zeek.org/en/v8.0.10/scripts/base/protocols/quic/consts.zeek.html)

API 응답·공개 파일 목록·해시는 `discovery/`, 원본은 `raw/` 및 `pcaps/`, 연결 추출 결과와 제외 사유는 `data/extraction.json`, 학습 전 고정 설정은 `protocol.json`에 있다.
