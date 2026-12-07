# 취약8 후속 분류 모델

패킷 내용·주소·도메인 없이53종을 예측한다. 학습은 Colab에서 수행했다.
`version="selected"`는 새 확인셋을 열기 전에 validation으로 고른 모델을 사용한다.
`version="new"`와 `version="legacy"`로 이번 후보와 이전 모델을 비교할 수 있다.

```python
from inference_api import Predictor
model = Predictor("whole_flow_with_ipt", device="cpu")
labels = model.predict(ppi, flowstats37)
names = [model.classes[i] for i in labels]
```

트랙은 `first30_no_ipt`, `first30_with_ipt`, `whole_flow_no_ipt`,
`whole_flow_with_ipt`다. 첫30 트랙에는 `flowstats37`을 생략할 수 있다.
이번 새 후보의 필요한 입력은 다음과 같다.

|트랙|입력|
|---|---|
|first30_no_ipt|ppi|
|first30_with_ipt|ppi + quic_packets=유형30개|
|whole_flow_no_ipt|ppi + flowstats37 + quic_metadata=헤더요약4개|
|whole_flow_with_ipt|ppi + flowstats37|

시간 제외 트랙은 PPI의 시간 채널과 flowstats37의 시간 관련 열을 사용하지 않는다.
PPI는[N,3,30]이고 순서는 IPT밀리초,방향,크기다. 패딩은0,
방향은±1,크기는0..1500 정수,IPT는0..65000이다.
전체흐름37열의 정확한 순서는 manifest.json의 flowstats37_order를 따른다.
바이트·패킷·히스토그램은 원래 계수이며 DURATION_seconds는 초 단위다.
히스토그램 구간은 CESNET PHIST 정의를 사용한다: https://cesnet.github.io/cesnet-datazoo/features/
전체흐름 특징과 첫30패킷에서 계산한 통계는 다르다.
통계 트리 또는 신경망의 scope가`visible`이나`events_full`인 새 후보는 QUIC_CLIENT_VERSION, QUIC_VERSION,
QUIC_TOKEN_LENGTH, QUIC_ZERO_RTT 순서의 정수[N,4]를 추가로 요구한다.
이는 토큰 값이 아니라 길이, 0-RTT의 시간값이 아니라 패킷 수다.
context_events 모델은 첫30패킷의 QUIC_PACKETS 비트맵 정수[N,30]도 요구한다.
Initial1,0-RTT2,Handshake4,Retry8,VersionNegotiation16,QUIC bit128의 OR 값이다.
QUIC_MULTIPLEXED, SNI와 TLS 내용은 입력에 포함하지 않는다.
다른 모델에는 해당 추가 입력을 생략할 수 있다. 버전은 원래 uint32 값을 전달한다.
버전 필드는 uint32/uint64 배열로 보존한다. float32로 먼저 변환하면 버전 값의 정밀도를 잃을 수 있다.
macOS에서 PyTorch/XGBoost OpenMP가 충돌하면 동봉 macos_python.py를 사용한다.

성능과90%달성 여부는 상위 RESULTS_KO.md와 overall_results.csv를 확인한다.
이 폴더를 제공했다는 사실 자체가90%달성을 뜻하지 않는다.

## 고정 후 확인한 성능

기존 M·XS에 없는 원본 행의 확인셋에서 전체50서비스+3배경을 모두 유지했다. 모델 선택은 이 확인셋을 열기 전에 개발 검증으로 끝냈다. 아래는 동일 표본에서의 비교다.

|트랙|이전 Macro-F1|새 후보 Macro-F1|검증에서 고른 기본값|
|---|---:|---:|---|
|first30_no_ipt|85.2000%|85.4852%|new|
|whole_flow_no_ipt|86.2998%|87.2045%|new|
|first30_with_ipt|86.1644%|86.7223%|new|
|whole_flow_with_ipt|87.1441%|88.3021%|new|

시험 표본 수: 3,141,375행. 사전에 고른 주 트랙: `whole_flow_with_ipt`. 같은 수집 환경의 자료이며 외부 네트워크 성능이나 학습 시드 변동까지 검증한 것은 아니다. 첫30 모델과 전체흐름 모델은 필요한 관측 시간이 다르다.

자료: [CESNET-QUICEXT-25](https://zenodo.org/records/17249078). 기반 모델: [CESNET models](https://github.com/CESNET/cesnet-models). 서비스 라벨·주소·SNI·행ID를 예측 입력으로 전달하면 안 된다.

신규 시험 행 중 8.46%는 과거 XS 검증에 있던 첫30 크기·방향 패턴을 공유한다. 이번53종 지도학습 풀의 패턴과는 중복이 없다. 공개 기반 모델의2022년 사전학습 자료까지 중복 검증한 것은 아니다. 완전히 새로운 패턴만의 평가와는 다르며, 별도 M 새 패턴 확인셋 결과는 상위 보고서에 함께 제공한다.

## 로컬 실행 확인과 제한

새 기본 모델4개는 각각 M 새 패턴 확인셋의4096행에서 보관한 Colab GPU 예측과 CPU 예측이 전부 일치했다. 시간 제외 모델의1024행에 대해 패킷간 시간과 전체흐름 시간 통계를 바꿔도 예측은 동일했다. 이 표본의 일치가 모든 입력에서의 수치적 동일성을 보장하지는 않는다.

비교용 이전 whole_flow_with_ipt 모델은4096행 중1행에서 CPU 예측과 보관한 GPU 예측이 달랐다. 이전 배포 폴더를 그대로 실행해도 동일한 CPU 결과가 나와 이번 포장 코드만의 문제는 아니었다. GPU 원점수는 세션 종료로 회수하지 못했으므로 차이의 원인을 확정하지 않았다. 따라서 새/이전8개 모델 전체의 완전 일치 검사는 통과하지 않았으며, 이전 모델의 CPU 점수와 보고서의 Colab 점수를 완전히 동일하다고 주장하지 않는다. 보고서의 성능 수치는 보관한 Colab 예측으로 계산했다. 동봉 verification.json과 legacy_parity_*.json에 실제 결과를 기록했다.
