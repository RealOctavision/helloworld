# 재현 순서

작업 경로는 experiments/2026-11-07_overnight_bridge/vintage_target_adaptation이다. 정확한 날짜 멤버는 기존 영수증의 Zenodo 공식 레코드 10728760, archive_members.json 및 archive_tail.bin을 사용해 찾았다. 공개 HDF5 시작 1,024바이트로 확인한 XS 크기가 1.5 GB를 초과했다. 기존 보관된 W47은 새 날짜 전체 대신 사용할 수 없어, 공식 ZIP에서 각각 일요일 한 날의 local header 포함 byte range만 다운로드했다. 양일 모두 원 CSV.gz를 압축 상태로 보관한다. HDF5, Zenodo 로컬 ZIP 헤더 probe, 두 실제 멤버 네 번의 응답 body를 합해 **801,526,917바이트**이다(1,024 + 200 + 400,836,950 + 400,688,743). HTTP 헤더 및 302 리디렉션 전송은 여기에 포함되지 않으며 한도와의 차이는 698 MB 이상이다. W44/W45를 재다운로드할 필요는 없다. full-file MD5는 검증하지 않았다.

학습용·채점용 자료 생성, SHA 확인, 각 모델의 정렬된 원 확률 계산, 보정 계수 봉인과 단회 채점의 호출 순서는 run_stages.sh에 있다. Python 3.12 데이터 환경(data/.venv)에서는 pandas를 사용해 APP 열을 제외한 ID·TIME_FIRST와 이후 ID·PPI·PPI_LEN만 읽는다. 선별한 ID의 라벨만 원 CSV에서 별도로 구한다. 모델 환경(.venv)은 torch CPU 단일 스레드, 보정은 scipy L-BFGS-B, BLAS 1스레드다. 새 평가를 또 추출하지 않고 score_receipt.json의 대상 입출력 SHA와 기존 20개 경우의 저장된 혼동표를 검산할 수 있다. 라벨 순으로 층화하거나 응답이 좋은 예산 혹은 모델을 고르는 단계는 없다.

- PROTOCOL.md, score_spec.md, lock.json: 원본, 선결정 절차, 가중치 및 해시
- W44_source.json, W45_source.json: 공식 범위, 압축 크기 및 CRC32, 파일 SHA-256
- purchase_selection.json, test_selection.json: 날짜·PPI와 종전 노출 제거, 선정 순위, 중복표
- purchase_label_receipt.json, test_label_receipt.json: 실제 질의한 APP, 적격 분모 및 날짜 게이트
- purchase_inference.json, test_inference.json: 원 확률, 모델·원 ID·배열의 SHA
- fit_receipt.json, fitted_rules.npz, score_open.json, score_receipt.json: 구매 데이터 적응, 1회 채점 동결
- summary.csv, paired_gaps.csv, two_seed_means.csv, services.csv, heldout_predictions.npz: 원값·변화·경보·정오 교차 건수

동일 릴리스 ID와 PPI 중복은 제외하되 다른 릴리스 숫자 ID만 일치하면 남긴다. 예전 QUIC22 W46 공개 사전학습의 원시 ID/PPI는 없어서 점검할 수 없다. 학습·선택 후보 파일을 개별 읽어 측정한 직접 중복과 더 넓은 QUICEXT25 인덱스 중복의 합집합을 사용한다. 11월 13일은 이 연구의 첫 채점이지만 네트워크 운영 미래 예측이 아니라 후년 모델로 과거 환경의 두 일요일 사이에 보정한 것이다.

공식 README의 Dataset structure 단락에 따르면 CESNET이 공개한 CSV 자체가 이미 서비스별로 일부를 표집한 saved 자료이다. 본 연구에서는 그 공개 파일 안에서 다시 무작위로 구매·평가했다. 이틀의 원망 seen/saved 서비스별 일자 통계와 입력 품질·기존 노출 제거 뒤의 적격 모집단 비율을 갖고 있지 않다. 따라서 일반 Macro-F1·정확도는 해당 일요일 공개 파일의 유효·비노출·혼합20 조건부 값이다. CESNET 원망의 자연 트래픽 값 또는 라이브 환경의 무작위 256건 구매로 복원할 수 없다. 별도 날짜 통계 멤버는 전송하지 않았다.
