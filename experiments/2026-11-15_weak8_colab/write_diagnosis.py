from pathlib import Path
import json,csv
H=Path(__file__).resolve().parent;d=json.loads((H/'diagnostic.json').read_text());amb=json.loads((H/'ambiguity.json').read_text())
notes={
'usercentrics':('짧은 흐름과 배경 트래픽 사이의 경계가 핵심이다. 놓친 사례의 중앙 길이는 14패킷, 맞힌 사례는 30패킷이다. 다만 길이가 긴 사례도 틀리므로 길이만으로 설명할 수 없다.','초기 위치별 패킷 크기, 방향 전환, 연속 송수신 묶음을 보존한다. 배경을 Usercentrics로 잘못 잡는 오탐도 같이 평가한다.'),
'google-imasdk':('Google 배경·광고·Fonts와 넓게 섞인다. 첫30 크기·방향이 다른 라벨과 완전히 겹치는 학습 사례가 23.53%로 특히 높다. 짧은 흐름의 누락도 많다.','세 경쟁 서비스와 구분되는 패킷 순서·방향별 크기와 전체 흐름 정보를 함께 학습한다. 시간을 넣어 입력 충돌을 줄이는 효과와 실제 예측 개선을 분리해 확인한다.'),
'google-drive':('정밀도보다 재현율이 크게 낮다. 틀린 사례도 중앙 길이 30패킷, 전체 패킷 중앙값 37로 맞힌 사례와 비슷하다. 관측 패킷 부족만의 문제는 아니다.','평균적인 Google 패턴에 묻히지 않도록 순서·방향별 크기·송수신 묶음의 상호작용을 보완한다. Drive 임계값만 낮추면 배경·Calendar 오탐이 늘 수 있다.'),
'facebook-messenger':('주된 양방향 혼동은 Facebook 웹이다. 틀린 사례는 오히려 전체 패킷 중앙값 37로 맞힌 사례 27보다 길다. 학습 가능 사례 자체도 4,543개로 적다.','Facebook 계열 내 미세 패턴을 비교하되, 작은 표본의 반복 학습에 의한 과적합을 검증한다. 단순히 긴 흐름을 Messenger로 간주하지 않는다.'),
'google-translate':('Google 배경·Ads로 놓치는 문제와, 일반 배경을 Translate로 잘못 잡는 문제가 동시에 있다. Translate 오탐 중 일반 배경이 1,055건이다.','누락만 줄이는 가중치 증가보다 배경/광고와의 양방향 경계를 개선한다. 순서·송수신 형태를 보완하고 전체53 점수로 선택한다.'),
'joinhoney':('누락과 오탐 대부분이 일반 배경과의 혼동이다. 학습 가능 사례는 2,584개, 이전 확인셋은 355개라 월별 변동의 불확실성도 크다. 기존 전체흐름 결합에서 오히려 하락했던 서비스다.','더 복잡한 모델이 항상 유리하지 않으므로 CNN 단독 대조군을 유지한다. 배경과의 구분을 검증하며 새로운 독립 사례 없이 반복횟수만 늘리는 효과를 과대평가하지 않는다.'),
'google-docs':('정밀도 84.68%에 비해 재현율 65.90%가 낮다. 틀린 사례도 대부분 30패킷을 채운다. 틀린 흐름의 지속시간 중앙값은 4.14초, 맞힌 흐름은 0.43초로 차이가 있지만 이는 원인으로 입증된 것은 아니다.','초기 패턴과 전체 흐름 특성의 상호작용을 학습한다. YouTube·Google 배경·검색으로 놓치는 사례를 줄이면서 Docs 오탐도 추적한다.'),
'google-fonts':('Google Ads·Gstatic·배경과 양방향 혼동한다. 학습에 이미 10만 건을 사용했고 원 학습 풀도 크므로 단순한 총 데이터 부족으로 설명하기 어렵다. 첫30 크기·방향의 라벨 충돌은 12.92%다.','같은 크기 분포라도 순서와 방향 전환이 다른지 확인한다. Gstatic에서 Fonts로 들어오는 오탐이 8,065건으로, 재현율뿐 아니라 정밀도 개선이 필요하다.')}
lines=['# 취약 8종 오분류 상세 진단','',
'분석 대상은 **이미 보고한 이전 M 확인셋 4,327,793건**과 당시 최고 전체흐름 모델이다. 이 진단을 후속 설계에 사용했으므로 이후 같은 확인셋의 점수는 연구용 참고 결과다. 새 후보는 별도로 예약한 입력 그룹에서도 검증한다.','',
'진단 기준인 기존 모델의 전체53 Macro-F1은 **87.2046%**, 취약8 평균은 **65.2160%**, 나머지45 평균은 **91.1137%**다. 다른45가 그대로라면 취약8 평균이 약83.74%가 되어야 전체90%가 된다. 이는 필요한 개선 규모의 산술 계산이지 달성 가능성의 증명이 아니다.','',
'|서비스|학습 보유 행(100k 상한)|시간 제외 F1|시간 포함 F1|정밀도|재현율|이전 확인셋 수|','|---|---:|---:|---:|---:|---:|---:|']
for name,r in d['with_ipt'].items():
 n=amb['first30_no_ipt']['services'][name]['train_rows'];lines.append(f'|{name}|{n:,}|{100*d["no_ipt"][name]["f1"]:.2f}|{100*r["f1"]:.2f}|{100*r["precision"]:.2f}|{100*r["recall"]:.2f}|{r["support"]:,}|')
for name,r in d['with_ipt'].items():
 lines.extend(['',f'## {name}','',notes[name][0],'','**놓친 방향(FN)** — 실제 이 서비스인데 다른 것으로 예측:',''])
 for q in r['FN'][:5]:lines.append(f'- {q["service"]}: {q["count"]:,}건, 해당 서비스 전체의 {100*q["true_support_fraction"]:.1f}%, 누락 중 {100*q["error_fraction"]:.1f}%')
 lines.extend(['','**잘못 들어온 방향(FP)** — 다른 서비스인데 이 서비스로 예측:',''])
 for q in r['FP'][:5]:lines.append(f'- {q["service"]}: {q["count"]:,}건, 오탐 중 {100*q["error_fraction"]:.1f}%')
 lines.extend(['','**이번 개선 가설:** '+notes[name][1]])
lines.extend(['','## 실제로 같은 입력이 다른 정답을 갖는가','','학습 자료 3,388,608건에서 같은 입력 해시 그룹에 둘 이상의 라벨이 있는 행의 비율이다. 중복/충돌 사례를 학습이나 평가에서 제거하지 않았다.','','|입력|충돌 그룹에 속한 행 비율|','|---|---:|'])
for k,v in amb.items():lines.append(f'|{k}|{v["ambiguous_pct"]:.3f}%|')
lines.extend(['','시간·지속시간을 추가하면 입력이 고유해지기 쉽다. **고유해졌다는 사실만으로 그 값이 라벨 예측에 유용하다는 뜻은 아니다.** 위 수치는 정확히 같은 입력으로 생기는 모호성의 진단이며 테스트 성능 상한, Macro-F1 상한, 90% 불가능성의 증거가 아니다. 비슷하지만 완전히 같지는 않은 입력의 혼동은 이 통계에 잡히지 않는다.','',
'## 라벨 의미와 원인 해석의 한계','','공식 servicemap에서 Messenger는 `www.messenger.com`, Drive는 `*.drive.google.com`, Docs는 `*.docs.google.com`, IMA SDK는 `imasdk.googleapis.com`에 연결된다. 이는 데이터셋의 서비스/도메인 라벨이며 사용자가 수행한 앱 기능을 직접 관측한 행동 라벨과는 다르다. 서비스맵은 진단에만 참고했고 도메인/SNI는 모델 입력으로 넣지 않았다.','',
'공통 인프라·유사한 QUIC 통신 형태가 혼동에 기여할 가능성은 있지만 이 자료만으로 특정 서버 구현이나 앱 동작을 원인으로 확정할 수 없다. 특히 월별 Messenger/Joinhoney 점수는 표본이 작아 몇 건의 차이에 크게 움직일 수 있다.','',
'출처: `diagnostic.json`, `diagnostic_confusions.csv`, `diagnostic_slices.csv`, `ambiguity.json`; 공개 라벨 정의는 `research/2026-09-22_plan_support/data/servicemap.csv`. 원 데이터 설명: https://zenodo.org/records/17249078 .'])
lines.extend(['','## 왜 배경의 작은 오탐도 큰 문제가 되는가','','Macro-F1은 서비스별 F1을 같은 비중으로 평균하지만, 각 서비스의 정밀도는 전체 자료에서 잘못 유입된 건수에 영향을 받는다. 이전 확인셋의 일반 배경650,104건 중539건(약0.083%)만 Usercentrics로 넘어와도, 실제로 맞힌 Usercentrics635건과 비슷한 규모의 오탐이 생긴다. 다른 서비스에서 들어온 오탐까지 포함하면 정밀도는53.32%다. 전체 정확도가92.13%여도53종 Macro-F1은87.20%인 이유 중 하나다.','','시험 자료에서 배경을 임의로 줄여 서비스별 수를 맞추면 이 문제가 약해져 점수가 달라질 수 있다. 이번 목표는 자연 클래스 비율을 유지한53종 Macro-F1이며, 균등 표본 시험이나 전체 정확도로 목표를 대체하지 않는다.'])
lines.extend(['','## 월별 변동도 확인','','같은 고정 모델의 서비스별 F1 최저/최고 월이다. 표본 수는 해당 월의 실제 서비스 사례 수이며, 최저/최고 월을 보고 모델을 새로 선택한 결과가 아니다.','','|서비스|최저 월 F1 (실제 사례 수)|최고 월 F1 (실제 사례 수)|','|---|---|---|'])
slices=list(csv.DictReader((H/'diagnostic_slices.csv').open()))
for name in notes:
 rows=[r for r in slices if r['arm']=='with_ipt' and r['service']==name and r['group'].startswith('month_')]
 a=min(rows,key=lambda r:float(r['f1']));b=max(rows,key=lambda r:float(r['f1']))
 label=lambda r:f'{r["group"][-6:]}: {100*float(r["f1"]):.2f}% ({int(r["support"]):,}건)'
 lines.append(f'|{name}|{label(a)}|{label(b)}|')
lines.extend(['','Drive·Translate 등은 여러 월에 걸쳐 약점이 나타난다. Messenger·Joinhoney는 월별 표본이 작아 몇 건의 차이가 점수에 크게 영향을 준다. 월별 차이만으로 네트워크나 서버 위치가 원인이라고 단정하지 않는다.'])
if (H/'server_diagnostic.json').exists():
 hosts=json.loads((H/'server_diagnostic.json').read_text())['services']
 lines.extend(['','## 실제 목적지 공유가 혼동과 함께 나타나는가','','이미 분석한 기존 참고 시험의 공개 익명 목적지 식별자를 진단에만 사용했다. 개별 식별자는 저장·표시하지 않고 분류 입력에도 넣지 않았다. “공유”는 이12개월 참고 자료 안에서 같은 익명 목적지에 다른 서비스 라벨도 등장했다는 뜻이다. 같은 시점의 같은 물리 서버임을 뜻하지는 않는다.','','|서비스|고유 목적지 수|틀린 사례 중 다중 라벨 목적지|맞힌 사례 중 다중 라벨 목적지|틀린 상대 라벨도 같은 목적지에서 관측|','|---|---:|---:|---:|---:|'])
 for name in notes:
  r=hosts[name];lines.append(f'|{name}|{r["unique_destination_identifiers"]}|{r["wrong_multi_label_destination_pct"]:.2f}%|{r["correct_multi_label_destination_pct"]:.2f}%|{r["wrong_predicted_label_also_seen_at_destination_pct"]:.2f}%|')
 lines.extend(['','Messenger→Facebook 웹171건은 모두 혼동 상대가 같은 목적지에서 관측됐다. Docs→YouTube620건도100%다. 반면 Fonts→Ads5,902건과 IMA SDK→Ads885건은 모두 같은 목적지에서 상대 라벨이 관측되지 않았다. 따라서 공통 목적지가 어려움을 설명하는 단서일 수는 있지만 모든 혼동의 설명은 아니다.','',
 '특히 Google·Facebook 계열은 맞힌 사례도 대부분 다중 라벨 목적지를 사용한다. “주소가 같다→그래서 틀렸다”는 인과 결론은 성립하지 않는다. Joinhoney는 틀린 사례에서 공유 비율44.66%, 맞힌 사례25.40%로 차이가 있지만 시험355건의 관측적 비교이며 다른 요인의 영향도 있을 수 있다.','',
 '이 진단은 목적지 주소를 새 모델에 추가했다는 뜻이 아니다. 입력 패턴만으로 같은 인프라 안의 서비스를 구분해야 한다는 점과, 서로 다른 목적지에서도 패턴이 혼동될 수 있다는 점을 함께 보여준다. 전체 집계는 `server_diagnostic.json`에 있다.'])
if (H/'multiplex_diagnostic.json').exists():
 mux=json.loads((H/'multiplex_diagnostic.json').read_text())
 lines.extend(['','## 수집기의 복수 연결 징후와 오류','','기존 참고 시험만 사용한 추가 진단이다. QUIC_MULTIPLEXED는 추출기가 CID·SNI 관계로 계산하는 표시이며, 모델 입력으로 사용하지 않았다. 이 표시는 HTTP/3 스트림 혼합을 직접 측정한 값과 다르다.','','|서비스|오분류 중 표시 양성|정답 중 표시 양성|','|---|---:|---:|'])
 for name in notes:
  r=mux['services'][name];lines.append(f'|{name}|{r["wrong_mux_positive"]}/{r["wrong_rows"]} ({r["wrong_mux_positive_pct"]:.2f}%)|{r["correct_mux_positive"]}/{r["correct_rows"]} ({r["correct_mux_positive_pct"]:.2f}%)|')
 lines.extend(['','Drive·Docs·Messenger에서 오류와 이 표시의 연관이 크다. 하지만 Usercentrics·Joinhoney에서는 오분류 쪽 비율이 더 높지 않으므로 모든 약점을 설명하지 못한다. 연관성만으로 원인을 확정하지 않았으며, 이 표시가 있는 사례를 제거해 시험 점수를 올리지 않았다. [추출기 정의 코드](https://github.com/CESNET/ipfixprobe/blob/master/src/plugins/process/quic/src/quic.cpp)','',
 'HTTP/3 표준은 인증서 검증 등 조건 아래 하나의 연결을 여러 origin 요청에 재사용할 수 있게 한다. 이는 흐름 라벨과 세부 사용자 행동을 구분해야 하는 배경 설명이다. 우리 자료에서 특정 오류가 이런 재사용 때문에 발생했다고 입증한 것은 아니다. [RFC9114 §3.3](https://www.rfc-editor.org/rfc/rfc9114.html#section-3.3)'])
if (H/'ambiguity_examples.json').exists():
 examples=json.loads((H/'ambiguity_examples.json').read_text())['examples']
 lines.extend(['','## 실제로 동일했던 패킷 입력 예시','','기존 학습 풀에서 크기×방향의30개 값이 정확히 같은 그룹을 골라 원 배열까지 대조했다. 시간간격과 전체흐름 통계는 이 비교에 포함하지 않았다. 대표 비율이나 성능 상한을 추정하기 위한 표본이 아니라, 입력의 모호성이 구체적으로 어떤 모습인지 보여주는 예시다.','','|비교한 서비스 쌍|유효 패킷 수|동일 입력에서 관측한 라벨과 건수|','|---|---:|---|'])
 for r in examples:lines.append(f'|{r["target"]} / {r["confuser"]}|{r["valid_packets"]}|'+', '.join(f'{k}: {v}' for k,v in r['label_counts'].items())+'|')
 lines.extend(['','예를 들어 Fonts·Ads를 포함한44건은 **첫30패킷의 크기와 방향이 전부 같았지만6개 라벨**로 나뉘었다. 그중 Fonts12건, Ads3건, Gstatic11건이었다. 이 입력만 보는 결정적 분류기는 이44건을 서로 다른 서비스로 구분할 수 없다. 다만 시간·전체 흐름 등 다른 정보가 구분에 도움이 되는지는 별도 실험으로 판단해야 하며, 이 예시만으로 전체90%가 불가능하다고 결론 내리지는 않는다.','',
 '원래 배열·라벨별 수와 예시 선택 기준은 [ambiguity_examples.json](ambiguity_examples.json), [ambiguity_examples.py](ambiguity_examples.py)에 저장했다. 개별 ID·주소·도메인·패킷 내용은 포함하지 않았다.'])
(H/'DIAGNOSIS_KO.md').write_text('\n'.join(lines)+'\n')
print('DIAGNOSIS_KO.md written')
