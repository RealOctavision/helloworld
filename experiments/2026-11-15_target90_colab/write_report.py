"""Produce a Korean result report from frozen experimental evidence."""
from pathlib import Path
import json,csv
r=Path(__file__).resolve().parent
read=lambda n:list(csv.DictReader((r/n).open()))
final=read('final_overview.csv');svc=read('fine_service_changes.csv');g=read('google_family_results.csv');sel=read('selection_overview.csv');frozen=json.loads((r/'frozen_final.json').read_text());effects=json.loads((r/'controlled_selection_effects.json').read_text());ci=json.loads((r/'final_uncertainty.json').read_text())
labels={'reference_ensemble_no_ipt':'기존 최고·시간 제외','reference_ensemble_with_ipt':'기존 최고·시간 포함','first30_no_ipt':'첫30·시간 제외','first30_with_ipt':'첫30·시간 포함','whole_flow_no_ipt':'전체흐름·시간 제외','whole_flow_with_ipt':'전체흐름·시간 포함'}
selected=[z for z in final if z['cohort']=='confirmation' and z['model'] in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']];best=max(selected,key=lambda z:float(z['macro_f1_pct']));achieved=float(best['macro_f1_pct'])>=90
lines=['# 53종 애플리케이션 분류: 첫30패킷과 전체흐름 개선 실험', '',f"**새 확인 시험 최고 Macro-F1은 {float(best['macro_f1_pct']):.2f}%다. 목표90%는 {'달성했다' if achieved else '아직 달성하지 못했다'}.** 이 값은 정확도나 일부 서비스만의 점수가 아니라,50개 서비스와3개 배경을 모두 포함한 일반53종 Macro-F1이다. 이번 새 학습은 모두 Colab CLI의 NVIDIA L4에서 수행했다. 전송 지연 때문에 고정 모델의 최종 추론만 로컬 Apple GPU(CNN)·CPU(XGBoost)에서 실행했다. 시험 전 모델별 검증8,192건을 비교했으며, 네 모델 모두 Colab 예측과8,191건(99.9878%)이 일치했다. 장치 수치연산에 따른 작은 차이를 숨기지 않으며, 가중치·보정값·후보 선택은 바꾸지 않았다.",'',
'Colab 런타임이 두 차례 종료됐다. 첫 종료 때 회수하지 못한6개 학습 조건은 같은 seed와 조건으로 다시 실행했다. 두 번째 종료 전에는 모든 기본 CNN·통계 모델을 회수했으므로, 최종 평가용 L4 세션도 시도했지만 업로드가 수십KB/s로 느려져 사용을 종료하고, 이미 회수한 가중치의 평가만 로컬로 옮겼다. 서비스별 결합 가중치6개 후보는 가중치가 회수되지 않았고, 앞선 로그의 개선 폭도0.01~0.02%p로 작아 시험 전 전체 후보군에서 제외했다. 실제 가중치와 검증 결과를 확보한36개 후보만 최종 선택에 사용했다. 최종 평가는 실제 회수한 체크포인트만 사용했다. 중단 전 로그는 interruption_incarnation1에 보존했다. 첫30패킷만 보는 모델과 전체흐름을 관측하는 모델을 별도 조건으로 비교했다. 전체흐름 모델의 높은 점수를 조기분류 성능으로 해석하지 않는다. 시간 포함/제외 트랙을 모두 남겼다.','',
'## 최종 시험 결과','',
'검증 최고와0.05%p 이내인 후보는 단순한 구조를 우선한다는 기준을 시험 전에 정했다. 후보와 보정 규칙은 검증셋에서 선택하고 체크포인트·보정 파일·평가 코드 해시를 고정한 뒤 시험했다. 새 확인 시험은 M의 고정 test 구간 중 XS에 없던4,327,793개 행이다. 이전에 보고한 XS 시험912,170개 행도 같은 모델로 재평가했다. 새 확인 시험 역시 같은 코퍼스이며, 이전 시험과 같은 입력 그룹을 공유할 수 있다. 외부 네트워크나 미래 월의 검증이라고 주장하지 않는다.','',
'| 조건 | 새 확인 시험 Macro-F1 | 기존 XS 시험 Macro-F1 | 새 확인 시험 정확도 |','|---|---:|---:|---:|']
for tag,label in labels.items():
 a=next(z for z in final if z['cohort']=='confirmation' and z['model']==tag);b=next(z for z in final if z['cohort']=='xs_reference' and z['model']==tag)
 lines.append(f"|{label}|{float(a['macro_f1_pct']):.2f}|{float(b['macro_f1_pct']):.2f}|{float(a['accuracy_pct']):.2f}|")
lines+=['','자연 빈도 판정 보정의 영향(동일 모델, 동일 추가 확인 시험):','','| 모델 | 보정 전 Macro-F1 | 보정 후 Macro-F1 | 차이(%p) |','|---|---:|---:|---:|']
for z in selected:lines.append(f"|{labels[z['model']]}|{float(z['raw_macro_f1_pct']):.2f}|{float(z['macro_f1_pct']):.2f}|{float(z['calibration_gain_pp']):+.2f}|")
lines+=['','보정값은 시험과 분리된 calibration에서 학습했다. 주 결과는 이 보정까지 포함한 실행 가능한 분류 시스템이며, 보정으로 오른 점수를 CNN 구조 개선만의 효과로 설명하지 않는다.']
lines+=['','두 시간 트랙은 각각 검증에서 최선의 후보를 선택했다. 따라서 최종 두 모델의 차이를 시간 입력만의 효과라고 단정하지 않고, 아래 동일 구조·조건 비교를 함께 본다.','',
'![전체 시험 비교](figures/overall.png)','','## 어떤 변경이 효과가 있었나','',
'다음 표는 **전체 selection918,341행의 검증 결과**다. 위 시험 점수와 섞어 증가량을 계산하지 않는다. 각 조건은 동일 calibration992,158행에서 클래스/패킷길이별 판정 보정을 수행했다.','',
'| 실험 | 시간 제외 | 시간 포함 |','|---|---:|---:|']
lookup={z['model']:z for z in sel}
patterns=[('MLP30k,12k 추가 학습','continue_mlp_30000_{arm}_s1815'),('위치 잔차분기30k,12k 추가','continue_ordered_residual_30000_{arm}_s1815'),('MLP100k,12k 추가','continue_mlp_100000_{arm}_s1815'),('위치 잔차분기100k,12k 추가','continue_ordered_residual_100000_{arm}_s1815'),('MLP100k,공개 초기화부터48k','fresh_mlp_100000_{arm}_s815'),('위치 보존100k,공개 초기화부터48k','fresh_position_100000_{arm}_s815'),('통계 결합분기·입력0 대조','flow_zero_30000_{arm}_s1815'),('통계 결합분기·실제 전체흐름','flow_full_30000_{arm}_s1815'),('30k CNN+독립 통계MLP25%','blend_continue_mlp_30000_{arm}_s1815_stats25'),('100k CNN+독립 통계MLP25%','blend_fresh_mlp_100000_{arm}_s815_stats25'),('CNN+트리 보완·첫30만','tree_residual_first30_30000_{arm}_s3815'),('CNN+트리 보완·전체흐름','tree_residual_whole_flow_30000_{arm}_s3815')]
for label,patt in patterns:
 vals=[lookup.get(patt.format(arm=a)) for a in ['no_ipt','with_ipt']]
 if all(vals):lines.append('|'+label+'|'+'|'.join(f"{float(z['macro_f1_53_pct']):.3f}" for z in vals)+'|')
for label,prefix in [('독립 통계트리 결합·검증 최고','blend_'),('서비스별 통계 가중치·검증 최고','gate_')]:
 vals=[]
 for a in ['no_ipt','with_ipt']:
  pool=[z for z in sel if z['arm']==a and ((prefix=='blend_' and z['architecture']=='stats_tree_blend') or (prefix=='gate_' and z['model'].startswith('gate_')))]
  if pool:vals.append(max(pool,key=lambda z:float(z['macro_f1_53_pct'])))
 if len(vals)==2:lines.append('|'+label+'|'+'|'.join(f"{float(z['macro_f1_53_pct']):.3f}" for z in vals)+'|')
lines+=['','데이터·모델 효과를 분리한 대응 비교(각 대조의 출발점이 달라 증가량을 단순 합산해 최종 개선의 기여율로 해석하지 않는다):','']
explain={'more_data_same_updates':'데이터30k→100k,업데이트 수 동일','ordered_branch_same_data_updates':'위치 잔차분기,데이터·업데이트 동일','whole_flow_input_same_joint_model':'같은 결합분기에 전체흐름 입력 추가','position_readout_same_fresh_data_updates':'같은100k·48k 학습에서 위치 보존 구조','whole_flow_input_same_residual_boosting':'같은CNN·트리·학습 예산에서 전체흐름 입력 추가'}
for e in effects:
 lines.append(f"- {explain[e['effect']]} / {'시간 제외' if e['arm']=='no_ipt' else '시간 포함'}: {e['delta_pp']:+.3f}%p (`{e['control']}` → `{e['candidate']}`).")
lines+=['',
'30k/100k는 서비스당 상한이다. 실제 학습 표본은1,307,507→3,388,608개다. 희소 서비스는100k까지 늘지 않는다. Drive30,000→30,068,Docs30,000→38,777,Translate30,000→50,499,IMASDK30,000→42,835이며,usercentrics9,380·Messenger4,543개는 그대로다. 전체 train 구역35,873,526행의 클래스 빈도도 prior에 사용하고, calibration·selection 라벨도 별도로 쓴다. 이 정보는 대응 대조에서 동일하게 유지했다. 따라서 cap은 gradient 학습에 사용한 행 수의 상한이며, 순수한 총 라벨 예산30k/100k 실험으로 해석하지 않는다.', '',
'독립 통계MLP는 같은30k 코호트에서20k 업데이트(batch256), 통계트리는400회 boosting을 추가한다. CNN100k와 결합할 때 통계 학습 행은 그 안의30k 부분집합이다. 새 데이터를 더 넣은 효과와 구분할 수 있지만, CNN 단독과 총 계산량이 같은 비교는 아니다. 또한48k 신규 학습과 이전 로컬30k 모델의 비교는 데이터와 장치가 함께 바뀌므로, 순수한 데이터 효과는 위12k 추가 학습 대조로 판단한다.', '',
'보조 탐색으로 시도한 서비스별 결합 가중치는 두 전문가의 중심을 맞춘 점수에 적용한다. 이6개 후보는 중단 전 로그만 남고 가중치가 회수되지 않아 최종36개 후보 및 재현 가능한 개선 결과에 포함하지 않았다. 모든 서비스에 통계25%를 일괄 적용하는 대신,calibration에서 각 서비스의 가중치를0~50% 범위로 맞추고 검증에서 전체 수축 정도를 고른다. 시험 서비스의 결과를 보고 개별 예외를 지정한 방식이 아니다. 이 방법은 이번 프로젝트의 실험적 결합 규칙이며, 학술적 신규성이나 최적성을 입증한 알고리즘으로 주장하지 않는다.', '',
'## 약했던 세부 서비스는 얼마나 달라졌나','',
'새 확인 시험, 시간 포함 기준. 기존 최고53종 모델과 이번 전체흐름 모델을 같은 행에서 비교한다.','',
'| 서비스 | 시험 표본 | 기존 F1 | 새 F1 | 변화(%p) |','|---|---:|---:|---:|---:|']
for service in ['google-drive','google-docs','google-translate','google-imasdk','google-fonts','usercentrics','facebook-messenger','joinhoney','dm-de']:
 a=next(z for z in svc if z['cohort']=='confirmation' and z['arm']=='with_ipt' and z['observation']=='whole_flow' and z['service']==service)
 lines.append(f"|{service}|{int(a['support']):,}|{float(a['baseline_f1_pct']):.2f}|{float(a['new_f1_pct']):.2f}|{float(a['delta_pp']):+.2f}|")
lines+=['','정밀도·재현율·53개 전체 서비스 결과는 [final_services.csv](final_services.csv), 개선/하락은 [fine_service_changes.csv](fine_service_changes.csv), 남은 혼동 대상은 [fine_service_confusions.csv](fine_service_confusions.csv)에 있다. 일부 서비스가 악화되면 그 결과도 그대로 포함했다.','',
'![약한 서비스 비교](figures/weak_services.png)','','구글 계열25개 라벨의 성능도 별도로 집계했다. 여기서는 예측 후보를53개 그대로 두므로, 정답이 구글이라는 것을 미리 알려주는 폐쇄형25종 시험과 다르다.','',
'| 조건 | 구글25종 F1 평균 | 구글 정답 행에서 정확도 |','|---|---:|---:|']
for tag,label in labels.items():
 a=next(z for z in g if z['cohort']=='confirmation' and z['model']==tag);lines.append(f"|{label}|{float(a['macro_f1_in53_pct']):.2f}|{float(a['google_true_accuracy_pct']):.2f}|")
lines+=['','## 90%까지 남은 병목','']
primary=next(z for z in final if z['cohort']=='confirmation' and z['model']=='whole_flow_with_ipt')
all_service=read('final_services.csv');ordered=sorted([z for z in all_service if z['cohort']=='confirmation' and z['model']=='whole_flow_with_ipt'],key=lambda z:float(z['f1_pct']));weak=ordered[:8];weak_mean=sum(float(z['f1_pct']) for z in weak)/8;other_sum=sum(float(z['f1_pct']) for z in ordered[8:]);other_mean=other_sum/45;needed_mean=(90*53-other_sum)/8
gap=max(0.,90-float(primary['macro_f1_pct']));hyp=sum(max(0.,90-float(z['f1_pct'])) for z in weak)/53
lines += [f"시간 포함 전체흐름 모델에서 목표까지 남은 차이는{gap:.2f}%p다. 취약8종 평균은{weak_mean:.2f}%, 나머지45종 평균은{other_mean:.2f}%다. 다른45종이 그대로라면 취약8종 평균을{needed_mean:.2f}%까지 높여야 전체90%가 된다. 53종 Macro-F1에서는 한 서비스 F1을10%p 올려도 전체 평균은 약0.19%p 오른다. 아래8종을 각각90%까지 높이고 다른 서비스가 그대로라는 가정이면 전체 평균은{hyp:.2f}%p 오른다. 이는 우선순위를 이해하기 위한 산술 예시이며, 달성 가능성이나 독립적인 개선을 보장하는 예측은 아니다.",'', '| 현재 취약 서비스 | F1 | 정밀도 | 재현율 | 시험 표본 |','|---|---:|---:|---:|---:|']
for z in weak:lines.append(f"|{z['service']}|{float(z['f1_pct']):.2f}|{float(z['precision_pct']):.2f}|{float(z['recall_pct']):.2f}|{int(z['support']):,}|")
lines+=['','이 결과는 강한 서비스 몇 개의 점수를 더 높이는 것보다 취약 서비스의 오류를 줄이는 것이 목표에 중요함을 보여준다. 하지만 단순한 서비스별 가중치 변경만으로 해결된다는 근거는 얻지 못했다. 후속 실험에서는 관측 순서열을30→60→100패킷으로 늘리는 효과와, 혼동이 큰 서비스 쌍의 입력·라벨 모호성을 별도로 검증할 수 있다. 현재 HDF에는 처음30패킷 순서만 있으므로 더 긴 순서열 실험에는 그 정보가 남은 원자료가 필요하다. 이 시험 결과를 보고 현재 모델을 다시 튜닝하지 않았으며, 후속 모델 선택에는 새 개발·확인 구역이 필요하다.']
lines+=['','## 입력·관측 범위와 한계','',
'첫30 트랙은 PPI의 크기·방향, 선택적으로IPT만 사용한다. 전체흐름 트랙은 여기에 양방향 바이트/패킷 수4개, 양방향 크기 히스토그램16개를 추가한다. 시간 포함이면 지속시간1개와 시간 히스토그램16개도 사용한다. 따라서 원시 통계는20/37개지만, **이전에 첫30패킷에서 계산한20/37통계와는 다른 특징**이다. 이번 통계는 흐름 전체에서 계산했다. 모델 입력 변환은69차원이며 시간 제외는 시간 관련 부분을0으로 만든다. IP·SNI·도메인·포트·QUIC 식별자·페이로드는 입력하지 않는다. 전체흐름 패킷 수30개 이하/초과 그룹의 모델별 비교도 [observation_budget_results.csv](observation_budget_results.csv)에 저장했다. 그룹별 절대 점수보다 같은 그룹 안의 모델 차이를 비교해야 하며, 모델과 추가 학습량의 차이도 포함된 시스템 비교다.', '',
'[CESNET 공식 특징 정의](https://cesnet.github.io/cesnet-datazoo/features/)에 따르면 PPI는 처음30패킷, 히스토그램은 흐름 전체를 설명한다. 제공된 HDF만으로31번째 이후 패킷의 원래 순서를 복원한 것은 아니다. 더 긴 순서열의 효과를 보려면 해당 패킷 순서가 남은 자료가 필요하다.', '',
'학습 표본의8.064%는 같은 첫30 크기·방향 입력에 여러 서비스 라벨이 붙은 그룹에 속했다. Drive11.11%,IMASDK23.53%,usercentrics10.43%였다. 이는 모호한 입력이 실제로 있다는 근거지만, 시험 Macro-F1의 상한을 계산한 것은 아니다. 시간·추가 관측 정보가 일부를 구분할 가능성과 새 환경에서의 변화 가능성을 함께 봐야 한다.', '',
'월별 결과는 모든 월을 학습에 섞은 뒤 같은 월의 남겨둔 흐름을 평가한 결과다. 미래 월 예측 실험이 아니다. [final_months.csv](final_months.csv)에 고정53종 Macro-F1, 해당 월에 실제 표본이 있는 클래스만의 Macro-F1, 지원 클래스 수를 함께 저장했다.', '',
'![월별 결과](figures/months.png)','','## 최종 모델과 재현 자료','',
'| 트랙 | 검증에서 선택한 체크포인트 |','|---|---|']
for rec in frozen['candidates']:
 if rec['tag'] in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']:lines.append(f"|{labels[rec['tag']]}|`{rec['checkpoint']}`|")
lines+=['','첫30 최종 모델은 CNN의 전체 요약 벡터와 앞·중간·뒤3구간 평균 정보를 함께 읽는 위치 보존 읽기층을 사용한다. 전체흐름 최종 모델은 별도로 학습한 기본 MLP 읽기층 CNN과 통계 XGBoost를75:25로 결합한다. 즉 전체흐름 최종 모델이 위치 보존 CNN에 통계를 바로 붙인 구조는 아니다. 최종 두 시스템의 차이에는 관측 정보와 모델·추가 최적화 차이가 함께 포함된다. 전체흐름 정보만의 효과는 앞의 동일 잔차트리 대조로 판단한다.']
lines+=['','[model_bundle/README_KO.md](model_bundle/README_KO.md)의 `Predictor`로53개 서비스 분류를 실행할 수 있다. 가중치와 보정값, 특징 순서, 의존성, 파일 해시를 포함했다. [bundle_verification.json](bundle_verification.json)은 새 프로세스의 시험 예측 일치·시간 제외 불변성·추론 속도 확인 결과다. 기록된 추론 속도는 로컬 Apple GPU·CPU 기준이며 Colab L4 속도가 아니다. 속도에는 패킷을 모으는 관측 지연은 포함하지 않는다.', '',
'[frozen_final.json](frozen_final.json)에 시험 전 선택을 보존했고, [PROTOCOL.md](PROTOCOL.md)에 학습 조건을 기록했다. 전체 후보·서비스·월별 검증표는 selection_overview.csv / selection_services.csv / selection_months.csv에 있다. 유리하지 않았던 실험도 남겼다.','',
'새 확인 시험의 기존 최고 대비 개선량과 일 단위 대응 bootstrap95% 구간(고정 학습 모델 조건):','']
for z in ci:
 if z['cohort']=='confirmation' and 'day_block_bootstrap95_low_pp' in z:lines.append(f"- {labels[z['model']]}: {z['delta_pp']:+.3f}%p, [{z['day_block_bootstrap95_low_pp']:+.3f}, {z['day_block_bootstrap95_high_pp']:+.3f}]%p.")
bv=json.loads((r/'bundle_verification.json').read_text())
lines+=['','로컬 추론 비용(학습 속도 아님, 흐름 관측 대기시간 제외):','','| 트랙 | 가중치 크기(MB) | 1건 중앙값(ms) | 일괄 처리량(건/s) |','|---|---:|---:|---:|']
for tag,b in bv.items():
 lines.append(f"|{labels[tag]}|{b['checkpoint_bytes']/1e6:.1f}|{b['batch1_median_ms']:.2f}|{b['batch8192_rows_per_second']:,.0f}|")
lines+=['','위 bootstrap 신뢰구간은 학습 시드 변동을 포함하지 않는다. 작은 구조 차이의 재현성은 여러 시드 반복이 더 필요하다. 시험 결과를 보고 후보나 보정값을 다시 고르지 않았다.','',
'주실험은① 동일 학습량에서 데이터 확대 효과,② 동일 데이터에서 첫30 구조 비교,③ 동일 CNN·추가 학습 예산에서 전체흐름 관측 효과,④ 독립 통계 전문가 결합과 공통 결합 비율 비교로 정리할 수 있다. 증류는 이번 성능 개선 실험의 중심에 두지 않았다. 이번 목표90%는 미달했다. 남은 약한 서비스의 정밀도·재현율 병목과 외부 환경 검증이 후속 과제다.','',
'## 연구 참고와 실제 적용 범위','',
'[입력 공간 최근접 이웃 연구(2025)](https://arxiv.org/abs/2506.08655)는 중복 입력과 서로 다른 라벨이 같은 메타데이터를 공유하는 문제를 다룬다. 이번 실험은 동일 크기·방향 그룹의 분할 분리를 유지했고 학습 내 모호성을 따로 집계했다. 논문의 높은 다른 데이터셋 점수를 우리53종 성능으로 인용하지 않는다. [SoftTriple](https://openaccess.thecvf.com/content_ICCV_2019/html/Qian_SoftTriple_Loss_Deep_Metric_Learning_Without_Triplet_Sampling_ICCV_2019_paper.html)의 다중 클래스 중심은 참고 후보로만 검토했으며, 실행한 실험으로 세지 않았다. [XGBoost 공식 GPU 문서](https://xgboost.readthedocs.io/en/stable/gpu/index.html)에 맞춰 CUDA histogram 학습을 사용했다.']
report='\n'.join(lines)+'\n'
for n in ['overall','weak_services','months']:report=report.replace(f'(figures/{n}.png)',f'({r.resolve()}/figures/{n}.png)')
(r/'RESULTS_KO.md').write_text(report);print('REPORT_WRITTEN',best['macro_f1_pct'],'TARGET90',achieved)
