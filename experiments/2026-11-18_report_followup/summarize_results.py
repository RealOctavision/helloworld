"""Make the task's Korean result note from completed, preserved evaluations."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent;R=H/'remote'
def read(p):return json.loads(p.read_text())
def p(v):return f'{100*v:.2f}'
def d(v):return f'{100*v:+.2f}'
def ci(r):return ' ~ '.join(d(v) for v in r['ci95'])
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|',*['| '+' | '.join(map(str,row))+' |' for row in rows]])

f=read(R/'fresh_results/complete.json');m=read(H/'matched_analysis.json');c=read(R/'capacity_fresh/complete.json');to=read(R/'temporal_operations.json')['summary']
u=read(H/'update_results.json');fu=read(H/'fusion_results.json');o=read(H/'order_results.json');a=read(H/'decision_analysis.json');raw=read(H/'raw_operational.json');op=read(H/'operational.json')
assert f['rows']==c['rows'] and len(c['seeds'])==3 and len(m['seeds'])==3
models=f['models'];past=m['summary']['past']['whole'];mixed=m['summary']['mixed']['whole'];delta=m['contrasts']['whole']
names={'initial':'초기 판정 유지','always':'항상 전체 흐름 판정','selected':'개발 F1으로 고른 규칙','cautious':'변경을 더 줄인 규칙'}
ur=[[names[k],p(models[k]['macro_f1']),f"{models[k]['wrong_to_right']:,}",f"{models[k]['right_to_wrong']:,}"] for k in names]
fr=[]
for key,label in [('raw','원래 점수 평균'),('temperature','온도로 점수 크기 조정'),('probability','확률 평균')]:fr.append([label,p(models['fusion_'+key]['macro_f1'])])
cr=[[seed,p(x['capacity']['macro_f1']),p(x['joint']['macro_f1']),d(x['joint']['macro_f1']-x['capacity']['macro_f1'])] for seed,x in c['seeds'].items()]
text=f'''# 최종보고서 피드백 이후 추가 실험 결과

2026년 11월 18일 · 로컬 CPU와 Colab L4 사용 · A100 사용 및 크레딧 추가 구매 없음

이번에는 **학습량을 맞춰도 시간 변화의 차이가 남는지**, **공동 학습의 작은 차이가 다시 나타나는지**, **기존 평가 자료를 재사용하지 않아도 결과가 유지되는지**를 중심으로 확인했다. 시연 관련 개발과 보고서 내용은 사용자 요청에 따라 제외했다. 아래의 판정 변경과 통신량 집계는 저장된 데이터로 한 평가다.

## 먼저 볼 결과

고정 전체 흐름 모델은 이전에 평가하지 않은 패턴의 {f['rows']:,}건에서 F1 **{p(models['always']['macro_f1'])}%**였다. 이 자료는 같은 과거 수집망에서 따로 남긴 흐름이다. 다른 망이나 새 날짜에서 수집한 결과는 아니다.

시간 비교에서는 각 조건 {m['cohort']['train_rows']:,}건과 같은 학습 횟수를 사용했는데도, 과거 달로 학습한 모델은 이후 달에 평균 **{p(past['mean'])}%**, 평가 시기의 다른 흐름도 학습한 모델은 **{p(mixed['mean'])}%**였다. 세 번의 학습에서 얻은 평균 차이는 **{d(delta['delta'])}%p**다. 혼합 월 성적을 그대로 이후 운영 성능으로 읽을 수 없다는 점이 더 분명해졌다.

## R01 나중 판정으로 바꿀 때 생기는 손실

왜 했나: 전체 흐름 모델이 평균적으로 더 높아도 초기 정답을 오답으로 바꾸는 경우가 있었다.

어떻게 했나: 초기·최종 모델의 1위와 2위 점수 차이를 비교했다. 개발 자료에서 고른 두 규칙을 고정하고 추가 평가에 그대로 적용했다. 최종 점수를 먼저 계산해야 하므로 대기시간이나 계산량을 줄이는 방식은 아니다.

{table(['방식','추가 평가 F1 %','오답→정답','정답→오답'],ur)}

개발 F1으로 고른 규칙과 항상 갱신하는 방식의 차이는 {d(f['paired_day_intervals']['selected minus always']['delta'])}%p, 수집일 기준 95% 구간은 {ci(f['paired_day_intervals']['selected minus always'])}%p였다. 변경을 더 줄인 규칙은 해로운 변경을 {models['always']['right_to_wrong']-models['cautious']['right_to_wrong']:,}건 막는 대신 도움이 되는 변경도 {models['always']['wrong_to_right']-models['cautious']['wrong_to_right']:,}건 포기했다. 적게 바꾸는 것과 더 정확하게 분류하는 것은 같은 목표가 아니다.

## R02 점수 크기를 맞추면 결합이 좋아지는가

왜 했나: CNN과 트리의 출력 점수 크기가 달라, 단순 평균이 한쪽에 치우칠 가능성을 확인했다.

어떻게 했나: 원래 점수 평균, 온도로 점수 크기를 맞춘 평균, 확률 평균을 같은 가중치와 보정·선택 자료에서 비교했다. 각 방법의 결합 비중도 같은 후보 중 선택했다.

{table(['개발 자료에서 선택한 결합 방법','추가 평가 F1 %'],fr)}

기존 M 자료에서는 각 방법이 고른 구성을 비교하면 온도 조정이 원래 평균보다 {d(a['contrasts']['fusion_temperature minus fusion_raw']['delta'])}%p 높았다. 그러나 트리 비중을 25%로 고정하면 원래 평균 {p(next(x['macro_f1'] for x in fu['candidates'] if x['family']=='raw' and x['tree_weight']==.25))}%, 온도 조정 {p(next(x['macro_f1'] for x in fu['candidates'] if x['family']=='temperature' and x['tree_weight']==.25))}%로 방향이 반대였다. 온도 조정만의 일관된 개선으로 해석하지 않는다. 모든 15개 후보의 기존 M 결과를 fusion_results.json에 남겼으며, 추가 평가 점수로 비중을 다시 고르지 않았다.

## R03 편향을 조정하는 순서의 영향

왜 했나: 서비스별 점수를 순서대로 조정하면 먼저 조정한 서비스에 따라 마지막 결과가 달라질 수 있다.

어떻게 했나: 빈도 내림차순, 오름차순, 고정 난수 세 순서를 같은 시작값과 세 차례 탐색으로 비교했다. 다섯 결과를 모두 보존했다.

기존 M F1 범위는 {p(min(x['macro_f1'] for x in o['candidates']))}~{p(max(x['macro_f1'] for x in o['candidates']))}%, 추가 평가 범위는 {p(min(models['order_'+x['order']]['macro_f1'] for x in o['candidates']))}~{p(max(models['order_'+x['order']]['macro_f1'] for x in o['candidates']))}%였다. 작은 추가 편향의 이득을 설명할 때는 이 순서 차이도 고려해야 한다.

## R04 바이트 비율과 기다리는 시간

왜 했나: 흐름을 맞힌 비율만으로는 서비스별 통신량을 얼마나 잘 집계하는지 알 수 없다. 추론이 빨라도 전체 통계가 준비될 때까지 기다려야 한다.

어떻게 했나: 원본 정수형 양방향 바이트를 예측과 행 ID로 연결했다. 서비스별 실제·예측 바이트 비율 차이의 절댓값 합을 2로 나눴다. 지속시간과 기록 마감 표시도 확인했다.

추가 평가의 바이트 비율 오차는 초기 판정 {p(models['initial']['byte_share_error'])}%p, 항상 갱신 {p(models['always']['byte_share_error'])}%p, F1 기준 규칙 {p(models['selected']['byte_share_error'])}%p, 변경을 더 줄인 규칙 {p(models['cautious']['byte_share_error'])}%p였다. 집계에서는 서로 반대 방향의 오답이 상쇄될 수 있으므로 개별 흐름의 정확성과 함께 읽어야 한다.

기존 M 흐름 기록의 지속시간 95백분위는 전체 {op['overall_duration_s_quantiles']['0.95']:.2f}초, YouTube {next(x for x in op['duration_by_service'] if x['service']=='youtube')['duration_s_quantiles']['0.95']:.2f}초였다. 유휴 시간으로 마감된 기록은 {raw['end_flags']['idle']:,}건이었다. 이 지속시간에는 마지막 패킷 뒤의 유휴 대기와 내보내기 지연이 포함되지 않는다. 실제 서비스 응답시간을 측정한 결과는 아니다.

시간 평가 예측의 추가 분석에서는 같은 3~5월 자료에 대한 전체 흐름 모델의 바이트 비율 오차가 과거 학습 {p(to['past']['whole']['byte_share_error']['mean'])}%p, 혼합 학습 {p(to['mixed']['whole']['byte_share_error']['mean'])}%p였다. 흐름 수 비율 오차는 각각 {p(to['past']['whole']['flow_share_error']['mean'])}%p, {p(to['mixed']['whole']['flow_share_error']['mean'])}%p였다. 세 시드 평균이며 이 집계를 보고 모델이나 규칙을 바꾸지 않았다.

## R05 학습량을 맞춘 시간 비교

왜 했나: 기존 88.30%와 71.37%는 학습 시기 외에도 자료량이 달랐다. 점수 차이를 모두 시간 변화 탓으로 돌릴 수 없었다.

어떻게 했나: 과거 2024년 6~12월과 혼합 2024년 6월~2025년 5월의 학습 행 수를 클래스별로 맞췄다. 모든 XS 패턴을 학습에서 제외했다. 같은 시드에서 첫 CNN 초기값, 두 단계의 표집 순서와 업데이트 수, 보정·선택·평가 자료를 맞췄다. 공개 가중치부터 세 번 새로 미세조정했다.

전체 흐름 F1은 과거 조건 {p(past['mean'])} ± {p(past['sample_std'])}%, 혼합 조건 {p(mixed['mean'])} ± {p(mixed['sample_std'])}%였다. 세 시드별 차이는 {', '.join(d(x) for x in delta['seed_deltas'])}%p, 평균 차이의 날짜 재표집 95% 구간은 {ci(delta)}%p였다. 표준편차는 세 학습 사이의 변동이며 신뢰구간은 그 세 모델을 고정한 상태의 날짜 변동이다.

자료량을 맞춰도 학습 시기 구성의 큰 영향이 남았다. 혼합 조건은 평가 달의 다른 흐름을 미리 학습한 조건이므로 미래 시점의 성능을 회복한 해결책은 아니다.

## R06 미등록 서비스 분석은 실패 결과로 유지

이번에 새 분류기를 학습한 실험은 아니다. 앞서 완료한 20종 학생의 최고 확률·최근접 특징 거리 결과를 확인하고 보고서에 반영했다. 미등록 33종을 놓친 비율은 각각 90.79%, 86.29%였다. 53종 모델의 미등록 처리 능력이나 악성 통신 탐지로 확대할 수 없다. 사용자 요청에 따라 이 결과와 화면을 연결하는 작업은 중단했다.

## R07 이전 평가 패턴을 제외한 추가 자료

왜 했나: 기존 M 자료는 여러 후속 실험에서 재사용했고, 이전 ORIG 확인 자료 일부는 개발 패턴과 같았다.

어떻게 했나: ORIG 시험 구역의 고정 ID 우선순위 0.25~0.50을 후보로 삼고 전체 M·XS·S와 이전 ORIG 시험 후보의 크기·방향 패턴을 제외했다. {f['rows']:,}건, 53종이 남았으며 최소 클래스도 {min(f['cohort']['support']):,}건이다. 기존 모델과 새 규칙을 고정한 뒤 처음으로 이 흐름들의 예측을 계산했다.

초기 모델 F1은 {p(models['initial']['macro_f1'])}%, 전체 흐름 모델은 {p(models['always']['macro_f1'])}%였다. 모델을 고른 뒤의 확인을 보강했지만 같은 수집망·과거 기간이라는 한계는 남는다. 원본 전체 파일을 예전에 처리한 이력과 이번 흐름들의 성능을 처음 계산했다는 사실도 구분해 기록했다.

## R08 공개 초기화부터 반복한 공동 학습 비교

왜 했나: 이전 세 반복은 같은 미세조정 CNN에서 이어 학습했으므로 시작 모델이 바뀔 때도 작은 이득이 남는지 부족했다.

어떻게 했나: R05에서 각각 새로 학습한 혼합 월 CNN 세 개를 사용했다. 각 CNN에서 파라미터 수가 같은 두 분기를 같은 초기값과 배치 순서로 학습했다. 하나는 첫 30패킷 요약, 다른 하나는 전체 통계를 받는다. 두 모델은 같은 전체 통계 트리와 결합하므로 파이프라인 전체가 받는 정보도 같다. 여섯 모델을 모두 고정한 뒤 추가 평가를 시작했다.

{table(['시드','같은 크기 비교 분기 F1 %','전체 통계 분기 F1 %','차이 %p'],cr)}

평균 차이는 {d(c['paired']['delta'])}%p, 날짜 재표집의 95% 구간은 {ci(c['paired'])}%p였다. 이 실험은 학습 자료 {m['cohort']['train_rows']:,}건과 깊이 7 트리를 사용했다. 기존 최종 모델과 설정이 다르므로 이 차이를 기존 전체 시스템의 개선량으로 옮겨 쓰지 않는다.

## 피드백을 어떻게 반영했는가

| 피드백 | 이번 대응 | 남은 부분 |
|---|---|---|
| 혼합 월 성적만 앞세움 | 요약과 결론에 시간 평가를 나란히 제시 | 여러 미래 구간과 외부망 평가는 필요 |
| 시간과 자료량이 함께 바뀜 | R05에서 클래스별 자료량과 학습량을 맞춤 | 시기 변화의 세부 원인은 모두 분리하지 못함 |
| 작은 구조 이득과 같은 출발 모델 | R08에서 공개 초기화부터 세 번 미세조정 | 기존 최종 모델 전체 개발의 반복은 아님 |
| 평가 자료를 반복 사용 | R07에서 기존 패턴을 제외하고 설정 고정 후 첫 평가 | 독립된 새 수집망·날짜는 아님 |
| 결합 점수와 편향이 임의적 | R02·R03에서 점수 크기·확률·탐색 순서를 비교 | 확률적 최적성을 입증한 새 방법은 아님 |
| 나중 판정이 정답을 망가뜨림 | R01에서 손실과 수정 기회를 함께 비교 | 모든 갱신 오류를 막지는 못함 |
| 통신량과 대기시간이 빠짐 | R04에서 정수 바이트·지속시간·종료 표시 분석 | 실제 수집기 전체 지연 측정은 필요 |
| 미등록 서비스 처리 부족 | 기존 실패 결과와 요구되는 후속 평가를 명시 | 53종 밖의 거절 기능은 미완료 |
| 시연 완성도 문제 | 사용자 지시에 따라 보고서에서 모두 제외 | 완성 성과로 주장하지 않음 |
| 중간보고서와 최종 연구가 단절됨 | 경량화에서 53종 오류 분석으로 확장한 이유 설명 | 첫 30패킷 압축과 전체 흐름 모델은 별도 결과 |
| 기여를 과장하거나 가독성이 낮음 | 기존 방법을 밝히고 주요 결과·실패·한계를 연결 | 평가 점수만으로 논문 채택이나 학점을 예측하지 않음 |
| 팀 기여도 근거가 부족함 | 확인할 수 없는 개인별 수행량은 만들지 않음 | 실제 개인별 기여는 팀의 작업 기록으로 정리 필요 |
| 최신 모델과 외부망 비교 부족 | 관련 연구의 입력 차이와 수행한 기준선을 설명 | 원시 패킷 기반 모델의 재현 및 외부망 비교는 미완료 |

본문은 수치를 소수점 두 자리로 표시하고 원래 정밀도는 JSON·CSV에 보존했다. 실험 모델, 선택값, 예측과 원본 식별값은 같은 폴더에 보존한다. PDF와 DOCX는 reports/2026-11-18_final_report_feedback에서 같은 원문으로 생성한다.
'''
(H/'RESULTS_KO.md').write_text(text)
print('RESULTS_NOTE_READY',len(text))
