"""Write the Korean results report directly from the frozen prediction receipts."""
from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent
R=P.parents[1]/'reports/2026-11-19_ads_drift'
def read(n):return json.loads((P/n).read_text())
def optional(n):return read(n) if (P/n).is_file() else None
def link(title,n):return '['+title+'](../../experiments/2026-11-19_ads_drift/'+n+')'
def score(part,model):return optional(f'scores/{part}/{model}.json')
def rows(name):
    with (P/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pct(v):return f'{v*100:.2f}%'
def pp(v):return f'{v:+.2f}%p'.replace('-','−')
def month(v):return f'{str(v)[:4]}-{str(v)[-2:]}'
def counts(part,model):
    v=rows(f'scores/{part}/{model}_services.csv')
    used=[x for x in v if int(x['flows'])];return len(used),sum(float(x['f1']) for x in used)/len(used)
def heading(t):return '\n## '+t+'\n'
def table(head,data):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']+['---:']*(len(head)-1))+'|',*['| '+' | '.join(map(str,row))+' |' for row in data]])
def main():
    lock=read('final_lock.json');who=lock['canonical'];ext=lock['header_only'];sm=lock['student'];tiny=lock['compact'];test=score('test',who);blind=score('blind',who)
    pkg=optional('deploy_package.json');bm=optional('deploy_benchmark.json')
    out=['# Google Ads 오분류에서 출발한 53종 QUIC 분류 실험']
    def add(x):out.append(x)
    def refs(*a):return ' · '.join(link(x,y) for x,y in a)
    if (P/'flow_history/fresh2_teacher_guard_results.json').exists():
        from history_report import paragraphs
        out.extend(paragraphs());add(heading('단일 흐름 분류기의 기준 성능'))
    if test['needed_for_95']:
        target=f"기존 시험에서 95%까지 {test['needed_for_95']:,}건이 남았다."
    else:target='기존 시험에서 95%를 달성했다.'
    add(f"개발 240,000건으로 고른 분류기는 기존 시험 {test['rows']:,}건에서 정확도 **{pct(test['accuracy'])}**, 후보를 고정한 뒤 처음 채점한 {blind['rows']:,}건에서 **{pct(blind['accuracy'])}**였다. {target} 여기서 53종은 Google Ads와 배경을 포함한 네트워크 서비스다. 스마트폰에서 실제 실행한 앱 이름을 예측하는 실험은 아래 MIRAGE 결과에서 따로 볼 수 있다. "+refs(('모델 선택 기록','final_lock.json'),('평가 조건','protocol.md')))
    add(heading('26,674건은 어디에서 생겼나'))
    rem=optional(f'scores/test/{who}_remaining.json');tab=[]
    for j,title in enumerate(['Google Ads → 일반 배경','Google 배경 → Google Ads','일반 배경 → Google Ads']):
        v=test['baseline']['direction'][j];w=test['direction'][j];tab.append([title,f'{v:,}',f'{w:,}',f'{w-v:+,}'])
    tab.append(['세 방향 합계',f"{test['baseline']['three']:,}",f"{test['three']:,}",f"{test['three']-test['baseline']['three']:+,}"])
    add(table(['실제 서비스 → 모델 답','기존 오답','최종 오답','변화'],tab))
    add('Ads → 일반 배경 10,902건 가운데 6,070건은 관측 패킷이 20~29개였다. 이 길이에서 실제 Ads가 일반 배경이 된 비율은 8.16%였다. 10~19개에서는 1.35%, 30개에서는 3.71%였다. 별도 확인 표본 45만 건에서는 Ads → 일반 배경 2,151건 중 1,950건이 앱 측정에 쓰이는 app-measurement.com 계열이었다. Google 배경 → Ads 1,776건 중 1,185건은 region#.analytics.google.com, 일반 배경 → Ads 1,243건 중 771건은 app-analytics-services.com이었다. '+refs(('혼동과 패킷 수','diagnosis.json'),('도메인별 분모와 오답','scores/confirm/fold_aligned_family_outcomes.csv')))
    standard=optional('scores/test/family_standardization.json');part='test' if standard else 'confirm';standard=standard or read('scores/confirm/family_standardization.json')
    study=next(x for x in standard if x['family'].endswith('app-measurement.com') and x['strata']=='month_length_bytes_duration_direction')
    a,b=study['standardized_rates_pct'];lo,hi=study['standardized_risk_diff_day95_pp']
    add(f"같은 Ads라도 앱 측정 계열과 doubleclick.net의 오류율이 달랐다. 월, 패킷 수, 양방향 바이트 수, 지속 시간, 송신 패킷 비율이 비슷한 구간끼리 맞춘 뒤 일반 배경으로 잘못 분류한 비율은 {a:.2f}%와 {b:.2f}%였다. 공통 구간에는 각 계열의 {100*study['case_coverage']:.1f}%와 {100*study['reference_coverage']:.1f}%가 들어갔다. 일 단위 재표집에서 차이의 95% 구간은 {lo:.2f}~{hi:.2f}%p였다. 이는 수집된 흐름에서 확인한 연관성이다. 개별 흐름의 암호화된 요청 내용은 관측할 수 없다. "+refs(('조건을 맞춘 비교',f'scores/{part}/family_standardization.json')))
    rule=read('family_rules/test.json')
    q=rule['measurement_app_analytics']['all']['methods']['landmark']['leaves'][0]
    gain=rule['ads_default']['20_29']['balanced_gain_pp'];gg=rule['ads_google_bg']['all']['balanced_gain_pp']
    add(f"구별에 쓰인 패킷도 확인했다. 학습 자료로 만든 깊이 3의 결정트리에서, 383바이트를 넘는 첫 송신 패킷이 1,215바이트보다 크고 전체 흐름이 1.605초 이내에 끝나는 경우가 한 가지 규칙이었다. 기존 시험에서 app-measurement.com과 app-analytics-services.com 두 계열만 비교하면 이 조건에 각각 **{q['first_label']:,}건과 {q['second_label']:,}건**이 들어왔다. 다른 서비스도 이 조건을 만족할 수 있다. 실제 Ads와 일반 배경이 상위 두 후보로 근접한 20~29패킷 흐름에서는 같은 깊이 트리에 방향별 패킷 순서를 넣자 균형정확도가 {pp(gain)} 올랐다. Ads와 Google 배경의 전체 근접 사례에서 같은 비교는 {pp(gg)}였다. "+refs(('학습에서 정한 세부 규칙','family_rules/lock.json'),('서비스·계열별 분모와 결과','family_rules/test.json')))
    scope=optional('family_rules/rule_scope.json')
    if scope:
        q=scope['all'];c=scope['ads_default_close']
        add(f"이 규칙을 53종에 그대로 적용해 보면 {q['rule_matched']:,}건, {len(q['class_counts'])}개 서비스가 걸렸다. 해당 흐름을 전부 Ads로 돌렸을 때 정답이 {abs(q['net_correct']):,}건 줄었고, 기존 상위 두 후보가 Ads·일반 배경으로 근접한 흐름에서만 써도 정답이 {abs(c['net_correct']):,}건 줄었다. 단일 패킷 규칙을 어느 범위에서 쓸 수 있는지 직접 확인한 결과다. "+refs(('전체 53종 규칙 적용','family_rules/rule_scope.json')))
    order=optional('family_rules/order_control_ads_default.json')
    if order:
        table_rows=[]
        for key,desc in [('ads_default','Ads와 일반 배경'),('ads_google_bg','Ads와 Google 배경'),('measurement_app_analytics','측정과 일반 앱 분석'),('measurement_analytics','측정과 지역별 Google 분석'),('measurement_ad_quality','측정과 광고 품질')]:
            z=optional('family_rules/order_control_'+key+'.json')
            if z:
                v=z['ascending']['all'];ci=v['day95_pp']
                table_rows.append([desc,f"{v['rows']:,}",pct(z['permuted']['all']['balanced_accuracy']),pct(z['observed']['all']['balanced_accuracy']),pct(v['balanced_accuracy']),f"{-ci[1]:+.2f}~{-ci[0]:+.2f}"])
        add('순서가 실제로 얼마나 중요한지도 분리했다. 같은 흐름, 같은 학습 행과 트리 설정으로, 송신·수신 각각에서 패킷 크기를 원래 시점에 그대로 놓거나, 섞거나, 작은 것부터 다시 배치했다. 방향과 간격, 방향별 크기 목록을 보존했다. 아래는 두 클래스의 재현율 평균이다. 크기순 배열이 원래 배열을 앞선 경우가 있어 실제 시간 순서만으로 성능 향상을 설명할 수 없다. '+refs(('통제 조건과 학습 코드','order_controls.py'),('Ads와 배경 결과','family_rules/order_control_ads_default.json')))
        add(table(['비교 대상','흐름','섞은 순서','관측 순서','크기순','크기순−관측 95% 구간(%p)'],table_rows))
    add('세 범주만 놓고 앞 5개 패킷의 방향·크기가 같은 흐름에 하나의 답을 줄 때 피할 수 없는 표본 내 오답은 270,225건이었다. 앞 20개를 쓰면 1,142건, 30개를 쓰면 124건으로 줄었다. 현재 분류기의 오답 수와 이 수치의 차이는 뒷부분의 패킷에서 구별할 여지가 있음을 보여 준다. ' +refs(('길이별 패턴 충돌','scores/test/prefix_collisions.json')))
    add(heading('53종에서 무엇이 달라졌나'))
    add('기존 모델이 내놓은 상위 네 서비스에서 최대 여섯 쌍을 만든다. 각 쌍은 실제 학습 중에 그 두 서비스가 함께 후보에 올랐던 흐름으로 학습한다. 클라이언트와 서버 방향을 나누고 작은 패킷을 포함하거나 제외하여, 같은 방향의 첫 여덟 개와 마지막 네 개 패킷의 크기·간격·그전에 반대쪽에서 본 패킷 수를 맞춘다. 쌍별 판단은 서로 어긋날 수 있어서, 학습 표본 수와 후보 점수 차이를 반영해 네 서비스의 점수를 함께 보정한다. 모델에는 서버 이름, IP, 설치 앱 이름, 절대 날짜를 넣지 않았다. 전체 흐름 통계를 쓰므로 측정 시점은 흐름 종료 후다. '+refs(('방향별 패킷 표현','exchange.py'),('네 서비스 점수 계산','crossfit.py')))
    add('대량으로 더 모은 학습 표본은 어려운 서비스가 실제보다 자주 등장한다. 이를 보정하는 후보에서는 두 서비스가 함께 상위권에 올라온 위치와 원래 점수 차이를 구간으로 나눴다. 각 구간에서 추가 수집 표본의 두 서비스 로그 오즈와 기존 학습 표본 로그 오즈의 차이를 계산해, 추가 표본의 학습 시작 점수에만 더했다. 추론 시에는 패킷에서 계산한 원래 점수와 학습한 보정값을 사용한다. 경쟁 관계를 기준으로 추가 학습 표본을 활용하는 것이 이번 연구에서 검증한 설계 중 하나다. '+refs(('표집 편향 보정식','exposure_bias.py'),('학습한 서비스 쌍','runs/fold_aligned_conditional/lock.json')))
    cfgfile=P/'runs'/who/'lock.json'
    if cfgfile.is_file():
        cfg=json.loads(cfgfile.read_text())
        if who.startswith('cycle_'):
            add('최종 모델은 후보 쌍의 보정 강도를 별도 사례에서 한 번 더 학습했다. '+{'local':'학습에 쓴 근거는 두 후보의 점수 차이, 쌍별 표본 수, 서비스 번호다.','cycles':'다른 두 서비스를 거쳤을 때에도 같은 판단을 내리는지를 입력에 추가했다.','shuffle':'대조 실험에서 다른 흐름의 간접 비교값을 무작위로 섞어 학습한 모델이 개발 정확도에서 앞섰다. 간접 비교 경로 자체의 이득은 입증되지 않았다.'}[cfg['mode']]+' '+refs(('최종 보정 방식','cycle_calibration.py')))
        elif who.startswith('fusion_'):
            mode=cfg['mode'];members=cfg['members']
            text='최종 모델은 같은 흐름에 여러 판정기를 적용하고 각 서비스 쌍에서 판정기가 제안한 점수 변화와 서로의 차이를 비교해 보정 가중치를 학습했다. '
            text+='보정용으로 남겨 둔 46만 흐름에서 27종이 관측되어 서비스별 표집률을 학습 손실에 반영했다. '
            if cfg.get('additional_reference_rows',0):text+=f"희귀 서비스를 포함한 별도 학습 표본에서도 {cfg['additional_reference_rows']:,}개 근접 사례를 사용했다. "
            if mode in ('arrival','ranked','both','cellboth','sourcesboth','embboth'):text+='송수신 패킷들의 발생 순서 또는 크기순 통계를 보정 가중치의 입력으로 사용했다. '
            if 'emb' in mode:text+='별도 도메인 식별 모델이 패킷에서 산출한 256차원 표현도 입력했다. '
            if 'sources' in mode:text+='기초 분류기들의 53종 점수 전체도 보정에 사용했다. '
            if mode.startswith('cell'):text+='경쟁 서비스, 점수 차이, 패킷 수가 비슷한 구간 안에서 표집률의 차이를 추정했다. '
            add(text+refs(('최종 설정',f'runs/{who}/lock.json'),('판정 결합','multi_view.py'),('보정 자료의 분포','cache/fresh_calibration/cohort_ready.json')))

        elif who.startswith('blend_'):
            w=cfg['choice']['weights'];pairs=', '.join(f"{m} {v:.0%}" for m,v in zip(cfg['members'],w))
            add(f"최종 분류기는 서로 다르게 표집해 학습한 후보 쌍 판정기의 보정값을 가중평균했다. 개발 자료로 고른 구성은 {pairs}였다. "+refs(('최종 결합과 가중치',f'runs/{who}/lock.json'),('결합식','blend.py')))
        elif who.startswith('calfamily_'):
            add('최종 분류기는 학습 기간에 수집된 세부 도메인 계열을 패킷만으로 구별하는 보조 판정기를 사용했다. 새 흐름의 세부 계열 증거와 원래 서비스 후보의 점수를 결합했다. '+refs(('세부 계열 판정','local_family.py'),('최종 설정',f'runs/{who}/lock.json')))
        elif who.startswith('domain_'):
            add('최종 분류기는 별도의 공개 도메인 식별 신경망이 같은 패킷열에서 뽑은 표현으로 기존 후보 쌍을 재판정했다. '+refs(('학습한 투영과 대조군','domain_pair.py')))
        elif who.startswith('chooser_'):
            add('최종 분류기는 독립 경량 모델과 원래 모델의 답이 갈리는 경우에 패킷 앞부분을 바꾸면서 얻은 점수와 흐름 통계로 최종 답을 골랐다. '+refs(('불일치 판정','chooser.py')))
        elif who.startswith('fold_'):
            add('최종 설정에서 학습한 서비스 쌍과 표집 범위는 동결한 설정에서 확인할 수 있다. '+refs(('최종 서비스 쌍 설정',f'runs/{who.split("-")[0]}/lock.json')))
        elif who.startswith('motif_'):add('최종 모델은 가장 유력한 두 서비스에서 반복되는 세 패킷 조합을 추가로 비교했다. 학습 중 뽑은 조합과 실제 흐름 사이의 차이를 기존 판정에 반영했다. '+refs(('패킷 조합 비교','motif.py')))
    tb=[]
    for name,desc in [('base','기존 모델'),('fold_basic_mid','같은 218만 학습 표본 · 기본 통계'),('fold_geometry_mid','같은 표본 · 패킷과 왕복 구간'),('fold_aligned_mid','같은 표본 · 송수신 순서 추가'),(who,'개발에서 선택한 패킷 모델'),(ext,'공개 QUIC/TLS 헤더 추가 후보'),(sm,'독립 경량 모델'),(tiny,'소형 모델')]:
        a=score('test',name);b=score('blind',name)
        if a:tb.append([desc,pct(a['accuracy']),pct(a['macro_f1']),f"{a['three']:,}",pct(b['accuracy']) if b else '—',pct(b['macro_f1']) if b else '—'])
    add(table(['방법','기존 정확도','기존 Macro-F1','세 방향 오답','새 표본 정확도','새 표본 Macro-F1'],tb))
    plan=optional('ablation_plan.json')
    if plan:
        guide=['후보 쌍 보정만 사용','항상 같은 가중치로 결합','흐름별 가중치','도착 순서 추가','크기 순서 추가','오류 표집 비율 미보정'];abl=[]
        for name,title in zip(plan['packet_model_comparators'],guide):
            a=score('blind',name)
            if a:abl.append([title,pct(a['accuracy']),pct(a['macro_f1']),f"{a['three']:,}"])
        if abl:
            add('어떤 설계가 차이를 만들었는지 보기 위해 새 표본의 정답을 열기 전에 다음 대조군을 정했다. 각 행은 이미 개발 자료로 학습된 하나의 53종 분류기다. '+link('사전에 고정한 대조군','ablation_plan.json'))
            add(table(['패킷 기반 방법','새 표본 정확도','새 표본 Macro-F1','세 방향 오답 수'],abl))
    extmetric=score('test',ext)
    if extmetric:
        gap=extmetric['needed_for_95']
        add(f"헤더 입력을 허용한 별도 후보는 2,371,448건에서 {pct(extmetric['accuracy'])}였다. "+(f"95%까지 {gap:,}건이 남았다." if gap else "이 입력 조건에서는 95%를 달성했다.")+" 12개월치 원본 공개 자료를 확보해 기존 시험의 ID, 원시 패킷열, 37개 흐름 통계와 6개 추가 입력이 모두 일치함을 확인한 뒤 공개 헤더 필드를 채점했다. "+refs(('공식 필드 대조 기록','cache/test/tls_ready.json'),('헤더 입력 결과',f'scores/test/{ext}.json')))
    support,sub=counts('blind',who)
    add(f"새 표본은 CESNET M에서 XS의 모든 동일 30패킷 방향·크기 패턴을 빼고, 한 해에 걸쳐 예약한 별도 그룹이다. 실제로 관측된 서비스는 {support}종이다. 위 표는 두 집단 모두 53종을 분모로 Macro-F1을 계산했다. 관측 서비스만 평균한 새 표본 Macro-F1은 {pct(sub)}다. 기존 시험은 연중 같은 망의 반복 벤치마크다. "+refs(('기존 시험',f'scores/test/{who}.json'),('새 표본',f'scores/blind/{who}.json'),('표본 구성','reserve.py')))
    add(f"기존 모델의 오답 {test['corrected']:,}건을 바로잡고, 기존 정답 {test['broken']:,}건을 새로 틀렸다. 전체 순증은 {test['corrected']-test['broken']:,}건이었다. 정확도 개선은 {pp(test['acc_delta_pp'])}, 날짜별 짝지은 재표집 95% 구간은 {pp(test['acc_delta_day95_pp'][0])}~{pp(test['acc_delta_day95_pp'][1])}였다. 지목한 세 방향의 원래 오답을 모두 맞혀도 기존 시험 정확도는 94.901%다. 95%를 넘으려면 다른 서비스에서도 순증이 필요하다.")
    target_file=f'scores/test/{who}_family_outcomes.csv'
    if (P/target_file).exists():
        requested=[('Ads / app-measurement.com','default-background'),('Ads / doubleclick.net','default-background'),('Google background / region#.analytics.google.com','google-ads'),('Default / app-analytics-services.com','google-ads'),('Default / adtrafficquality.google','google-ads')]
        fam=rows(target_file);vals=[]
        for family,pred in requested:
            q=next((r for r in fam if r['family']==family and r['prediction']==pred and r['visible_packets']=='all'),None)
            if q:vals.append([family,pred,f"{int(q['rows']):,}",f"{int(q['baseline_count']):,}",f"{int(q['model_count']):,}",pp(float(q['rate_change_pp']))])
        add(table(['실제 계열','잘못 예측한 서비스','전체 흐름','기존 오답','최종 오답','오류율 차이'],vals))
        add(link('길이별 계열 오분류와 일 단위 신뢰구간',target_file))
    if rem:
        top=rem['top_remaining_pairs'][:4]
        add(f"최종 오답 {rem['wrong']:,}건 중 기존 상위 네 후보에 정답이 들어 있던 건은 {rem['remaining_with_truth_in_original_topk']['4']:,}건이었다. 기존 세 방향 오답 가운데 {rem['old_three_corrected']:,}건은 정답으로 바뀌고 {rem['old_three_to_different_wrong']:,}건은 다른 오답으로 이동했다. 가장 많이 남은 방향은 "+', '.join(f"{u['truth']} → {u['predicted']} {u['errors']:,}건" for u in top)+'이다. '+refs(('오답 이동 내역',f'scores/test/{who}_remaining.json')))
        needed=test['needed_for_95'];can=rem['remaining_with_truth_in_original_topk']['4']
        if needed>0 and can:
            add(f"원래 후보 네 개 중에서 항상 정답을 고를 수 있다고 가정하면 기존 시험 정확도의 상한은 {pct(rem['original_cap_four'])}였다. 95%까지의 {needed:,}건은 아직 정답이 상위 네 후보에 있는 오답의 {100*needed/can:.1f}%에 해당한다. 다른 정답을 해치지 않고 그만큼 순증해야 한다.")
    byclass=rows(f'scores/test/{who}_services.csv');sort=sorted(byclass,key=lambda a:float(a['delta_f1_pp']));pos=sum(float(a['delta_f1_pp'])>0 for a in sort);neg=sum(float(a['delta_f1_pp'])<0 for a in sort)
    add(f"서비스별 F1은 {pos}종에서 상승하고 {neg}종에서 하락했다. 증가 폭이 컸던 세 서비스는 "+', '.join(z['service']+' '+pp(float(z['delta_f1_pp'])) for z in sort[:-4:-1])+'였다. 반대 끝에 있던 세 서비스는 '+', '.join(z['service']+' '+pp(float(z['delta_f1_pp'])) for z in sort[:3])+'였다. '+refs(('서비스별 건수와 F1',f'scores/test/{who}_services.csv'),('월별 결과',f'scores/test/{who}_months.csv')))
    write_more(out,lock,test,blind,bm,pkg)
    R.mkdir(exist_ok=True,parents=True);target=R/'53종_분류와_시간강건성.md';temp=target.with_suffix('.tmp');temp.write_text('\n\n'.join(out)+'\n');temp.replace(target)
def write_more(out,lock,test,blind,bm,pkg):
    add=out.append;who=lock['canonical'];sm=lock['student'];tiny=lock['compact']
    add(heading('날짜나 망을 바꿨을 때'))
    fwd=read('forward_choices/future.json');tb=[]
    for mo,v in fwd.items():
        m=v['methods'];tb.append([month(mo),f"{v['n']:,}",pct(m['frozen']['macro_f1']),pct(m['simple']['macro_f1']),pct(m['winner']['macro_f1'])])
    add('2024년 6~11월까지만 학습한 별도 모델에서 1월 Macro-F1로 업데이트 방식을 고정했다. 직전 달 라벨 500개를 쓸 수 있을 때, 1월에 가장 높았던 불확실 표본·의사 라벨 방식은 뒤의 네 달 모두 단순 보정에 졌다. 날짜가 섞인 53종 평가로 미래 성능을 예측하기 어려운 이유다. '+link('1월 선택과 미래 월별 성적','forward_choices/future.json'))
    add(table(['예측 월','흐름 수','업데이트 없음 F1','단순 보정 F1','1월 선택 방법 F1'],tb))
    strong=read('strong500/results.json');ab=read('strong500/ablations/natural_results.json');tb=[]
    for mo,v in strong['natural'].items():
        a=v['plain'];b=v['random_partner'];c=v['matched'];ci=c['vs_plain_day95'];geom=ab.get(mo,{}).get('geometry_only')
        tb.append([month(mo),f"{a['acc']:.2f} / {a['f1']:.2f}",f"{b['acc']:.2f} / {b['f1']:.2f}",f"{c['acc']:.2f} / {c['f1']:.2f}",f"{geom['f1']:.2f}" if geom else '—',f"{ci[0]:+.2f}~{ci[1]:+.2f}"])
    add('더 강한 과거 모델을 쓰는 실험에서는 세 번의 초기화마다 직전 달 500건과 과거 보관 표본 2,000건을 같은 조건으로 제공했다. 최근 흐름과 같은 정답을 가진 과거 흐름 중 패킷 표현이 비슷한 흐름을 짝짓고, 두 경쟁 서비스에 대한 점수 차이를 함께 학습했다. 아래는 3월에서 설정을 정한 뒤의 4~5월이며, 셀은 정확도 / 53종 Macro-F1(%)이다. '+link('500건 업데이트 조건과 결과','strong500/results.json'))
    add(table(['예측 월','단순 업데이트','무작위 같은 서비스 짝','유사한 짝과 경쟁 점수','유사도만 사용한 F1','단순 대비 F1 95% 구간(%p)'],tb))
    add('무작위 같은 서비스 짝도 두 달 모두 단순 업데이트보다 평균 정확도가 높았다. 경쟁 서비스 이름까지 맞추는 보너스의 이득은 같은 패킷 유사도로만 짝지은 대조군과의 차이 및 신뢰구간으로 판단해야 한다. 희귀 서비스를 더 자주 뽑는 500건 표집에서는 결과 순위가 달라졌다. '+link('같은 행과 배치 예산의 대조 실험','strong500/ablations/natural_results.json'))
    extra=optional('strong500_transfer/natural.json')
    if extra:
        t=[]
        for mo,q in extra.items():
            d=q['metrics'];t.append([month(mo),f"{q['rows']:,}",q['classes'],pct(d['plain']['accuracy']),pct(d['matched']['accuracy']),pct(d['plain']['macro_f1']),pct(d['matched']['macro_f1'])])
        add('같은 업데이트 가중치를 별도 M 자연 표본의 원시 패킷과 흐름 통계에 적용했다. 과거 학습, 보정, 모델 선택 및 앞선 시험에서 이미 본 패킷 모양을 제외했다. '+link('M 표본의 독립 재평가','strong500_transfer/natural.json'))
        add(table(['예측 월','흐름 수','관측 종','단순 정확도','유사한 짝 정확도','단순 F1','유사한 짝 F1'],t))
    future_paths={m:optional('forward_pairs/'+m+'/future.json') for m in ('score','basic','aligned','pooled','stable','random')}
    if future_paths['aligned']:
        add('12월·1월에 후보 쌍을 직접 학습하고 2월에 보정 강도를 고정한 실험도 진행했다. 시간순 기초 모델을 그대로 썼을 때와 방향별 패킷 순서를 추가했을 때의 3~5월 결과다. '+link('과거 학습 후보 쌍의 미래 평가','forward_pairs/aligned/future.json'))
        add(table(['예측 월','흐름 수','기존 정확도 / F1','방향별 순서 정확도 / F1','F1 변화'],[[month(m),f"{v['rows']:,}",pct(v['base_acc'])+' / '+pct(v['base_f1']),pct(v['acc'])+' / '+pct(v['f1']),pp(v['delta_pp'][1])] for m,v in future_paths['aligned'].items()]))
    trials=optional('handshake_views/future.json')
    if trials:
        add('초기 핸드셰이크 의존도를 줄이는 실험에서는 12월·1월에 앞 8개, 9번째 이후, 전체 패킷을 각각 보는 모델을 학습했다. 2월 날짜를 나누어 결합 강도와 서비스 쌍별 가중치를 정하고 3~5월에 적용했다. 기존 분류기의 상위 네 후보와 전체 흐름 통계는 공통 입력이다. [QUIC의 핸드셰이크 제거 선행 실험](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf) · '+link('같은 입력 행과 예산의 미래 결과','handshake_views/future.json'))
        add(table(['월','기존 정확도','전체 패킷 보정','뒤쪽만 보정','앞·뒤 균등 결합','서비스 쌍별 결합'],[[month(m),*[pct(q[k]['accuracy']) for k in ('baseline','full','late','uniform','pair')]] for m,q in trials.items()]))
    hosting=optional('hosting_shift/inference_3seeds.json')
    if hosting:
        effect=[q['unseen']['estimators']['cross_host']['vs_plain']['delta_pp'] for q in hosting['months'].values()]
        add('새 목적지 네트워크 대역으로 넘어가는 네 달을 별도로 보면, 서로 다른 대역을 짝지어 학습한 방법의 F1 변화는 월순 '+', '.join(pp(v[1]) for v in effect)+'였다. 평균 정확도는 네 달 모두 낮아졌다. 모델 입력에서 주소를 제외하고, 대역은 학습 표본 구성과 전이 평가에만 썼다. '+link('세 시드와 네 달의 비교','hosting_shift/inference_3seeds.json'))
    week=[]
    for part,title in [('week45','2022년 45주'),('week47','2022년 47주')]:
        q=score(part,who)
        if q:week.append([title,f"{q['rows']:,}",pct(q['accuracy']),pp(q['acc_delta_pp']),pct(q['macro_f1']),pp(q['f1_delta_pp'])])
    if week:
        add('연중 학습한 최종 분류기의 가중치를 고정하고 CESNET의 2022년 트래픽에도 적용했다. 공개 기초 모델은 같은 수집망의 2022년 44주에서 사전학습됐다. 아래 두 주는 과거 연도로의 전이고, 위의 미래 월 예측과 시간 방향이 다르다. [공개 모델과 학습 주차](https://cesnet.github.io/cesnet-models/getting_started/)')
        add(table(['수집 주','흐름 수','정확도','기존 대비','Macro-F1','기존 대비'],week))
    ext=optional('itc_service/'+who+'.json')
    if ext:
        cc=read('itc_service/cohort.json');ss=ext['sets'];a=ss['all'];t=[]
        for what,title in [('all','전체'),('new_CD','새 수집 환경 C·D'),('exact_only','과거 공식 이름과 정확히 일치')]:
            if what in ss:
                q=ss[what];t.append([title,q['rows'],q['support'],pct(q['control_accuracy']),pct(q['accuracy']),pct(q['f1_supported']),pp(q['delta_accuracy_pp'])])
        add(f"ITC의 외부 모바일 패킷 캡처에서 53개 출력과 가중치를 그대로 사용했다. {cc['archives']}개 아카이브의 캡처 {cc['captures']}개를 처리했고, 정답을 독립적으로 붙일 수 있는 {cc['represented_captures']}개 캡처의 {cc['rows']:,}개 고유 흐름이 남았다. 서비스 이름은 과거 공식 이름의 다일 일치 또는 공개 규칙으로 평가 때만 정했다. 둘이 충돌한 {cc['labels']['sources_disagree']}건과 정답 근거가 없는 {cc['labels']['no_historical_or_explicit_public_label']}건을 제외했다. 희귀 서비스는 한두 건만 포함될 수 있어 전체 53종의 망 간 성능으로 일반화하기 어렵다. "+link('외부 분류 결과','itc_service/'+who+'.json')+' · [데이터 논문](https://link.springer.com/article/10.1186/s13104-024-06817-5)')
        add(table(['외부 표본','흐름 수','관측 종','기존 정확도','최종 정확도','관측 종 Macro-F1','정확도 변화'],t))
    transfer=optional('itc_service/adapt_results.json')
    if transfer:
        cfg=read('itc_service/adapt_lock.json');v=transfer['sets']['CD'];choice=cfg['selection'];tx=v[choice]
        add(f"망을 옮긴 뒤의 큰 손실을 줄일 수 있는지도 시험했다. ITC A·B·E의 {cfg['source_captures']}개 캡처, {cfg['source_classes']}개 서비스, {cfg['source_labels']}개 정답 흐름을 보관하고 C·D의 {tx['rows']}건을 분류했다. 각 예측에서 과거 흐름과의 패킷 임베딩 유사도를 계산하고 같은 캡처·서비스에 속한 사례는 가장 가까운 하나만 반영했다. 방법과 설정은 A·B·E 중 하나를 번갈아 빼고 선택했다. C·D의 정답은 적응에 쓰지 않았다. C·D 전체의 기존 점수는 앞선 무적응 평가에서 확인한 상태였다. "+link('외부망 적응의 선택과 대조군','itc_service/adapt_results.json'))
        txs=[['원래 분류기','frozen'],['서비스 비율만 보정','prior'],['일반 최근접 사례','knn'],['캡처별 가장 가까운 사례','capture'],['경쟁 서비스까지 거리 보정','boundary'],['선형 분류층','linear']]
        add(table(['C·D에서 비교한 방법','정확도','관측 종 Macro-F1'],[[title,pct(v[key]['accuracy']),pct(v[key]['f1_supported'])] for title,key in txs]))
        ci=tx['vs_knn']['paired_capture95_pp'][0];add(f"선택한 방법과 일반 최근접 사례의 정확도 차이는 {pp(tx['vs_knn']['delta_accuracy_pp'])}, 캡처 단위 95% 구간은 {pp(ci[0])}~{pp(ci[1])}였다. 외부 유사 사례를 보관하는 효과가 컸고, 캡처당 한 사례만 쓰는 규칙의 추가 효과는 이 표본에서 확정하기 어렵다. [실행 가능한 모바일 망 적응 예제](모바일망_적응예제.zip)")
    verify=optional('itc_service/similarity_results.json')
    if verify:
        key=verify['source_chosen'];v=verify['sets']['CD'][key];ci=v['paired_capture95_pp'][0]
        add(f"모바일 두 흐름이 같은 서비스인지 따로 학습하는 실험도 했다. 앞 8개와 뒤 22개 패킷에서 뽑은 별도 표현을 넣고, 다른 환경·캡처의 흐름 쌍으로 유사도를 학습했다. A·B·E에서 선택된 방식은 {key}였고 C·D 정확도는 {pct(v['accuracy'])}, 관측 서비스 Macro-F1은 {pct(v['f1_supported'])}였다. 기존 캡처별 최근접 방식 대비 정확도 차이의 95% 구간은 {pp(ci[0])}~{pp(ci[1])}였다. C·D는 앞서 적응 모델을 시험한 환경이므로 이 결과는 같은 자료의 후속 비교다. "+link('모바일 쌍 유사도 통제 실험','itc_service/similarity_results.json'))
    mir=read('mirage19/strong_paired_capture_results.json')['results'];tb=[]
    for tag,title in [('all','두 기기 합계'),('Mi5','Mi5 시험'),('Nexus7','Nexus 7 시험')]:
        q=mir[tag];c=q['models']['global_geometry'];a=q['models']['global_aligned'];b=q['models']['global_aligned_graph_aligned']
        tb.append([title,f"{q['rows']:,}",pct(c['accuracy'])+' / '+pct(c['macro_f1']),pct(a['accuracy'])+' / '+pct(a['macro_f1']),pct(b['accuracy'])+' / '+pct(b['macro_f1'])])
    add('MIRAGE-2019에서는 실제 Android 앱 20종을 구분했다. 한 기기에서만 학습한 분류기를 반대 기기에서 시험하고 방향을 바꿔 반복했다. 기기 간에 같은 패킷 패턴이 학습과 시험에 함께 들어가지 않도록 분리했다. 이 시험은 제안한 패킷 표현과 후보 비교를 다른 앱 목록으로 옮겼을 때의 결과다. '+link('기기별 캡처 재표집 비교','mirage19/strong_paired_capture_results.json')+' · [MIRAGE-2019](https://traffic-arclab.github.io/datasets/mirage-2019.html)')
    add(table(['평가 기기','흐름 수','흐름·왕복 통계 정확도 / F1','방향별 순서 추가','후보 쌍 비교 추가'],tb))
    k=mir['all']['models']['global_aligned_graph_aligned']['comparisons']
    a=k['global_geometry']['capture95_pp'][0];b=k['global_aligned']['capture95_pp'][0]
    add(f"기초 통계 대비 정확도 차이의 캡처별 95% 구간은 {pp(a[0])}~{pp(a[1])}였다. 방향별 순서를 이미 쓰는 강한 대조군에 후보 쌍 재판정만 더한 차이는 {pp(b[0])}~{pp(b[1])}였다. Mi5에서는 기초 통계 대비 정확도는 늘고 Macro-F1은 소폭 떨어졌다.")
    sessions=optional('mirage19/sessions/results.json')
    if sessions:
        add(f"실제 앱을 한 번 실행한 캡처 전체에서 어떤 앱이 실행 중이었는지도 확인했다. 이 실험은 예측 단위가 캡처이며 대상은 Android 앱 20종이다. 원래 {sessions['raw_biflows']:,}개 양방향 흐름 중 데이터가 있는 패킷이 3개 이상인 {sessions['included']:,}개를 사용했다. 흐름별 프로세스 이름을 보지 않고 배경 트래픽을 포함했다. 모든 방법은 반대편 기기에서 시험했고, 단말·주소·포트·앱 이름·캡처 이름을 특징으로 쓰지 않았다. 각 캡처 경계는 수집기가 알려 준다. "+link('흐름 수별 실제 앱 실행 세션 성적','mirage19/sessions/results.json'))
        result=[]
        for k in (5,10,20,0):
            q=sessions['cohorts'][str(k)]['combined'];v=q['all']
            result.append(['전체' if k==0 else f'{k}개',v['rows'],pct(q['mean_flow']['accuracy']),pct(q['unigram']['accuracy']),pct(q['paired_shapes']['accuracy']),pct(v['accuracy']),pct(v['macro_f1'])])
        add(table(['캡처당 관측 흐름','캡처 수','흐름 예측 평균','패턴 빈도','패턴 쌍 포함','세 정보 결합','결합 Macro-F1'],result))
        add('5·10·20개 조건은 해당 개수 이상인 캡처에서 무작위로 같은 개수만 골랐다. 흐름 사이의 절대 시작 시각이 제공되지 않아 실시간 첫 10개에 대한 성적으로 해석하기 어렵다. 이 표의 정확도와 개별 흐름의 53종 서비스 정확도는 분모와 과제가 다르다.')
    add('![세 방향 오분류 건수와 월 500건 업데이트의 미래 효과](오류와_시간강건성.png)')
    add(heading('경량 모델에서 보존한 성능'))
    if pkg:
        t=[]
        for key,model in [('student',sm),('compact',tiny)]:
            a=score('test',model);b=score('blind',model);v=pkg['models'][key]
            if a and b:t.append(['경량 모델' if key=='student' else '소형 모델',f"{v['bytes']:,}",pct(a['accuracy']),pct(a['macro_f1']),pct(b['accuracy']),pct(b['macro_f1'])])
        add(table(['독립 실행 파일','바이트','기존 정확도','기존 Macro-F1','새 표본 정확도','새 표본 Macro-F1'],t))
        if bm:
            sizes=pkg['models'];lat=bm['latency'];readms=lambda n,k:lat[str(n)][k]['median_ms']
            add(f"최종 연구 모델의 추론에 필요한 파일을 같은 DEFLATE 방식으로 압축하면 {bm['deflate_bytes']:,}바이트다. 경량 모델은 이 크기의 {100*sizes['student']['bytes']/bm['deflate_bytes']:.2f}%, 소형 모델은 {100*sizes['compact']['bytes']/bm['deflate_bytes']:.2f}%다. 로컬 {bm['hardware']} CPU 두 스레드에서 1건 추론 중앙값은 연구 모델 {readms(1,'teacher'):.2f}ms, 경량 모델 {readms(1,'student'):.2f}ms, 소형 모델 {readms(1,'compact'):.2f}ms였다. 128건 배치는 각각 {readms(128,'teacher'):.1f}, {readms(128,'student'):.1f}, {readms(128,'compact'):.1f}ms였다. 다른 학습 작업이 함께 실행된 환경의 측정치다. "+link('파일 크기, 원시 입력 일치율, 지연시간','deploy_benchmark.json'))
        ct=[]
        for name,desc in [('slim_old','이전 경량 모델'),('slim_distilled_hard','정답 라벨'),('slim_distilled_original','기존 교사 점수'),(sm,'최종 경량 모델')]:
            a=score('blind',name)
            if a:ct.append([desc,pct(a['accuracy']),pct(a['macro_f1'])])
        if ct:add(table(['새 표본의 경량 대조군','정확도','Macro-F1'],ct))
        add('학생은 교사의 분류기들을 호출하지 않고 원시 패킷 배열과 흐름 통계만 입력받는다. 배포 압축에는 실행기, 예제, 입력 스키마, 클래스 목록이 들어 있다. [연구 모델](53종_연구분류기.zip) · [경량 모델 두 크기](53종_경량분류기.zip)')
        if any((P/'slim').glob('*_bits_*.package_dev.json')):
            pool=[]
            for fn in (P/'slim').glob('*_bits_*.package_dev.json'):
                q=json.loads(fn.read_text())
                if q['bytes']<=850000:pool.append(q)
            if pool:
                q=max(pool,key=lambda it:it['acc'])
                add(f"가중치의 저장 정밀도도 바꿔 보았다. 850,000바이트 이하의 혼합·저정밀 후보 중 개발 정확도가 가장 높았던 파일은 {q['bytes']:,}바이트, 개발 정확도 {pct(q['acc'])}였다. 가중치를 불러온 뒤 계산은 FP32 CPU에서 수행한다. 저장 크기 감소와 연산 정밀도는 구분했다. "+link('가중치 비트 수의 대조 실험','precision.py'))
        groups=[]
        for mode,desc in [('mse','가중치 평균제곱오차'),('random','무작위 경쟁 서비스'),('crossentropy','53종 교차엔트로피'),('rival','가장 혼동하는 경쟁 서비스')]:
            item=optional(f'slim/distilled_tuned_boundary_group_{mode}/results.json')
            if item:
                tag=item['final'];v=read('slim/'+tag+'.done.json');groups.append([desc,f"{v['bytes']:,}",pct(v['full_dev_accuracy']),pct(v['full_dev_macro_f1'])])
        if groups:
            add('같은 학생을 출력 채널 16개씩 묶고, 각 묶음에 2~8비트 중 하나를 배정했다. 바이트 상한은 850,000으로 맞췄고 아래는 24만 개발 흐름의 결과다. 손실 민감도로 저장 정밀도를 정하는 방식에는 선행 연구가 있다. 여기서는 실제로 혼동하는 경쟁 서비스와의 점수 차이를 보존할 때의 추가 효과를 비교했다. '+link('묶음별 비트 할당 대조','group_precision.py')+' · [HAWQ-V2](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d77c703536718b95308130ff2e5cf9ee-Abstract.html)')
            add(table(['비트 배정 기준','바이트','개발 정확도','개발 Macro-F1'],groups))
        quant=optional('slim/distilled_tuned_boundary_bits_groups_codes_scale_margin.done.json')
        if quant:
            before=read('slim/distilled_tuned_boundary_bits_group_rival288.done.json')
            add(f"같은 비트 배분에서 원래 학생의 상위 네 서비스 점수 차이와 정답을 이용해 정수 코드, 채널 배율과 편향을 다시 학습했다. 개발 정확도는 {pct(before['full_dev_accuracy'])}에서 {pct(quant['full_dev_accuracy'])}로 바뀌었고 파일 크기는 {before['bytes']:,}바이트에서 {quant['bytes']:,}바이트가 됐다. "+link('저정밀 학생의 증류·복원 실험','scale_distill.py'))
        comparison=f'scores/blind/{tiny}_paired_controls.csv'
        if (P/comparison).is_file():
            byname={a['control']:a for a in rows(comparison)};compar=[]
            for name,title in [('slim_distilled_tuned_boundary_bits_group_random276','무작위 경쟁 서비스'),('slim_distilled_tuned_boundary_bits_group_crossentropy288','53종 교차엔트로피'),('slim_distilled_tuned_boundary_bits_group_rival288','경쟁 점수 · 코드 재학습 전'),(tiny,'최종 소형 모델'),(sm,'최종 경량 모델')]:
                if name not in byname:continue
                item=byname[name];q=score('blind',name)
                compar.append([title,pct(q['accuracy']),pct(q['macro_f1']),pp(float(item['accuracy_delta_pp'])),pp(float(item['accuracy_lo_pp']))+'~'+pp(float(item['accuracy_hi_pp']))])
            add('개발 단계에서 선택을 마친 뒤 같은 새 표본으로 저정밀 방식들을 다시 비교했다. 마지막 두 열은 최종 소형 모델에서 해당 행의 대조군을 뺀 값이다. '+link('소형 모델의 날짜별 짝 비교',comparison))
            add(table(['방법','새 표본 정확도','새 표본 Macro-F1','최종 소형의 정확도 차이','날짜별 95% 구간'],compar))
    add(heading('월 500건을 확인할 때의 승패'))
    add('이 실험의 목적은 월별 서비스 바이트 점유율의 오차를 줄이는 것이다. 기존 방식을 고정했다. 바이트 수에 비례해 100건을 뽑아 예측 서비스별 오류율을 추정하고, 나머지 400건은 바이트 수와 추정 오류율의 곱이 큰 순서로 확인했다. 기준은 바이트 수 상위 500건이다. 아래 승패는 100번의 표집에서 평균 점유율 오차가 어느 쪽이 낮았는지를 센 값이다. 모델 자체의 분류 정확도와는 다른 지표다.')
    audits=[]
    for label,part in [('CESNET 단일 흐름 · 기존 시험','test'),('CESNET 단일 흐름 · 새 표본','blind')]:
        q=optional('audit/'+part+'_'+who+'.json')
        if q:audits.append((label,q['monthly']))
    for label,part in [('CESNET 서버 이력 · 기존 시험','test'),('CESNET 서버 이력 · 새 표본','blind')]:
        q=optional('audit/'+part+'_history_guarded_teacher.json')
        if q:audits.append((label,q['monthly']))
    fresh_reviews=optional('flow_history/fixed_review.json')
    if fresh_reviews:
        for part,label in [('fresh2','CESNET 새 166,442건 · 방향별 이력 보정'),('fresh4','CESNET 새 132,531건 · 고정 크기 소형')]:
            audits.append((label,fresh_reviews[part]['monthly']))
    audits.append(('MIRAGE 기기 교차',read('audit/mirage_strong_device.json')['models']['global_aligned_graph_aligned']))
    tb=[]
    for label,v in audits:
        vals=[(z['month'],z['methods']['fixed']['gain']) for z in v];win=[month(m) for m,g in vals if g>1.e-9];loss=[month(m) for m,g in vals if g< -1.e-9]
        top=sum(z['methods']['top']['error'] for z in v)/len(v);fx=sum(z['methods']['fixed']['error'] for z in v)/len(v)
        tb.append([label,f'{len(win)} / {len(loss)} / {len(v)-len(win)-len(loss)}',f'{top:.3f}',f'{fx:.3f}',', '.join(loss) or '없음'])
    add(table(['대상','승 / 패 / 무','상위 500 오차(%p)','서비스별 방식 오차(%p)','진 월'],tb))
    add(link('실행한 기존 정책','locked_audit.py')+' · '+link('외부 앱 표본의 월별 원자료','audit/mirage_strong_device.json'))
    if fresh_reviews:
        add('새 두 표본의 흐름 ID로 원본 송·수신 바이트 합계를 찾아 월별 점유율을 다시 계산했다. '+link('새 표본의 월별 오차와 표집 결과','flow_history/fixed_review.json'))
    add(heading('단일 흐름 모델에서 추가로 확인한 기여와 한계'))
    add('팀의 기여 후보는 **암호화된 서비스의 실제 오분류 쌍을 기준으로 송수신 패킷 순서를 맞추고, 여러 후보 쌍의 판단을 하나의 53종 답으로 조정하는 방법**이다. 같은 학습 행과 같은 분류기를 쓰고 입력 표현을 바꾼 비교, 새 패킷 패턴의 평가, 실제 Android 앱의 기기 교차 평가가 이 주장을 뒷받침한다. 패킷 크기와 방향의 순서, 후보 쌍 결합, 그래프 점수 추정에는 선행 연구가 있다. 세계 최초라는 판단에는 더 넓은 문헌 대조가 필요하다. [패킷 길이 시퀀스 연구](https://nmlab.korea.ac.kr/publication/published.papers/2017/2017.04-Payload_Size_Sequence_Signature-IJNM.Journal.pdf) · [후보 쌍 결합](https://proceedings.neurips.cc/paper/1997/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html) · [그래프상의 순위 추정](https://link.springer.com/article/10.1007/s10107-010-0419-x)')
    add('같은 수집망의 선행 연구는 Google 내부 서비스끼리의 혼동과 주 단위 성능 하락을 이미 보여 주었다. 통신 상호작용을 그래프로 표현하거나 대표 흐름을 이용해 증류하는 연구도 있다. 우리 실험이 추가한 근거는 측정·분석 계열의 오답을 흐름 단위로 특정하고, 방향별 패킷 크기의 순서 및 분포, 후보 쌍별 학습 표집, 미래 월의 소량 보정을 각각 대조군에 견준 결과다. [CESNET의 QUIC 서비스 분류](https://tma.ifip.org/2023/wp-content/uploads/sites/12/2023/06/tma2023-final13.pdf) · [상호작용 그래프 분류](https://www.sciencedirect.com/science/article/pii/S1568494624001972) · [대표 흐름과 대조 증류](https://www.sciencedirect.com/science/article/pii/S1389128624004237)')
    add('약하게 지지된 가설도 기록했다. 간접 비교를 실제 흐름끼리 맞춘 경우와 섞은 경우의 차이는 작았다. 소프트맥스 점수에 드러나지 않는 신경망 표현 548차원 중 경쟁 서비스 구분에 유리한 48방향을 추출했지만, 개발 자료에서 그 추가 예측의 최적 비중은 0이었다. 시간 이동 실험에서 같은 서비스의 과거 흐름과 짝짓는 방식은 두 달의 소량 라벨 실험에서 개선을 보였고, 다른 기기·망 또는 미래 전체에서 95%를 유지한다는 증거는 확보되지 않았다. '+link('표현공간 대조 실험','hidden_rivals/subspace.json')+' · [로짓의 영공간 선행 연구](https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_ViM_Out-of_Distribution_With_Virtual-Logit_Matching_CVPR_2022_paper.pdf)'.replace('Out-of_Distribution','Out-of-Distribution'))
    add('실험 자료는 [CESNET-QUICEXT-25](https://zenodo.org/records/17249078), [CESNET의 입력 필드 명세](https://cesnet.github.io/cesnet-datazoo/features/), [ITC 환경 C](https://data.mendeley.com/datasets/gp8r347j38/3), [ITC 환경 D](https://data.mendeley.com/datasets/mcmf627yh5/3)에서 확인할 수 있다.')
if __name__=='__main__':main()
