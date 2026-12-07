"""Average metrics after full 53-way scoring. Retain all TP, FP and FN contributions."""
from w47_utils import *

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def select(data,**kw):return [r for r in data if all(str(r[k])==str(v) for k,v in kw.items())]

def main():
    walk=rows(HERE/'crosswalk.csv')
    new=rows(HERE/'services.csv')
    old_csv=D/'all53/services.csv';old=rows(old_csv)
    assert sha(HERE/'services.csv')==load(HERE/'score_receipt.json')['files']['services.csv']
    taxonomy=names('all53')
    group={'all53':taxonomy}
    labels=[r for r in walk if r['ext25_code']!='']
    group['five_changed']=[r['service'] for r in labels if r['domain_rule']=='changed']
    group['other48']=[r['service'] for r in labels if r['domain_rule']!='changed']
    group['identical47']=[r['service'] for r in labels if r['domain_rule']=='identical']
    assert [len(group[k]) for k in ['all53','five_changed','other48','identical47']]==[53,5,48,47]
    assert set(group['other48'])-set(group['identical47'])=={'default-background'}
    panels=[];services=[]
    for model,w47 in [('teacher_fusion','fusion'),('student447_archived','student447')]:
        for seed in (501,502):
            row_sets={}
            ww=select(new,task='all53',role=w47,seed=seed,operating='raw',stratum='both',view='strict')
            row_sets['W47']={r['service']:dict(f1=float(r['f1']),uniform_f1=float(r['service_uniform_f1']),recall=float(r['recall'])) for r in ww}
            for month in [202504,202505]:
                ref=select(old,population=f'xs_{month}',seed=seed,model=model)
                row_sets[str(month)]={r['service']:dict(f1=float(r['natural_f1']),uniform_f1=float(r['uniform_f1']),recall=float(r['recall'])) for r in ref}
            assert all(set(x)==set(taxonomy) for x in row_sets.values())
            for g,labels in group.items():
                for pop,cell in row_sets.items():
                    for metric in ['f1','uniform_f1','recall']:
                        panels.append(dict(group=g,n_classes=len(labels),model=w47,seed=seed,period=pop,metric=metric,
                            mean_percent=100*np.mean([cell[k][metric] for k in labels])))
            for label in taxonomy:
                cat='five_changed' if label in group['five_changed'] else 'identical47' if label in group['identical47'] else 'no_domain_list'
                for metric in ['f1','uniform_f1','recall']:
                    vals=[100*row_sets[k][label][metric] for k in ['W47','202504','202505']]
                    services.append(dict(service=label,group=cat,model=w47,seed=seed,metric=metric,w47_pct=vals[0],
                        xs_april_pct=vals[1],xs_may_pct=vals[2],w47_minus_may_pp=vals[0]-vals[2]))
    table(HERE/'definition_sensitivity.csv',panels);table(HERE/'definition_services.csv',services)
    summary=[]
    for model in ['fusion','student447']:
        for g in group:
            for metric in ['f1','uniform_f1','recall']:
                part=select(panels,model=model,metric=metric,group=g)
                vals=[np.mean([r['mean_percent'] for r in select(part,period=p)]) for p in ['W47','202504','202505']]
                deltas=[np.mean([r['w47_minus_may_pp'] for r in select(services,model=model,metric=metric,service=k)]) for k in group[g]]
                summary.append(dict(model=model,group=g,metric=metric,w47_pct=vals[0],xs_april_pct=vals[1],xs_may_pct=vals[2],
                    w47_minus_may_pp=vals[0]-vals[2],classes_lower_than_may_two_seed_average=int(np.sum(np.array(deltas)<0)),count=len(deltas)))
    table(HERE/'definition_summary.csv',summary)
    for model in ['fusion','student447']:
        base=select(rows(HERE/'vintage_comparison.csv'),role=model)[0]
        all53=select(summary,model=model,group='all53',metric='uniform_f1')[0]
        np.testing.assert_allclose([all53['w47_pct'],all53['xs_may_pct']],[float(base['w47_uniform_macro_f1_pct']),float(base['may25_uniform_f1_pct'])],atol=1e-8)
    out=['# 공식 도메인 표기 차이의 민감도','',
         'W47 전체 결과를 확인한 뒤 “공식 서비스맵 정의가 바뀐 다섯 서비스만 점수차를 만들었는가”를 조사한 후속 분해다. 원래 동결 53출력의 모든 허용된 실제 53종을 포함한 혼동표에 있는 서비스별 점수를 먼저 계산했다. 그런 뒤 표의 서비스 집합에 속하는 값만 평균했다. 제외한 다섯 실제 서비스에서 나머지 서비스로 들어온 오탐, 그리고 나머지 서비스에서 다섯 서비스로 잘못 나간 미탐을 모두 원래 분모에 유지했다. 후보 출력이나 시험 행을 48종으로 제한해 새로 추론하지 않았다.','',
         '|태그|W47에서만 쓰인 표기|EXT25에 추가된 표기|규칙 수 W47→EXT25|','|---|---|---|---:|']
    for r in [v for v in walk if v['service'] in group['five_changed']]:
        out += [f"|{r['service']}|{r['domains_removed_after_w47'].replace('|',', ') or '없음'}|{r['domains_added_after_w47'].replace('|',', ')}|{r['w47_domains']}→{r['ext25_domains']}|"]
    out+=['','와일드카드(*)는 저자의 CSV에 실제로 적힌 문자열 변화다. 이를 통해 각 패턴이 과거와 현재의 관측 PPI에서 실제로 몇 행을 다르게 라벨링했는지는 알 수 없다. default-background는 두 시기의 이름은 같지만 직접 도메인 목록의 동일성을 확인할 수 없어 “나머지 48”과 “확인된 47”을 모두 냈다.','',
       '|53출력 모델|평균낼 서비스|W47 서비스균등 F1|XS 4월 / 5월 서비스균등 F1|W47−5월 %p|5월보다 낮은 수|W47 / 5월 평균 재현율|',
       '|---|---|---:|---:|---:|---:|---:|']
    for m,title in [('fusion','교사'),('student447','큰 학생')]:
        for g,name in [('all53','전체 53'),('five_changed','표기 바뀐 5'),('other48','나머지 48'),('identical47','표기 동일 47')]:
            q=select(summary,model=m,group=g,metric='uniform_f1')[0];r=select(summary,model=m,group=g,metric='recall')[0]
            out += [f"|{title}|{name}|{q['w47_pct']:.2f}|{q['xs_april_pct']:.2f} / {q['xs_may_pct']:.2f}|{q['w47_minus_may_pp']:+.2f}|{q['classes_lower_than_may_two_seed_average']}/{q['count']}|{r['w47_pct']:.2f} / {r['xs_may_pct']:.2f}|"]
    out+=['','서비스맵 표기가 확인 가능한 47종에서도 평균이 낮으면, 발표에서는 하락이 그 다섯 서비스의 F1에만 국한되지 않았다고 말할 수 있다. 표기가 같아도 실제 도메인·앱 동작·설치 기반·트래픽·수집 장치·라벨 경계가 같다는 증거는 없다. 다섯 서비스에서 생긴 오분류가 다른 서비스의 정밀도에 영향을 줄 수도 있어 정확한 인과 기여량을 이 표로 분리하지 않는다. W47 표본 구성과 XS의 구성도 다르다. 전체 53종을 원래 빈도로 채점한 F1과 PPV를 비교하려면 당초 정의의 차이를 함께 표시해야 한다.','']
    (HERE/'DOMAIN_RULES.md').write_text('\n'.join(out))
    dump(HERE/'definition_receipt.json',dict(ext25_scores_sha=sha(old_csv),w47_scores_sha=sha(HERE/'services.csv'),
        crosswalk_sha=sha(HERE/'crosswalk.csv'),periods=['W47','202504','202505'],fit_or_query_change=False,
        summary_sha=sha(HERE/'definition_summary.csv'),note='Full 53-output prior-appropriate per-service metrics; changed-class true rows and predicted alerts retained in precision denominators. Observed-label and class prior limits apply.'))

if __name__=='__main__':main()
