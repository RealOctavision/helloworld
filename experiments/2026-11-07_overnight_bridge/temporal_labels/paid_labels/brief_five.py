import csv
import json
import numpy as np
from sklearn.metrics import f1_score
from settings import *

ALL=list(range(701,706))
METHODS=['linear','prefix3_ce','prefix3_kd']


def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def filter_rows(data,**kw):
    return [r for r in data if all(str(r[k])==str(v) for k,v in kw.items())]


def main():
    assert SEEDS==ALL[-3:]
    led=[]
    for path in [ORIGINAL_PD,PD]:led.extend(filter_rows(json.loads((path/'purchases.json').read_text())['ledger'],purchased=4000))
    assert len(led)==10
    classes=cohorts()['classes']
    lrows=[]
    for r in sorted(led,key=lambda v:(v['seed'],v['policy'])):
        assert sum(r['per_class_fit'])+r['outside_paid']==4000
        for i,c in enumerate(classes):
            lrows.append(dict(seed=r['seed'],policy=r['policy'],paid=4000,in_scope=r['eligible_fit'],
                outside_paid=r['outside_paid'],covered=r['covered'],service=c,bought=r['per_class_fit'][i]))
    write_csv(PD/'label_counts.csv',lrows)
    data=read(PD/'scores.csv');serv=read(PD/'service_scores.csv')
    receipt=json.loads((PD/'scoring_receipt.json').read_text())
    for f,h in receipt['files'].items():assert digest(PD/f)==h
    out=['# 실제 라벨 4,000건 구매 정책의 다섯 시드 재현','',
      '2월 말 컷오프에서 3개월 전체 서비스 흐름을 받고 정답 4천 건만 읽었다. 같은 시드의 U는 무작위, D는 8만 무라벨 후보를 공개 W46로 임베딩한 뒤 64개 군집을 균등하게 뽑는다. 외부 서비스 정답도 지불하고 20종 표적에 속하는 흐름만 적합했다. 신규 세 개 시드의 구입 비용을 각각 딱 4,000으로 제한했다.','',
      '## 시드별 실제 획득량','',
      '|정책 / 시드|과제 적합|과제 외로 지불|관측한 서비스|0건 서비스|가장 적은 서비스와 건수|','|---|---:|---:|---:|---|---|']
    for s in ALL:
        for pol in POLICIES:
            r,=filter_rows(led,seed=s,policy=pol)
            a=np.array(r['per_class_fit'])
            missing=', '.join(c for c,n in zip(classes,a) if not n) or '없음'
            least=', '.join(c for c,t in zip(classes,a) if t==min(a))
            out+=[f"|{pol} / {s}|{r['eligible_fit']:,}|{r['outside_paid']:,}|{r['covered']}/20|{missing}|{least} ({min(a)}건)|"]
    out+=['','## 다섯 시드 모두 같은 평가행에서 나온 D−U','',
       '일반·균등 Macro-F1은 100점 척도, 아래 시드별 셀은 %p 차이다. 4월과 5월에 각 방법으로 얻은 모든 예측을 썼다. 동점은 양의 시드 수에 넣지 않았다. 원래 표본을 알고 고른 층화 oracle과 비교한 별도의 2시드 표는 상위 폴더에 보존했다.','',
       '|시험|모델·지표|U 평균|D 평균|701|702|703|704|705|양의 시드|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    effects=[]
    for t in [202504,202505]:
        for m in METHODS:
            for metric in ['macro_f1','uniform_macro_f1','accuracy']:
                by={}
                for pol in POLICIES:
                    by[pol]=np.array([float(filter_rows(data,target=t,method=m,seed=s,policy=pol)[0][metric])*100 for s in ALL])
                v=by['diverse64']-by['uniform']
                effects.append(dict(target=t,method=m,metric=metric,u_mean=by['uniform'].mean(),d_mean=by['diverse64'].mean(),
                    mean_delta_pp=v.mean(),positive_seeds=int(np.sum(v>0)),**{f'seed_{s}_delta_pp':i for s,i in zip(ALL,v)}))
                if metric!='accuracy':
                    fields=[str(t),m+' '+('일반' if metric=='macro_f1' else '균등'),
                        f"{by['uniform'].mean():.2f}",f"{by['diverse64'].mean():.2f}",*[f'{i:+.2f}' for i in v],f'{np.sum(v>0)}/5']
                    out+=['|'+'|'.join(fields)+'|']
    write_csv(PD/'paired_4k.csv',effects)
    out+=['','## 어떤 서비스에 라벨이 더 돌아갔고, 5월 F1이 어떻게 변했나','',
       '라벨은 시드당 평균 획득 건수이며 평균 F1 차이는 같은 시드의 D−U(%p)다. 희소 서비스의 분류 변화는 표적 예시 수와 함께 변한 관찰로 읽어야 한다. 군집화는 전체 학습 분포를 동시에 바꾸므로 특정 서비스 효과를 그 서비스의 구매량 하나에 인과적으로 귀속할 수 없다.','',
       '|서비스|U 평균 라벨|D 평균 라벨|U/D 획득 실패 시드|교사 ΔF1|CE 학생 ΔF1|KD 학생 ΔF1|','|---|---:|---:|---:|---:|---:|---:|']
    detailed=[];summarized=[]
    for c in classes:
        counts={pol:np.array([v['bought'] for v in filter_rows(lrows,service=c,policy=pol)]) for pol in POLICIES}
        base=dict(service=c,group='google-prefix14' if c.startswith('google-') else 'youtube' if c=='youtube' else 'other5',
            mean_bought_u=float(counts['uniform'].mean()),mean_bought_d=float(counts['diverse64'].mean()),
            missed_seeds_u=int(np.sum(counts['uniform']==0)),missed_seeds_d=int(np.sum(counts['diverse64']==0)))
        row=[c,f"{base['mean_bought_u']:.1f}",f"{base['mean_bought_d']:.1f}",f"{base['missed_seeds_u']} / {base['missed_seeds_d']}"]
        for t in [202504,202505]:
            for m in METHODS:
                ds=[]
                for s in ALL:
                    u,=filter_rows(serv,target=t,method=m,seed=s,service=c,policy='uniform')
                    d,=filter_rows(serv,target=t,method=m,seed=s,service=c,policy='diverse64')
                    diffs={f'delta_{k}_pp':100*(float(d[k])-float(u[k])) for k in ['precision','recall','f1','uniform_f1']}
                    detailed.append(dict(**base,target=t,seed=s,method=m,eval_support=int(u['n_service']),**diffs))
                    ds.append(diffs['delta_f1_pp'])
                summarized.append(dict(**base,target=t,method=m,mean_f1_delta_pp=np.mean(ds),positive_seeds=int(np.sum(np.array(ds)>0))))
                if t==202505:row.append(f'{np.mean(ds):+.2f}')
        out+=['|'+'|'.join(row)+'|']
    write_csv(PD/'service_deltas.csv',detailed);write_csv(PD/'service_summary.csv',summarized)
    out+=['','|5월 그룹(서비스 수)|시드당 U 라벨 합|시드당 D 라벨 합|교사 서비스평균 ΔF1|CE 학생 ΔF1|KD 학생 ΔF1|','|---|---:|---:|---:|---:|---:|']
    for g in ['google-prefix14','youtube','other5']:
        sel1=filter_rows(summarized,target=202505,group=g,method='linear')
        fields=[f'{g} ({len(sel1)})',f"{sum(v['mean_bought_u'] for v in sel1):.1f}",
                f"{sum(v['mean_bought_d'] for v in sel1):.1f}"]
        for m in METHODS:
            rates=[v['mean_f1_delta_pp'] for v in filter_rows(summarized,target=202505,group=g,method=m)]
            fields.append(f'{np.mean(rates):+.2f}')
        out+=['|'+'|'.join(fields)+'|']
    out+=['','## 해석 범위','',
       '같은 시점·기관의 표적 20종 폐쇄형 분류, 동일 공개 사전학습·8만 무라벨 후보를 이용할 수 있고 구매한 라벨 4천 건만 추가할 수 있는 조건이다. 새로운 기관, S 패널, 과제 외 트래픽 거절은 평가하지 않았다. 다섯 시드는 구매 순서와 학생 학습 무작위성 변화에 해당하고 다섯 독립 기관이나 다섯 시험월이 아니다. 1천·1만6천 건 예산으로 이 다섯 시드 일관성을 확대 해석할 수 없다.','',
       '재현 자료는 label_counts.csv(모든 시드 서비스 지지도), scores.csv/paired_4k.csv(모델별 점수와 차이), service_scores.csv/service_deltas.csv(서비스별 지원·정밀도·재현율·F1과 차이), purchases.json(신규 시드 실제 구매), scoring_receipt.json(같은 평가행 확인)에 있다.','']
    for stat in receipt['mask_changes']:out += [f"- {stat['month']} 기존 2시드 엄격 패널 {stat['prior_strict']:,}행에서 신규 노출 {stat['new_exclusions']:,}행을 더 제외해 {stat['n']:,}행을 공동 채점했다."]
    (PD/'RESULTS.md').write_text('\n'.join(out)+'\n')
    tested=0
    for month in [202504,202505]:
        with np.load(PD/f'pred_{month}.npz') as pred,np.load(HERE/'data'/f'common_{month}_mask.npz') as d:
            ids=pred['id'];order=np.argsort(d['id']);orig=d['id'][order]
            ix=order[np.searchsorted(orig,ids)];np.testing.assert_equal(d['id'][ix],ids)
            yy=d['y'][ix]
            for s in ALL:
                for pol in POLICIES:
                    p=pred[f'{s}_{pol}_4000_prefix3_kd']
                    row,=filter_rows(data,seed=s,policy=pol,method='prefix3_kd',target=month)
                    np.testing.assert_allclose(f1_score(yy,p,average='macro'),float(row['macro_f1']),rtol=1e-10)
                    tested+=1
    write_json(PD/'verification.json',dict(sklearn_metric_cells_rechecked=tested,fit_ledger_rows=len(lrows),paired_cells=len(effects),
        service_effect_rows=len(detailed),score_receipt=digest(PD/'scoring_receipt.json')))


if __name__=='__main__':main()
