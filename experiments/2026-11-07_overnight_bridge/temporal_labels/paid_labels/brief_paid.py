import csv
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score, accuracy_score

from settings import *

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def main():
    ledger=json.loads((PD/'purchases.json').read_text())
    report=json.loads((PD/'scoring_receipt.json').read_text())
    for n,sha in report['files'].items(): assert digest(PD/n)==sha
    scores=read(PD/'scores.csv')
    def sel(**kw):
        return [r for r in scores if all(r[k]==str(v) for k,v in kw.items())]
    def avg(r,key='macro_f1'):
        assert len(r)==2
        return np.mean([float(v[key])*100 for v in r])
    rows=['# 실제로 구매한 라벨 예산에서의 혼합20 성능','',
        '2월 말까지의 3개월간 전체 서비스 XS 트래픽에서 정답을 읽지 않고 뽑은 서로 다른 PPI 8만 개를 각 시드의 무라벨 후보로 삼았다. 701·702 두 번 재현했다. U는 무작위, D는 공개 W46 표현에서 64개 군집을 찾아 각 군집을 돌아가며 판독하는 방식이다. 20종 이외로 판독된 트래픽도 예산에서 차감했다.','',
        '## 구입한 라벨이 실제 적합으로 얼마나 이어졌나','',
        '|정책|지불|701 적합 / 관찰 서비스|702 적합 / 관찰 서비스|701 / 702 타 서비스 지불|',
        '|---|---:|---:|---:|---:|']
    for policy in POLICIES:
        for b in BUDGETS:
            r=sorted([v for v in ledger['ledger'] if v['policy']==policy and v['purchased']==b],key=lambda x:x['seed'])
            rows += [f"|{policy}|{b:,}|{r[0]['eligible_fit']:,} / {r[0]['covered']}종|{r[1]['eligible_fit']:,} / {r[1]['covered']}종|{r[0]['outside_paid']:,} / {r[1]['outside_paid']:,}|"]
    rows+=['','1,000건에서 한 번도 구입하지 못한 서비스와 딱 한 건 구입한 서비스를 구분했다.','',
           '|시드·정책|구매 0건|구매 1건|','|---|---|---|']
    labels=cohorts()['classes']
    for r in ledger['ledger']:
        if r['purchased']==1000:
            names=[', '.join(c for c,n in zip(labels,r['per_class_fit']) if n==x) or '없음' for x in [0,1]]
            rows += [f"|{r['seed']} {r['policy']}|{names[0]}|{names[1]}|"]
    rows+=['','## 같은 시험 행에서 비교한 일반 Macro-F1','',
        '4·5월의 기존 공통 입력에 1차 엄격 마스크를 씌우고 무라벨 정책에서 구입한 모든 ID·PPI와 같은 시험행도 공통으로 제거했다. A는 기존 방식으로 과제 라벨을 알고 나서 각 서비스 수를 같게 뽑은 적합 예산이며 U·D와 비용 정의가 다르다. 각 값은 두 시드의 평균이며 단위는 100점 척도다.','',
        '|예산|학습|4월 A 층화|4월 U|4월 D|5월 A 층화|5월 U|5월 D|','|---|---|---:|---:|---:|---:|---:|---:|']
    for b in BUDGETS:
        for m,n in [('linear','교사'),('prefix3_ce','CE 학생'),('prefix3_kd','KD 학생')]:
            line=[f'{b:,}',n]
            for t in (202504,202505):
                for p in ['oracle']+POLICIES:line.append(f'{avg(sel(target=t,policy=p,method=m,nominal_budget=b)):.2f}')
            rows+=['|'+'|'.join(line)+'|']
    rows+=['','서비스별 출현 빈도를 1/20로 맞춰 본 균등 Macro-F1도 같은 실험에서 계산했다. 아래는 4천 건의 4월·5월 평균이며 모든 예산과 시드별 값은 scores.csv에 있다.','',
        '|정책|교사 4월 / 5월|CE 학생 4월 / 5월|KD 학생 4월 / 5월|','|---|---:|---:|---:|']
    for pol in ['oracle']+POLICIES:
        line=[pol]
        for method in ['linear','prefix3_ce','prefix3_kd']:
            pair=[avg(sel(target=t,policy=pol,method=method,nominal_budget=4000),'uniform_macro_f1') for t in (202504,202505)]
            line.append(f'{pair[0]:.2f} / {pair[1]:.2f}')
        rows+=['|'+'|'.join(line)+'|']
    rows+=['','## 다양성 선택을 추가한 효과','',
        '표는 D−U의 5월 일반 Macro-F1 차이(%p)를 시드별로 보여준다. D와 U는 지불한 라벨 수가 같지만 얻은 서비스별 학습 예시는 서로 다르다. 두 정책은 같은 8만 무라벨 후보에서 출발했고, D는 추가로 공개 인코더 추론·군집화를 수행했다.','',
        '|지불|모델|시드 701|시드 702|두 시드 평균|','|---|---|---:|---:|---:|']
    diff=[]
    for b in BUDGETS:
        for m in ['linear','prefix3_ce','prefix3_kd']:
            for month in [202504,202505]:
                v=[]
                for s in SEEDS:
                    a,=sel(target=month,policy='uniform',method=m,nominal_budget=b,seed=s)
                    d,=sel(target=month,policy='diverse64',method=m,nominal_budget=b,seed=s)
                    v.append((float(d['macro_f1'])-float(a['macro_f1']))*100)
                diff.append(dict(target=month,nominal_budget=b,method=m,diverse_minus_uniform_701_pp=v[0],
                    diverse_minus_uniform_702_pp=v[1],mean_pp=np.mean(v)))
                if month==202505:rows += [f'|{b:,}|{m}|{v[0]:+.2f}|{v[1]:+.2f}|{np.mean(v):+.2f}|']
    write_csv(PD/'policy_deltas.csv',diff)
    rows+=['','## 적용 범위','',
        '이번 실험의 적은 라벨 조건은 과제에 새로 조회한 라벨 예산을 뜻한다. 공식 XS 데이터셋의 원래 라벨 품질, 2022년 W46 공개 학습, 8만 무라벨 PPI 확보, 20종 서비스 사전 정의, 최종 평가 정답은 별도 자원이다. 재현할 때는 서비스 라벨을 뒤에서만 열어야 한다. candidates.py와 policy.py는 서비스값을 읽지 않고 구매 순서 SHA를 기록한다. reveal.py만 그 좌표의 APP를 조회한다. 구매 정책은 이전에 산 라벨로 다음 구매 순서를 바꾸지 않는다.',
        '','20가지 중 반드시 하나로 분류하는 폐쇄형 시험이다. 과제 외 서비스가 실제 배포에서 섞일 때 이를 거절하는 능력은 이 표의 대상 밖에 있다. 모든 대상 서비스가 관측돼도 드물게 한두 건만 구입한 서비스는 대표성의 제약이 있다. 학습 시 공개 인코더·학생의 초기화는 동일하고 조건별로 5-fold OOF, 분류 손실과 CE/KD 비교를 적용했다.','',
        'A·U·D 원시 결과, 균등 Macro-F1, accuracy는 scores.csv, 서비스별 정밀도·재현율·F1은 service_scores.csv, 각 시드 서비스 구매량은 purchases.json, 실제 학습 가중치는 weights, 구매 순서는 ordered 파일·ordering.json에 있다.','']
    for m in report['mask_counts']:
        rows += [f"- {m['month']} 공통 패널 {m['n']:,}행, 1차 엄격 마스크 {m['primary_strict']:,}행, 추가 구매 입력과 같은 행 {m['extra_removed']:,}개 더 제외, 최종 {m['strict']:,}행."]
    (PD/'RESULTS.md').write_text('\n'.join(rows)+'\n')
    checks=0
    for month in (202504,202505):
        with np.load(PD/f'pred_{month}.npz') as p,np.load(HERE/'data'/f'common_{month}_mask.npz') as primary:
            ids=p['id'];orig=primary['id'];y=primary['y']
            byid=np.argsort(orig);positions=np.searchsorted(orig[byid],ids)
            np.testing.assert_equal(orig[byid[positions]],ids);yy=y[byid[positions]]
            for seed in SEEDS:
                for pol in POLICIES:
                    for k in ['linear','prefix3_ce','prefix3_kd']:
                        a,=sel(target=month,policy=pol,method=k,nominal_budget=4000,seed=seed)
                        v=p[f'{seed}_{pol}_4000_{k}']
                        np.testing.assert_allclose([float(a['macro_f1']),float(a['accuracy'])],
                            [f1_score(yy,v,average='macro'),accuracy_score(yy,v)],rtol=1e-12)
                        checks+=1
    write_json(PD/'verification.json',dict(metric_subset_checked=checks,
        verified_all_score_files=True,source_receipt=digest(PD/'scoring_receipt.json')))
    print('Wrote paid results and verified',checks,'metric pairs.')


if __name__=='__main__':main()
