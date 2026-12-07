"""Date-paired retrospective comparisons for fixed training and deployment conditions."""
import csv
import importlib.util
from collections import defaultdict
from statistics import mean

import numpy as np
import evaluate_balance as e

ev=e.base
spec=importlib.util.spec_from_file_location('recovery53_first_report',ev.HERE/'report.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
H=ev.confirm.HANG


def specs():
    for arch in ('rank','full'):
        w=arch+'_weighted';o=arch+'_kd'
        for rule in e.RULES:
            for name,left,right in [
                    ('weighting on matched 800 updates',o,w),
                    ('weighted model minus archived original','original',w),
                    ('weighted model minus teacher','teacher',w)]:
                yield arch,rule,name,{left+'__'+rule:-1,right+'__'+rule:1}
        for rule in ('strict','relaxed'):
            yield arch, rule, 'interaction of weighting and decision', {
                w+'__'+rule:1, o+'__'+rule:-1, w+'__raw':-1, o+'__raw':1}


def analyze(rows):
    baseline={(r['population'],int(r['seed']),r['model']+'__'+r['rule']):r for r in rows}
    cells=[]
    for j,pop in enumerate(ev.PANELS):
        d,_=ev.inputs(pop)
        y=d['y'].astype('i8');w=d['weight']
        dates,dc=np.unique(d['day'],return_inverse=True);n=len(dates)
        draws=np.vstack([np.ones(n,dtype='i8'),np.random.default_rng(2026110770+j).multinomial(n,np.full(n,1./n),prev.REPS)])
        calc={}
        combinations=list(specs())
        keys=sorted({k for _,_,_,terms in combinations for k in terms})
        for seed in ev.SEEDS:
            with np.load(e.HERE/f'predictions/{pop}_{seed}.npz') as z:
                np.testing.assert_array_equal(d['id'],z['id'])
                for arm in keys:
                    daily=np.bincount(dc*53**2+y*53+z[arm],weights=w,minlength=n*53**2).reshape(n,53**2)
                    blocks=defaultdict(list)
                    for i in range(0,len(draws),40):
                        for metric,vals in prev.series((draws[i:i+40]@daily).reshape(-1,53,53)).items():
                            blocks[metric].append(vals)
                    calc[seed,arm] = {k:np.concatenate(v) for k,v in blocks.items()}
                    for k,v in calc[seed,arm].items():
                        factor = 1 if k.endswith('100k') else 100
                        np.testing.assert_allclose(v[0],factor*float(baseline[pop,seed,arm][k]),atol=1e-7)
        for arch,rule,name,terms in combinations:
            for metric in calc[ev.SEEDS[0],keys[0]]:
                ds=[sum(c*calc[s,a][metric] for a,c in terms.items()) for s in ev.SEEDS]
                for seed,result in zip((*ev.SEEDS,'mean2'), [*ds,np.mean(ds,axis=0)]):
                    row=prev.paired_interval(pop,name,metric,result,seed)
                    cells.append(dict(arch=arch,rule=rule,**row))
        print('intervals',pop,flush=True)
    ev.confirm.write_csv(e.HERE/'paired.csv',cells)
    return cells


def markdown(rows,cells):
    def head(pop, arch, rule, metric):
        selected=[r for r in rows if (r['population'],r['model'],r['rule']) == (pop,arch,rule)]
        return mean(float(r[metric]) for r in selected)*(1 if metric.endswith('100k') else 100)
    tags={'xs_202504':'4월 XS','xs_202505':'5월 XS','fresh_s_may':'5월 S'}
    gates=ev.read(e.HERE/'development_gate.json')
    ret=['# 53종 회복 학습에서 훈련 표본의 가중치를 바꾼 대조', '',
         '이 부록은 기존 균등 배치의 800회 추가 학습에서 일반 F1이 떨어진 뒤 설계했다. 과거 9·11월에서만 개발 기준을 판정한 후 재사용한 XS 4·5월과 S 5월을 채점했다. 같은 53개 출력 중 가장 큰 값을 고르는 원판정과 기존 훈련 빈도 보정 규칙을 분리했다. 원판정이 Hangouts인 행은 각 모델 안에서 세 판정 모두 동일하다. 서로 다르게 학습한 모델 간에는 원 경보가 달라질 수 있다. [사전 명시한 설계](PLAN.md)','',
         '## 과거 개발 기준','',
         '| 구조 | 동일 구조의 기존 800회 KD보다 나은 조건 | 보관된 원 학생보다 나은 보호 조건 |',
         '|---|---|---|']
    for arch in ('rank','full'):
        g=gates['results'][arch]
        fmt=lambda b:'4개 셀 모두 통과' if b else '미달'
        ret.append(f"| {arch} | {fmt(g['match_800'])} | {fmt(g['protect_archived'])} |")
    ret+=['','각 기준은 시드 2개×개발월 2개의 원판정에서 각각 일반 F1 증가, 균등 F1 손실 0.3%p 이내를 요구한다. 어떤 시드·월에서 기준을 넘었는지는 [개발 원점수 차이](development_gate.json)에 있다. 시험월의 결과는 개발 판정을 바꾸지 않는다.','',
          '## 두 시드 평균 일반 / 서비스 균등 Macro-F1 (%)','',
          '| 평가 | 판정 | 결합 교사 | 보관 학생 | 압축 직후 | 압축+KD | 압축+가중 KD | 원 구조+KD | 원 구조+가중 KD | 압축+CE |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for pop,t in tags.items():
        for rule in e.RULES:
            vals=[f"{head(pop,a,rule,'natural'):.2f} / {head(pop,a,rule,'uniform'):.2f}" for a in
                  ['teacher','original','direct','rank_kd','rank_weighted','full_kd','full_weighted','rank_ce']]
            ret.append('| '+' | '.join([t,rule,*vals])+' |')
    ret+=['', 'strict에서는 학생에 0.10, 교사에 0.20을 적용한다. relaxed는 양쪽 모두 0.35다. 과거에 고정한 역할별 계수를 그대로 적용했으므로 엄밀한 동일 운영점의 교사−학생 격차는 raw 및 relaxed에서 읽을 수 있다.','',
          '## 가중치만 바꾼 800회 학습의 차이','',
          '같은 구조·같은 판정에서 가중 KD − 기존 KD, 각 시드 및 날짜단위 재표집 95% 구간. 단위는 %p다.','',
          '| 평가 | 구조 | 판정 | 일반 501 / 502 | 일반 평균 [95%] | 균등 평균 [95%] |','|---|---|---|---:|---:|---:|']
    selected={(r['population'],r['arch'],r['rule'],r['metric'],r['seed']):r for r in cells if r['contrast']=='weighting on matched 800 updates'}
    for pop,t in tags.items():
        for arch in ('rank','full'):
            for rule in e.RULES:
                def val(k,s):return selected[pop,arch,rule,k,s]
                def show(k):
                    r=val(k,'mean2');return f"{r['change']:+.2f} [{r['day_low']:+.2f}, {r['day_high']:+.2f}]"
                ret.append(f"| {t} | {arch} | {rule} | {val('natural',501)['change']:+.2f} / {val('natural',502)['change']:+.2f} | {show('natural')} | {show('uniform')} |")
    ret+=['','[모든 절대 점수와 Hangouts TP·FP](scores.csv) · [모든 53개 서비스](services.csv) · [날짜/시드별 학습·판정 교호작용과 교사격차](paired.csv) · [모델·표본·판정 검산](evaluation.json)']
    (e.HERE/'EVALUATION.md').write_text('\n'.join(ret)+'\n')


if __name__=='__main__':
    r=ev.read(e.HERE/'evaluation.json')
    assert ev.sha(e.HERE/'scores.csv')==r['outputs']['scores.csv']
    rows=list(csv.DictReader((e.HERE/'scores.csv').open()))
    cells=analyze(rows)
    markdown(rows,cells)
    ev.dump(e.HERE/'intervals_receipt.json',dict(script=ev.sha(ev.Path(__file__)),draws=prev.REPS,
          outputs={f:ev.sha(e.HERE/f) for f in ('scores.csv','services.csv','paired.csv','EVALUATION.md','evaluation.json','development_gate.json')}))
