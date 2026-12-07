"""Paired predictions, service and Hangouts metrics for the standalone student."""
from collections import defaultdict
import csv
import numpy as np
import readout_standalone as io

api=io.imported('standalone_ng_date_ci', io.D/'secondary_month_refresh_only/CI.py')
ROWS = io.HERE/'predictions'
PAIRS = [('self','original'),('special','self'),('special','original'),('special','route'),
         ('teacher','original'),('teacher','special'),('route','original')]
ROLE = {'original':'원 학생','self':'자기 표적 A','special':'전문 표적 B','route':'원 학생 + 13종 호출','teacher':'53종 결합교사'}
NAMES = {'val202409':'9월 개발','val202411':'11월 개발','xs_202504':'4월 XS','xs_202505':'5월 XS','fresh_s_may':'5월 S'}
CODES=(36,40,25,31,48,26,27,35,50,32,37,43,28)
H=api.H
C=api.C

def intervals(ident,values):
    low, high=np.quantile(values[1:], [.025,.975],axis=0)
    return [dict(**ident,metric=metric,service=service,unit='per100k' if metric=='hang_fp_per_100k' else 'pp',
        delta=values[0,i],low=low[i],high=high[i],paired_draws=api.DRAWS)
        for i,(metric,service) in enumerate(api.FIELDS)]

def placement(y,w,z):
    parent=z['original'];route=z['route'];special=z['special']
    eligible=np.isin(parent,CODES);b_in=np.isin(special,CODES)
    schange=special!=parent;rchange=route!=parent
    assert np.all(~rchange | eligible) and np.all(~rchange | np.isin(route,CODES))
    copy=rchange & (special==route)
    unchanged=rchange & (special==parent)
    other=rchange & (special!=route) & (special!=parent)
    assert np.array_equal(copy | unchanged | other,rchange)
    masks={'eligible':eligible,'route_changed':rchange,'copied_route_change':copy,'kept_original_on_route_change':unchanged,
           'third_answer_on_route_change':other,'B_changed_any':schange,'B_changed_without_route_change':schange & ~rchange,
           'B_changes_among_never_routed':schange & ~eligible,'B_moved_in_to_out':eligible & ~b_in,
           'B_moved_out_to_in':~eligible & b_in,'B_moved_out_to_different_out':~eligible & ~b_in & schange,
           'B_corrected':schange &(y==special),'B_harmed':schange &(y==parent),
           'B_new_H_calls':(special==H)&(parent!=H),'B_removed_H_calls':(special!=H)&(parent==H)}
    return {**{k:int(m.sum()) for k,m in masks.items()},**{k+'_weighted':float(w[m].sum()) for k,m in masks.items()},
          'copied_route_change_pct':float(100*copy.sum()/rchange.sum()) if rchange.any() else None,
          'copied_route_change_pct_weight':float(100*w[copy].sum()/w[rchange].sum()) if rchange.any() else None}

def points(idt,y,q,w,values):
    packed=y*C+q
    cm=np.bincount(packed,weights=w,minlength=C*C).reshape(C,C)
    count=np.bincount(packed,minlength=C*C).reshape(C,C)
    diag=cm.diagonal();rows=cm.sum(1);cols=cm.sum(0);fp=cols[H]-diag[H]
    actual=api.columns(cm[None])[0]
    np.testing.assert_allclose(values[0],actual,rtol=0,atol=1e-7)
    summary=dict(**idt,n=len(y),mass=w.sum(),**{name:actual[k] for k,(name,_) in enumerate(api.FIELDS[:6])},
                 H_raw_support=count[H].sum(),H_raw_tp=count[H,H],H_raw_FP=count[:,H].sum()-count[H,H],
                 H_tp_weight=diag[H],H_FP_weight=fp,H_support_weight=rows[H],H_TP_per_100k=1e5*diag[H]/w.sum())
    byclass=[dict(**idt,service=name,actual_n=count[k].sum(),weighted_n=rows[k],predicted_n=count[:,k].sum(),
                  natural_F1=actual[6+k],uniform_F1=actual[6+C+k],
                  natural_precision=100*diag[k]/cols[k] if cols[k] else 0.,
                  recall=100*diag[k]/rows[k] if rows[k] else 0.,
                  H_calls_from_true_service_n=count[k,H],H_calls_from_true_service_weight=cm[k,H])
             for k,name in enumerate(api.CLASSES)]
    return summary,byclass

def analyze():
    data,svc,delta,compare,files=[],[],[],[],{}
    # Both seeds repeat the same held-out flows, each panel has its own dates.
    for j,pop in enumerate((*io.DEV,*io.TEST)):
        paired=defaultdict(list)
        file=io.DATA/f'{pop}.npz'
        source=io.sha(file)
        with np.load(file) as raw:
            ids=raw['id'];y=raw['y'].astype('i8');w=raw['weight'];days,di=np.unique(raw['day'],return_inverse=True)
        nd=len(days); rng=np.random.default_rng(20261107053+j)
        draws=np.vstack((np.ones(nd),rng.multinomial(nd,np.full(nd,1/nd),size=api.DRAWS)))
        for seed in io.SEEDS:
            f=ROWS/f'{pop}_{seed}.npz'
            record=io.read(io.HERE/f'seed_{seed}.json')
            with np.load(f) as z:
                np.testing.assert_array_equal(z['id'],ids);np.testing.assert_array_equal(z['self'],z['original'])
                assert str(z['plan_sha'])==io.sha(io.HERE/'PLAN.md') and str(z['fit_sha'])==io.sha(io.HERE/f'seed_{seed}.json')
                assert str(z['data_sha'])==source
                regpath=io.STUDY/('bindings_dev.json' if pop in io.DEV else 'bindings_test.json')
                ref=io.read(regpath)['panels'][f'{pop}_{seed}']
                assert str(z['reference_binding_sha'])==io.sha(regpath)
                assert str(z['row_reference_sha'])==ref['output'] and source==ref['source']
                weight_sha={a:str(z[a+'_model']) for a in ('self','special')}
                assert all(weight_sha[a]==record['arms'][a]['final'] for a in weight_sha)
                if pop in io.TEST:assert str(z['dev_gate_sha'])==io.sha(io.HERE/'development_gate.json')
                s={}
                for arm in io.ARMS:
                    pred=z[arm]
                    s[arm]=s['original'] if arm=='self' else api.scored(di,draws,y,pred,w)
                    ident=dict(population=pop,seed=seed,arm=arm)
                    si,rs=points(ident,y,pred,w,s[arm])
                    data.append(si);svc.extend(rs)
                compare.append(dict(population=pop,seed=seed,**placement(y,w,z)))
                for a,b in PAIRS:
                    d=s[a]-s[b];paired[a,b].append(d)
                    delta.extend(intervals(dict(population=pop,seed=seed,contrast=a+'-'+b),d))
            files[f.name]=dict(prediction=io.sha(f),source=source,archived_output=ref['output'],
                               bindings=io.sha(regpath),fit=io.sha(io.HERE/f'seed_{seed}.json'),
                               state=weight_sha,all_ids=len(ids),self_mismatches=0)
        for (a,b),effects in paired.items():
            delta.extend(intervals(dict(population=pop,seed='mean2',contrast=a+'-'+b),np.mean(effects,axis=0)))
        print('scored',pop,nd,'dates',flush=True)
    io.write('scores.csv',data);io.write('services.csv',svc);io.write('paired_intervals.csv',delta)
    io.write('imitation_rows.csv',compare)
    return data,svc,delta,compare,files

def report(data,svc,delta,ops):
    idx={(r['population'],r['seed'],r['arm']):r for r in data}
    ci={(r['population'],r['seed'],r['contrast'],r['metric'],r['service']):r for r in delta}
    def mean(rows,k):return np.mean([r[k] for r in rows])
    def cell(r):return f"{r['delta']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]"
    lines=['# 13종 전문가의 판단을 53종 학생 한 개에 옮긴 결과','',
        '원 53종 학생의 판정과 실제 13종 전문가 호출 시스템을 같은 흐름에서 비교했다. A와 B는 같은 32,768개 과거 입력에 추가 서비스 정답 없이 적합한 단독 학생이다. A의 표적은 원 학생 자신의 분포, B의 표적은 비구글 13종에서만 전문가와 섞은 분포였다. A와 원 학생은 모든 평가 행에서 판정이 같았다. [학습 조건 및 판정 기준](PLAN.md)','',
        '### 개발 판단','',
        '| 개발월 | 시드 | B−원 자연 (%p) | B−원 균등 (%p) | B−원 H재현 (%p) | 기준 충족 |',
        '|---|---:|---:|---:|---:|---|']
    gates=io.read(io.HERE/'development_gate.json')
    for r in gates['cells']:
        if r['contrast']=='special-original':
            lines.append(f"| {NAMES[r['pop']]} | {r['seed']} | {r['natural_pp']:+.3f} | {r['uniform_pp']:+.3f} | {r['H_recall_pp']:+.3f} | {'예' if r['passed'] else '아니요'} |")
    lines+=['','두 대조 B−원 및 B−A 모두 0/4개 개발 셀이 세 조건을 동시에 충족했다. 기존 단독 학생을 유지한다. 아래 결과는 미리 지정해 둔 역사 패널의 후향 비교다.','',
            '| 평가 | 모델 | 자연 F1 (%) | 균등 F1 (%) | 정확도 (%) | H 정밀 (%) | H 재현 (%) | H 오탐/10만 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for pop in NAMES:
        for arm in ('original','special','route','teacher'):
            pair=[idx[pop,sd,arm] for sd in io.SEEDS]
            values=[f'{mean(pair,k):.3f}' for k,_ in api.FIELDS[:6]]
            lines.append('| '+' | '.join([NAMES[pop],ROLE[arm],*values])+' |')
    lines+=['','전체 점수는 시드 501·502 평균이다. H는 google-hangouts이며, 오탐/10만은 평가 흐름 10만 건당 오탐이다. 13종 실제 호출은 원 학생의 원판정이 해당 13종일 때에만 다른 모델을 호출하는 비교다. 53종 결합교사는 적합 표적으로 사용한 13종 전문가와 다른 모델이다.','',
            '| 평가 | B−원 자연 501 / 502 (%p) | B−원 자연 [날짜 95%] | B−원 균등 [날짜 95%] | B−실제 호출 자연 [날짜 95%] | 교사−원 → 교사−B 자연 (%p) |',
            '|---|---:|---:|---:|---:|---:|']
    for pop in NAMES:
        def get(con,m='natural',sd='mean2'):return ci[pop,sd,con,m,'all']
        ns=[get('special-original',sd=s)['delta'] for s in io.SEEDS]
        gaps=[get(con)['delta'] for con in ('teacher-original','teacher-special')]
        lines.append(f"| {NAMES[pop]} | {ns[0]:+.3f} / {ns[1]:+.3f} | {cell(get('special-original'))} | {cell(get('special-original','uniform'))} | {cell(get('special-route'))} | {gaps[0]:.3f} → {gaps[1]:.3f} |")
    lines+=['','### 실제 호출을 흉내 낸 판정과 호출 밖에서 바뀐 판정','',
            '| 평가 | 시드 | 실제 호출이 바꾼 행 | B도 같은 새 판정 | B가 원판정 유지 | B가 제3의 판정 | 원래 호출 대상 밖에서 B가 바꾼 행 | B의 H TP / FP |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in ops:
        pop,sd=row['population'],row['seed'];b=idx[pop,sd,'special']
        lines.append('| '+' | '.join(map(str,[NAMES[pop],sd,row['route_changed'],row['copied_route_change'],
            row['kept_original_on_route_change'],row['third_answer_on_route_change'],row['B_changes_among_never_routed'],
            f"{b['H_raw_tp']} / {b['H_raw_FP']}"]))+' |')
    lines+=['','표 안의 건수는 실제 관측 흐름 수다. 같은 두 시드가 공유하는 평가 흐름은 독립 표본 두 개로 합치지 않는다. B에서 H를 사후 보존하는 규칙은 없었다. 원 경보가 켜지거나 꺼진 수, 운영 빈도 가중 모방률, 13종 경계를 넘은 두 방향은 [행 단위 집계](imitation_rows.csv)에 있다.','',
        '구간은 같은 월 내 UTC 날짜를 1,000회 짝으로 복원추출했다. 시드 평균에도 같은 날짜를 함께 사용했다. 이미 프로젝트가 확인한 시기·53개 범주에서의 변동을 나타낸다. 다른 기관·미래 월·새 모델 시드에 대한 독립 입증으로 사용할 수 없다. 개별 서비스의 구간은 53개 다중비교 보정을 적용하지 않은 기술통계다. [서비스별 점수](services.csv) · [전체·53개 클래스별 날짜 구간](paired_intervals.csv) · [원 점수·H TP·FP·가중 분모](scores.csv)']
    (io.HERE/'EVALUATION.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    rows,ss,dd,oo,ff=analyze()
    report(rows,ss,dd,oo)
    files=['scores.csv','services.csv','paired_intervals.csv','imitation_rows.csv','development_gate.json',
           'EVALUATION.md','score_standalone.py','readout_standalone.py']
    io.dump(io.HERE/'evaluation.json',dict(plan=io.sha(io.HERE/'PLAN.md'),sources=ff,
        score_rows=len(rows),service_rows=len(ss),paired_rows=len(dd),panels=list(NAMES),metric_scale='percent, differences pp except FP/100k',
        date_seed_base=20261107053,bootstrap=1000,files={f:io.sha(io.HERE/f) for f in files}))
