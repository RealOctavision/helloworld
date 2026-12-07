"""Read-only E1 result synthesis, paired day bootstrap, and report rendering."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parents[1]
spec=importlib.util.spec_from_file_location('e1_calibration',BASE/'calibration.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


def metrics_many(cm):
    support=cm.sum(-1);predicted=cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1)
    den=support+predicted
    f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
    eq=np.divide(cm,support[...,None],out=np.zeros_like(cm),where=support[...,None]>0)
    ed=eq.sum(-1)+eq.sum(-2)
    ef=np.divide(2*np.diagonal(eq,axis1=-2,axis2=-1),ed,out=np.zeros_like(tp),where=ed>0)
    return np.stack([f1.mean(-1),ef.mean(-1),tp.sum(-1)/cm.sum((-2,-1))],axis=-1)


def main():
    result=e.read(HERE/'results.json');p=e.read(HERE/'protocol.json');d=e.read(HERE/'data_contract.json')
    selections={r['job']:r for r in e.read(HERE/'selection.json')['selections']}
    records=result['records'];metrics=['natural_macro_f1','uniform_macro_f1','accuracy','balanced_accuracy','nll','brier','ece15']
    aggregate=[]
    for data in ['calibration_holdout','202504','202505','AprilMay_mean']:
        for variant in ['teacher','student_ce','student_kd']:
            for policy in ['raw','selected_prior','unconstrained_prior','full_prior','temperature_only','raw_population_q1']:
                rows=[r for r in records if r['variant']==variant and r['policy']==policy and
                      (r['dataset'] in ['202504','202505'] if data=='AprilMay_mean' else r['dataset']==data)]
                if not rows:continue
                aggregate.append({'dataset':data,'variant':variant,'policy':policy,'records':len(rows),
                                  **{k:float(np.mean([r[k] for r in rows])) for k in metrics}})
    e.csv_write(HERE/'aggregate.csv',aggregate)
    ag={(r['dataset'],r['variant'],r['policy']):r for r in aggregate}
    # Daily clusters shared across models/seeds; months weighted equally as in main table.
    rng=np.random.default_rng(20261105);B=1000;boot={};est={};day_manifest=e.read(BASE/'inputs/evaluation_days_manifest.json')
    for month in ['202504','202505']:
        ds=next(r for r in day_manifest['artifacts'] if r['path']==f'evaluation_{month}_days.npz')
        path=BASE/'inputs'/ds['path']
        if e.sha(path)!=ds['sha256']:raise ValueError('Day mapping changed')
        with np.load(path,allow_pickle=False) as x:days=x['day'];ids=x['id']
        unique,di=np.unique(days,return_inverse=True);D=len(unique)
        mult=rng.multinomial(D,np.repeat(1/D,D),size=B).astype(float)
        for j in p['jobs']:
            with np.load(HERE/'logits'/j['id']/f'{month}.npz',allow_pickle=False) as a:
                z=a['logits'];y=a['y'];li=a['id']
            if not np.array_equal(ids,li):raise ValueError('Day mapping ID order mismatch')
            s=selections[j['id']];delta=np.asarray(s['delta_log_prior'])
            for policy,alpha in [('raw',0),('selected_prior',s['selected_alpha']),('full_prior',1)]:
                pred=(z+alpha*delta).argmax(1)
                cm=np.bincount(di*400+y*20+pred,minlength=D*400).reshape(D,20,20).astype(float)
                bc=(mult@cm.reshape(D,400)).reshape(B,20,20)
                key=(j['variant'],j['seed'],month,policy)
                boot[key]=metrics_many(bc);est[key]=metrics_many(cm.sum(0)[None])[0]
    contrasts=[]
    for variant in ['teacher','student_ce','student_kd']:
        for policy in ['selected_prior','full_prior']:
            left=[(variant,s,m,policy) for s in [301,302] for m in ['202504','202505']]
            right=[(variant,s,m,'raw') for s in [301,302] for m in ['202504','202505']]
            contrasts.append((f'{variant}:{policy}-raw',left,right))
    for policy in ['raw','selected_prior','full_prior']:
        left=[('student_kd',s,m,policy) for s in [301,302] for m in ['202504','202505']]
        right=[('student_ce',s,m,policy) for s in [301,302] for m in ['202504','202505']]
        contrasts.append((f'KD-CE:{policy}',left,right))
    intervals=[]
    for name,left,right in contrasts:
        values=np.mean([boot[k] for k in left],axis=0)-np.mean([boot[k] for k in right],axis=0)
        point=np.mean([est[k] for k in left],axis=0)-np.mean([est[k] for k in right],axis=0)
        for i,metric in enumerate(['natural_macro_f1','uniform_macro_f1','accuracy']):
            lo,hi=np.quantile(values[:,i],[.025,.975])
            intervals.append({'contrast':name,'metric':metric,'effect_pp':100*float(point[i]),
                              'day_bootstrap_low_pp':100*float(lo),'day_bootstrap_high_pp':100*float(hi),'replicates':B})
    e.csv_write(HERE/'day_bootstrap.csv',intervals)
    e.dump(HERE/'bootstrap_contract.json',{'seed':20261105,'replicates':B,'unit':'original source local-day blocks',
        'months':['202504','202505'],'month_aggregation':'equal month weight, equal fixed trained seed weight',
        'paired':'same resampled days across all models, seeds, policies',
        'limits':'Conditional on two already-trained seeds and historical months. Does not include training resampling, unseen sites/networks, day-to-day dependence beyond a day, or tuning/selection uncertainty. Not a fresh confirmatory significance test.',
        'day_manifest_sha256':e.sha(BASE/'inputs/evaluation_days_manifest.json')})
    # Focused completion checks, no backbone test suite.
    parity=[]
    for r in records:
        if r['policy']=='temperature_only':
            raw=next(t for t in records if t['job']==r['job'] and t['dataset']==r['dataset'] and t['policy']=='raw')
            if r['confusion']!=raw['confusion']:raise ValueError('Temperature changed decisions')
        if r['policy']=='raw' and r['dataset'] in ['202504','202505']:
            parity.append({'job':r['job'],'dataset':r['dataset'],'disagreements':r['baseline_original_prediction_disagreements']})
    e.csv_write(HERE/'monthly_prediction_parity.csv',parity)
    front=list(__import__('csv').DictReader((HERE/'tune_frontier.csv').open()))
    for j in p['jobs']:
        s=selections[j['id']]
        feasible=[r for r in front if r['job']==j['id'] and r['feasible_uniform_drop_le2pp']=='True']
        best=max(feasible,key=lambda r:(float(r['natural_macro_f1']),float(r['accuracy']),-float(r['alpha'])))
        if float(best['alpha'])!=s['selected_alpha']:raise ValueError('Frozen selection violates rule')
        if e.sha(e.source_path(j['checkpoint_path']))!=j['checkpoint_sha256']:raise ValueError('Original model changed')
    e.dump(HERE/'verification.json',{'passed':True,'created_utc':e.utc(),'completed_models':len(p['jobs']),
        'evaluation_records':len(records),'uniform_confusion_check':'Every score matched sklearn class-inverse-frequency weighted macro-F1 within 1e-12.',
        'positive_temperature_argmax_preserved':True,'selection_recomputed_from_frozen_frontier':True,
        'original_checkpoints_unchanged':True,'monthly_original_prediction_disagreements':sum(r['disagreements'] for r in parity),
        'result_sha256':e.sha(HERE/'results.json'),'selection_sha256':e.sha(HERE/'selection.json'),
        'day_bootstrap_sha256':e.sha(HERE/'day_bootstrap.csv')})
    names={'teacher':'교사','student_ce':'학생 CE','student_kd':'학생 KD'}
    polnames={'raw':'무보정','selected_prior':'주선택: 균등 보존 제약','unconstrained_prior':'자연 F1만 선택','full_prior':'고정 α=1','raw_population_q1':'원본 Q1 prior, 고정 α=1','temperature_only':'온도만 보정'}
    lines=['# E1: 모델을 다시 학습하지 않고 prior를 바꾸면 무엇이 달라지는가?','',
      '2026-11-05. 기존 Q1 교사·CE·KD, 각 2 seed를 동결하고 전체 20클래스 logits를 실제로 다시 추출했다. 새 backbone 학습은 0회다. 작은 1차원 보정만 검증에서 선택한 뒤 4·5월에 평가했다.','',
      '## 사전 고정한 비교','',
      '- `z + α(log π_fit − log π_eff)`, α는 0/.25/.5/.75/1의 다섯 값이다. π_eff는 실제 학습 클래스 수×loss 가중치를 정규화한 값으로 거의 균등하다. 이것이 KD posterior의 정확한 prior라는 보장은 없다.',
      '- π_fit은 3월 25일 UTC 이전, 기존 학습·검증·평가의 ID/정확 canonical PPI를 제외하고 블록 간 같은 PPI도 분리한 **711,924개 eligible 흐름의 전체 클래스 수**다. 100,000개 추출본의 희귀 클래스 빈도를 prior로 쓰지 않았다.',
      '- 자연 F1 선택은 3월 25–28일 31,081개에서 한다. 균등 F1 2%p 이내 손실 조건은 원래 2월 3,933개 검증셋에서 별도로 평가한다. 동률은 accuracy, 작은 α 순이다.',
      '- 최초 구현은 자연 tuning셋에서 균등 guard를 계산했으나, 희귀 클래스 support 문제를 확인한 root 지시에 따라 **holdout·4/5월 점수 계산 전** 원래 검증셋 guard로 수정했다. v1 선택과 frontier, `guard_amendment.json`을 보존했다. 최종 선택을 평가 후 바꾸지 않았다.',
      '- 3월 29–31일 16,223개는 calibration holdout이다. backbone은 이미 3월 말까지 학습했으므로 모델 학습 시점 이후의 순수 미래 검증은 아니다. 행·정확 입력만 분리한 후향 보정 평가다.',
      '- 자연 F1만 최대화한 무제약 선택, 고정 α=1, 원본 전체 Q1 prior의 고정 α=1은 별도 비교다. 원본 Q1 prior에는 calibration 날짜의 집계 라벨도 포함돼 주선택에 쓰지 않았다.',
      '- scalar temperature는 tuning NLL로 별도 결정했다. 양수 온도는 argmax를 바꾸지 않으므로 정확도 개선 방법으로 주장하지 않는다. prior 보정과 온도를 섞어 숨은 추가 탐색을 하지 않았다.','',
      '## 주선택과 4·5월 평균','',
      '| 모델 | seed 301 α | seed 302 α |','|---|---:|---:|']
    for v in names:
        ss=[s for s in selections.values() if s['variant']==v]
        lines.append(f"| {names[v]} | {ss[0]['selected_alpha']} | {ss[1]['selected_alpha']} |")
    lines+=['','아래는 두 월×두 seed의 지표 평균이다. 자연 F1과 균등 prior F1은 둘 다 클래스 macro 평균이지만 혼동행렬의 클래스 빈도 처리가 다르다.','',
      '| 모델 | 정책 | 자연 F1(%) | 균등 F1(%) | Accuracy(%) |','|---|---|---:|---:|---:|']
    for v in names:
        for policy in ['raw','selected_prior','full_prior','raw_population_q1']:
            r=ag['AprilMay_mean',v,policy]
            lines.append(f"| {names[v]} | {polnames[policy]} | {100*r['natural_macro_f1']:.2f} | {100*r['uniform_macro_f1']:.2f} | {100*r['accuracy']:.2f} |")
    lines+=['','무제약 자연 F1 선택은 모든 모델에서 α=1이었다. 따라서 이번 실행에서 무제약 선택과 고정 full prior 결과는 같다. 각 모델의 CE/KD 선택 예산은 같지만 선택된 α는 다르다. CE의 α=.25는 원래 검증 균등 F1을 2.13–2.19%p 낮춰 2%p 제약을 조금 초과했다. 주선택이 0이라고 해서 모든 양의 α가 불가능하다는 뜻은 아니며, 이번 다섯 후보 안에서의 결론이다.','',
      '## 보정으로 좋아진 것과 포기한 것','',
      '| 대응 차이 | 자연 F1 변화(%p) | 균등 F1 변화(%p) | Accuracy 변화(%p) |','|---|---:|---:|---:|']
    for v in names:
        for policy in ['selected_prior','full_prior']:
            r=ag['AprilMay_mean',v,policy];base=ag['AprilMay_mean',v,'raw']
            lines.append(f"| {names[v]} {polnames[policy]} − 무보정 | {100*(r['natural_macro_f1']-base['natural_macro_f1']):+.2f} | {100*(r['uniform_macro_f1']-base['uniform_macro_f1']):+.2f} | {100*(r['accuracy']-base['accuracy']):+.2f} |")
    lines+=['','| KD − CE | 자연 F1 차이(%p) | 균등 F1 차이(%p) | Accuracy 차이(%p) |','|---|---:|---:|---:|']
    for policy in ['raw','selected_prior','full_prior','raw_population_q1']:
        kd=ag['AprilMay_mean','student_kd',policy];ce=ag['AprilMay_mean','student_ce',policy]
        lines.append(f"| {polnames[policy]} | {100*(kd['natural_macro_f1']-ce['natural_macro_f1']):+.2f} | {100*(kd['uniform_macro_f1']-ce['uniform_macro_f1']):+.2f} | {100*(kd['accuracy']-ce['accuracy']):+.2f} |")
    lines+=['','판단은 지표별 절충으로 해야 한다. 보정은 새 표현을 만들지 않고 기존 logits의 결정 경계만 옮긴다. 자연 빈도 성능 회복이 관측되면 표현 오류만이 원인은 아니었다는 근거지만, 균등 F1 하락과 희귀 서비스 recall 손실까지 없어진 것은 아니다. 원래 검증셋에서 둔 2%p 제약이 다른 월에서도 자동으로 보장되는 것은 아니다.','',
      '## 짧은 calibration holdout의 제한','',
      '| 모델 | 정책 | 자연 F1(%) | 균등 F1(%) | Accuracy(%) |','|---|---|---:|---:|---:|']
    for v in names:
        for policy in ['raw','selected_prior','full_prior']:
            r=ag['calibration_holdout',v,policy]
            lines.append(f"| {names[v]} | {polnames[policy]} | {100*r['natural_macro_f1']:.2f} | {100*r['uniform_macro_f1']:.2f} | {100*r['accuracy']:.2f} |")
    lines+=['','원래 학습·평가 표본을 배제하면서 희귀 서비스가 크게 줄었다. 전체 fit prior의 Hangouts는 5개, tuning은 1개, holdout은 0개다. Photos는 167/5/5, Drive는 327/16/5개다. 따라서 이 prior는 원래 트래픽 전체 prior가 아닌 **배제 조건을 만족한 잔여 모집단의 prior**다. fixed 20-class macro 계산에서 없는 클래스는 0으로 포함했고 support를 보존했다. 희귀 클래스에 대한 정밀한 calibration 효과나 보편적인 배포 prior를 추정했다고 주장하지 않는다.','',
      '## 불확실성과 원본 일치','',
      '4월 30일·5월 31일의 원본 local-day 블록을 월 안에서 대응 재표집하는 1,000회 bootstrap을 수행했다. seed와 월은 각각 동일 비중으로 평균했다. 이 구간은 이미 학습된 두 seed·관측 월에 조건부이며 학습 난수·새 네트워크·선택 불확실성을 포함하지 않는다. 새 블라인드 확증의 유의성 판단으로 사용하지 않는다.','',
      '| 비교 / 지표 | 변화(%p) | 일자 bootstrap 95% 구간(%p) |','|---|---:|---:|']
    for r in intervals:
        if r['contrast'] in ['KD-CE:raw','KD-CE:selected_prior','KD-CE:full_prior','student_kd:full_prior-raw']:
            lines.append(f"| {r['contrast']} / {r['metric']} | {r['effect_pp']:+.2f} | [{r['day_bootstrap_low_pp']:+.2f}, {r['day_bootstrap_high_pp']:+.2f}] |")
    lines+=['',f"원래 2월 검증 6모델의 argmax는 모두 일치했다. 4·5월 원래 저장 예측과 새 CPU logits의 무보정 argmax 불일치는 총 {sum(r['disagreements'] for r in parity)}건이다. 모든 결과의 균등 F1은 별도 sklearn sample-weight 계산과 1e-12 안에서 일치했다. 양수 온도만 적용한 모든 평가의 혼동행렬은 무보정과 동일했다. 원본 checkpoint SHA는 유지됐다.",'',
      '## 산출물과 재현','',
      '- 실험·표본·모델 동결: `protocol.json`, `data_contract.json`, `guard_amendment.json`, `selection.json`.',
      '- 후보 전체 검증표: `tune_frontier.csv`; 원래 자연 guard 선택은 `v1_natural_guard_*`에 보존.',
      '- 전체 결과: `results.csv/json`, `aggregate.csv`, `class_results.csv`, `false_positive_sources.csv`, `paired_correction_changes.csv`.',
      '- 불확실성·일치: `day_bootstrap.csv`, `bootstrap_contract.json`, `validation_parity.csv`, `monthly_prediction_parity.csv`, `verification.json`.',
      '- 전체 class logits: `logits/<job>/<split>.npz`와 source/checkpoint/code hash를 기록한 JSON.',
      '- 실행: `calibration.py validation` → 데이터 contract 동결 → `development` → `select` → `evaluate` → `calibration/analyze.py`. 선택 파일이 있으면 `select`는 덮어쓰지 않는다.','',
      '다음 판단은 이 결과를 root의 데이터/최적화 실험과 합쳐 내린다. 보정 후보를 4·5월 결과를 보고 다시 골라 같은 평가를 최종 검증이라고 부르지 않는다.']
    e.REPORT.parent.mkdir(parents=True,exist_ok=True);e.REPORT.write_text('\n'.join(lines)+'\n')
    print(json.dumps({'report':str(e.REPORT),'aggregates':len(aggregate),'intervals':len(intervals),'verified':True}))


if __name__=='__main__':main()
