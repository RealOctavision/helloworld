"""Paired evaluation on the natural-frequency 53-label benchmarks."""
import csv
import json
from pathlib import Path

import numpy as np

from train import CACHE, SOURCE, HERE, LABELS, EXPERIMENTS, metric, read


def main():
    rng=np.random.default_rng(211195)
    rows=[]
    stats={}
    for part in ('blind','test'):
        cache=CACHE/part
        y=read(cache,'y')
        p=read(HERE,part+'_pred')
        z=read(cache,'z')
        baseline=np.empty(len(y),'u1')
        oracle=np.empty_like(baseline)
        for lo in range(0,len(y),32000):
            sl=slice(lo,lo+32000)
            top=np.argsort(-z[sl],axis=1,kind='stable')[:,:6]
            baseline[sl]=top[:,0]
            oracle[sl]=np.where((top==y[sl,None]).any(1),y[sl],top[:,0])
        archived_mismatches=0
        if part=='test':
            original=read(EXPERIMENTS/'2026-11-18_report_followup/remote/fresh_results','always')
            archived_mismatches=int((baseline!=original).sum())
        before,after=metric(y,baseline),metric(y,p)
        result=json.loads((HERE/(part+'.json')).read_text())
        assert np.isclose(before['macro_f1'],result['before']['macro_f1'])
        assert np.isclose(after['macro_f1'],result['after']['macro_f1'])
        days=read(cache if part=='blind' else SOURCE/'test','day')
        daycode=np.unique(days,return_inverse=True)[1]
        nd=daycode.max()+1
        def daystats(pred):
            n=lambda key:np.bincount(key,minlength=nd*53).reshape(nd,53)
            ok=pred==y
            # Only TP and the F1 denominator are needed in each paired sample.
            return n(53*daycode[ok]+y[ok]), n(53*daycode+y)+n(53*daycode+pred)
        tp0,den0=daystats(baseline)
        tp1,den1=daystats(p)
        counts=rng.multinomial(nd,np.full(nd,1/nd),size=1000)
        score=lambda tp,den:np.divide(2*(counts@tp),np.maximum(1,counts@den)).mean(1)
        gain=100*(score(tp1,den1)-score(tp0,den0))
        diff=np.array(after['f1'])-before['f1']
        stats[part]=dict(days=int(nd), archived_decision_mismatches=archived_mismatches,delta_pp=100*(after['macro_f1']-before['macro_f1']),
                         interval_pp=np.quantile(gain,[.025,.975]).tolist(),
                         improved=int((diff>0).sum()),declined=int((diff<0).sum()),
                         unchanged=int((diff==0).sum()), top6_oracle_macro_f1=metric(y,oracle)['macro_f1'])
        for j,label in enumerate(LABELS):
            rows.append(dict(cohort=part,service=label,rows=after['support'][j],
                             base_f1=before['f1'][j],model_f1=after['f1'][j],delta_pp=100*diff[j]))
    with (HERE/'services.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (HERE/'paired.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    main()
