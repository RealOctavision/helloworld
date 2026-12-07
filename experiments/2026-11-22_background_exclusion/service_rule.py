"""Select a service-only fallback on validation and freeze it before both evaluations."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

from measure import OLD, WIDE, HERE, RANKED, BACKGROUND, macro, score_matrix


def run(arm):
    folder={'old':OLD,'w815':WIDE,'w816':WIDE/'seeds/w816','w817':WIDE/'seeds/w817'}[arm]
    sys.path.insert(0,str(folder))
    from train import CACHE, SOURCE, Inputs, read, corrections
    from reference import mem_delta
    lock=json.loads((folder/'selected.json').read_text())
    choice=lock['choice']; ref=lock['base']
    fg=np.array([name not in BACKGROUND for name in lock['labels']])
    base_freq=(np.array(ref['predicted'])+ref['support'])/sum(ref['support'])

    def scores(part,rows):
        src=CACHE/part
        z=read(src,'z')[rows]
        if arm=='old':
            top=read(RANKED/part,'top')[rows]
            odds=read(RANKED/part,'odds')[rows]
            initial=top[:,0]
        else:
            raw=src if part=='blind' else SOURCE/('test' if part=='test' else 'selection')
            ids=rows if part=='blind' else read(src,'ix')[rows]
            d=Inputs(read(raw,'X'),read(raw,'s'),z,ids)
            top=d.top
            delta=choice['class_weight']*corrections(d)+choice['reference_weight']*mem_delta(d)
            odds=d.odds+delta
            u=(expit(odds)-np.array(ref['f1'])[top]/2)/base_freq[top]**choice['utility'] if choice['utility'] else odds
            order=np.argsort(-u,axis=1,kind='stable')
            top=np.take_along_axis(top,order,axis=1)
            odds=np.take_along_axis(odds,order,axis=1)
            initial=top[:,0]
        return initial,top,odds,np.take_along_axis(z,top,axis=1)

    # For a background winner, select among the incumbent shortlist's named
    # services. All options keep the prior answer if it already names a service.
    def fallback(top,odds,z,method,power):
        if method=='original':
            return top[np.arange(len(top)),fg[top].argmax(1)]
        evidence=odds if method=='expert' else z
        ranking=evidence-power*np.log(freq[top])
        return top[np.arange(len(top)),np.where(fg[top],ranking,-np.inf).argmax(1)]

    y=read(CACHE/'valid','y')
    valid_rows=np.flatnonzero(fg[y])
    truth=y[valid_rows]
    support=np.bincount(truth,minlength=len(fg))
    freq=(support+1)/(len(truth)+fg.sum())
    incumbent,top,odds,z=scores('valid',valid_rows)
    need=~fg[incumbent]
    rows=[]
    for method,power in [('original',0)]+[(m,p) for m in ('expert','base') for p in (0,.25,.5)]:
        pred=incumbent.copy()
        pred[need]=fallback(top[need],odds[need],z[need],method,power)
        val=macro(score_matrix(truth,pred,len(fg)),fg)
        rows.append(dict(method=method,power=power,macro_f1=val))
    selected=max(rows,key=lambda item:item['macro_f1'])
    results={'options':rows,'selection':selected,'validation_named_rows':len(truth)}
    for part in ('test','blind'):
        y=read(CACHE/part,'y')
        ids=np.flatnonzero(fg[y]); truth=y[ids]
        stored=read(folder,part+'_pred')[ids]
        pred=stored.copy()
        need=~fg[stored]
        original,top,odds,z=scores(part,ids[need])
        assert np.array_equal(original,stored[need])
        pred[need]=fallback(top,odds,z,selected['method'],selected['power'])
        cm=score_matrix(truth,pred,len(fg))
        comparison=json.loads((HERE/(arm+'.json')).read_text())[part]
        unchanged=stored.copy()
        unchanged[need]=fallback(top,odds,z,'original',0)
        assert abs(macro(score_matrix(truth,unchanged,len(fg)),fg)-comparison['foreground_rows_foreground_answers'])<1e-12
        assert fg[pred].all()
        results[part]=dict(macro_f1=macro(cm,fg),accuracy=float(np.mean(truth==pred)),rescued=int(np.sum(pred[need]==truth[need])))
    (HERE/(arm+'_rule.json')).write_text(json.dumps(results,indent=2)+'\n')
    print(arm,selected,results['test'],results['blind'],flush=True)

if __name__=='__main__':
    run(sys.argv[1])
