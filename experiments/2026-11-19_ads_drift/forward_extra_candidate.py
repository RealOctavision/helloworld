"""Offer an unseen top-four candidate only when preceding server votes support it."""
from itertools import product
import json
import numpy as np
from history_forward import NOW, MONTHS, SEEDS, actual_month, get
from server_history import ORIGIN, numeric, count_group, smooth, logratio
from shared import dump, measure

def run(seed):
    cfg=json.loads((NOW/(seed+'_utc_lock.json')).read_text())['methods']['host']
    src=[];report={}
    for mo in MONTHS:
        q=get(seed,mo);pool=q['pool'];src.append({k:q[k][pool] for k in ('end','pred','host','group')})
        if mo<'202502':continue
        inside=actual_month(q['start'],mo);take=(~pool)&inside
        top=q['top'][inside[~pool]];z=q['scores'][inside[~pool]];y=q['y'][take];row=np.arange(len(y))
        h={k:np.concatenate([x[k] for x in src]) for k in src[0]}
        times=np.ceil(h['end']+3600).astype('i8')-ORIGIN
        query=np.floor(q['start'][take]).astype('i8')-ORIGIN
        pred=h['pred'].astype('i8');win=cfg['window'];a=cfg['alpha']
        host=numeric(h['host'],q['host'][take]);group=numeric(h['group'],q['group'][take])
        prior=np.bincount(np.concatenate([x['pred'] for x in src[:2]]),minlength=53)+1.
        prior=(prior/prior.sum())[top]
        world=count_group(np.zeros(len(times),'i8'),np.zeros(len(query),'i8'),times,query,pred,top,win)
        glob=smooth(world,prior,100)
        sub=smooth(count_group(*group,times,query,pred,top,win),glob,a)
        full=count_group(*host,times,query,pred,np.broadcast_to(np.arange(53),(len(row),53)),win)
        prev=smooth((full[0],np.take_along_axis(full[1],top,axis=1)),sub,a)
        scores=z+cfg['weight']*(.25*logratio(glob,prior)+logratio(prev,glob))
        base=top[row,scores.argmax(1)];v=measure(y,base)
        if mo=='202502':assert abs(v['accuracy']-cfg['accuracy'])<1.e-9
        else:
            with np.load(NOW/(seed+'_'+mo+'_utc_adapt.npz')) as gold:assert np.array_equal(gold['host'],base)
        extra=full[1].argmax(1);outside=(extra[:,None]!=top).all(1)
        weight=full[1][row,extra]/np.maximum(full[0][:,0],1)
        options=[(0,0.)]+list(product([2,5,12],[.5,.75,.9,.98])) if mo=='202502' else [chosen]
        trial=[]
        for n,s in options:
            use=outside&(n>0)&(full[0][:,0]>=n)&(weight>=s)
            p=np.where(use,extra,base);m=measure(y,p)
            trial.append(dict(minimum_count=n,minimum_share=s,accuracy=m['accuracy'],f1=m['macro_f1'],changes=int(use.sum()),fixed=int(np.sum(use&(p==y))),broken=int(np.sum(use&(base==y)))))
        if mo=='202502':
            best=max((m for m in trial if m['f1']>=v['macro_f1']),key=lambda m:(m['accuracy'],m['f1']));chosen=(best['minimum_count'],best['minimum_share'])
        else:best=trial[0]
        report[mo]=dict(rows=len(row),parent_accuracy=v['accuracy'],parent_f1=v['macro_f1'],selected=best)
    return report

if __name__=='__main__':
    dump(NOW/'extra_candidate.json',{seed:run(seed) for seed in SEEDS})
