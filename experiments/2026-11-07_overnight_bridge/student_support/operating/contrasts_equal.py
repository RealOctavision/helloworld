"""Cross the data and loss at both operating points while preserving sample/day pairings."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;D=HERE.parents[1];sys.path.insert(0,str(D/'review'))
import populations as ds
from study_queue import wait_for
from contrasts import internal
ARMS=('original_CE','original_KD','expanded_CE','expanded_KD')
CONTRASTS={'more support under CE':(-1,0,1,0),'more support under KD':(0,-1,0,1),'KD in original bank':(-1,1,0,0),
           'KD in expanded bank':(0,0,-1,1),'support by KD interaction':(1,-1,-1,1)}
def main(pop,tag):
    held=pop=='S_April'
    wait_for(ds.HERE/'holdout/mixed20/S_April/scores.csv' if held else HERE/f'{pop}_scores.csv')
    if held:d=ds.load(pop,'mixed20')
    else:
        with np.load(D/f'errors/signals/{tag}.npz') as z:d=dict(id=z['id'],y=z['y'],weight=z['weight'],cluster=z['day'])
    ix=d['y'].astype('i8');days,g=np.unique(d['cluster'],return_inverse=True);k=len(days)
    mult=np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.full(k,1/k),1000)]
    val={};rows=[]
    for s in (301,302):
        file=ds.HERE/f'holdout/mixed20/S_April/support_s{s}.npz' if held else HERE.parent/f'{pop}_s{s}.npz'
        with np.load(file) as z:
            np.testing.assert_array_equal(d['id'],z['id']);vals={v:z[v] for v in z.files if v not in ('id','freeze','lock')}
        if not held:
            with np.load(HERE/f'{pop}_s{s}.npz') as z:
                np.testing.assert_array_equal(d['id'],z['id'])
                for a in ARMS[:-1]:vals[a+'__natural']=z[a+'__natural']
        for rule in ('raw','natural_decision'):
            for arm in ARMS:
                p=vals[arm+('' if rule=='raw' else '__natural')].astype('i8')
                cm=np.bincount(g*400+ix*20+p,weights=d['weight'],minlength=k*400).reshape(k,400)
                val[s,rule,arm]=internal((mult@cm).reshape(-1,20,20),None)
    for r in ('raw','natural_decision'):
        for lab,coef in CONTRASTS.items():
            for met in ('natural','uniform','accuracy'):
                z=[100*sum(c*val[s,r,arm][met] for c,arm in zip(coef,ARMS)) for s in (301,302)]
                for name,arr in [(301,z[0]),(302,z[1]),('mean2',(z[0]+z[1])/2)]:
                    lo,hi=np.nanquantile(arr[1:],[.025,.975]);rows.append(dict(population=pop,rule=r,effect=lab,metric=met,seed=name,
                        delta_pp=arr[0],lo_day=lo,hi_day=hi))
    ds.csvout(HERE/f'{pop}_effects.csv',rows)
if __name__=='__main__':
    for p,t in [('S_May','may_S'),('202504_reference','202504'),('202505_reference','202505'),('S_April','S_April')]:main(p,t)
