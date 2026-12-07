"""Independently recompute planned contrasts and day-cluster sensitivity, averaging the same two seeds per day draw."""
from collections import defaultdict
import csv
import sys
from pathlib import Path
import numpy as np
import paired as p
from decisions import confirm
from confirm_readout import samples
H=p.core.CLASSES.index('google-hangouts')
TARGETED=('teacher_fusion','student447_archived','student42_ce','student36_archived')
def stats(cm):
    n=cm.sum(axis=-1)
    b=np.divide(cm,n[...,None],out=np.zeros_like(cm),where=n[...,None]>0)
    def f(a):
        diag=a.diagonal(axis1=-2,axis2=-1)
        den=a.sum(-1)+a.sum(-2)
        return np.divide(2*diag,den,out=np.zeros_like(diag),where=den>0).mean(-1)
    return {'natural':f(cm),'uniform':f(b),'accuracy':cm.diagonal(axis1=-2,axis2=-1).sum(-1)/cm.sum(axis=(-1,-2))}
def run():
    allrows=[]
    for pop in ('xs_202504','xs_202505','fresh_s_may'):
        d=samples(pop);y=d['y'].astype('i8')
        days,code=np.unique(d['day'],return_inverse=True)
        assert 28<=len(days)<=31
        a={};extra={}
        for seed in p.SEEDS:
            for target,root in [(a,p.HERE),(extra,p.HERE/'privileged')]:
                with np.load(root/f'predictions/{pop}_{seed}.npz') as z:
                    assert np.array_equal(d['id'],z['id'])
                    for k in z.files:
                        if k in ('id','freeze','lock'):continue
                        target.setdefault(k,{})[seed]=z[k].copy()
        a.update(extra)
        comparisons=[]
        for name in p.NAMES:
            comparisons.extend([(name+'_ce',name+'_march','CE→old KD'),(name+'_march',name+'_fusion','old→fusion KD'),
                (name+'_march',name+'_stats_KL','PPI→privileged KL'),(name+'_ppi_shuffled',name+'_march','shuffled→aligned PPI'),
                (name+'_stats_shuffled',name+'_stats_KL','shuffled→aligned stats'),(name+'_march',name+'_ppi_DKD','KL→DKD PPI'),
                (name+'_stats_KL',name+'_stats_DKD','KL→DKD stats')])
        for name in TARGETED:
            comparisons.extend([(name,name+'__'+z,z+' prior rule') for z in ('strict','relaxed')])
        rng=np.random.default_rng(2026110708)
        draw=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=1000)
        mult=np.r_[np.ones((1,len(days)),dtype=int),draw]
        scores={}
        for name in sorted({t for left,right,_ in comparisons for t in (left,right)}):
            total=defaultdict(list)
            for seed in p.SEEDS:
                pred=a[name][seed]
                if '__' in name:
                    orig=a[name.split('__')[0]][seed]
                    assert np.array_equal(pred==H,orig==H)
                idx=code*53**2+y*53+pred
                cm=np.bincount(idx,weights=d['weight'],minlength=len(days)*53**2).reshape(len(days),53**2)
                chunks=defaultdict(list)
                for start in range(0,len(mult),50):
                    s=stats((mult[start:start+50]@cm).reshape(-1,53,53))
                    for k,v in s.items():chunks[k].append(v)
                for k,v in chunks.items():total[k].append(np.concatenate(v))
            scores[name]={k:np.array(v) for k,v in total.items()}
        for l,r,label in comparisons:
            for metric in ('natural','uniform','accuracy'):
                delta=100*(scores[r][metric]-scores[l][metric])
                cm=delta.mean(0)
                allrows.append(dict(population=pop,label=label,left=l,right=r,metric=metric,
                    delta501=delta[0,0],delta502=delta[1,0],mean=cm[0],day_low=np.quantile(cm[1:],.025),
                    day_high=np.quantile(cm[1:],.975),pairs=2,days=len(days),replicates=1000,
                    zero_crossed=int(np.quantile(cm[1:],.025)<=0<=np.quantile(cm[1:],.975))))
        print('paired',pop,len(comparisons),flush=True)
    confirm.write_csv(p.HERE/'paired_day_intervals.csv',allrows)
if __name__=='__main__':run()
