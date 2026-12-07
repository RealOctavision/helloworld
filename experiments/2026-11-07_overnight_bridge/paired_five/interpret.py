"""Planned paired effects, including transfer interactions, label budget, recency, and true teacher size."""
import sys
from collections import defaultdict
import numpy as np
from assess_students import HERE,s_data,csvout,SEEDS,CELLS
from fit import m,q
sys.path.insert(0,str(HERE.parent/'review'))
import contrasts as ci

WITHIN=[
 ('global_teacher - single_teacher',{'global_teacher':1,'single_teacher':-1}),
 ('middle readout conditional on raw and global',{'dual_teacher':1,'global_teacher':-1}),
 ('adapted initialization under CE',{'adapted_CE':1,'public_CE':-1}),
 ('KD with public initialization',{'public_KD':1,'public_CE':-1}),
 ('KD with adapted initialization',{'adapted_KD':1,'adapted_CE':-1}),
 ('initialization by KD interaction',{'adapted_KD':1,'adapted_CE':-1,'public_KD':-1,'public_CE':1}),
 ('change soft targets from single to dual',{'adapted_KD':1,'adapted_singleKD':-1}),
 ('adapted KD minus dual teacher',{'adapted_KD':1,'dual_teacher':-1}),
 ('adapted KD minus single teacher',{'adapted_singleKD':1,'single_teacher':-1}),
 ]
BETWEEN=[('add labels in January',{'jan16000':1,'jan4000':-1}),
 ('add labels in Q1',{'q116000':1,'q14000':-1}),
 ('change training months at 4k',{'q14000':1,'jan4000':-1}),
 ('change training months at 16k',{'q116000':1,'jan16000':-1}),
 ('time by budget interaction',{'q116000':1,'q14000':-1,'jan16000':-1,'jan4000':1})]
def count():
    t=q.lib.Teacher(20)
    count=lambda net:sum(v.numel() for v in net.parameters())
    p=count(q.Prefix(20,3))
    base=count(t);dual=base+count(t.backbone)+count(q.FeatureHead(2134,20))
    assert (base,dual,p)==(695593,1965010,443528)
    return base,dual,p
def run(pop):
    base,dual,student=count()
    x,y,day,ids,w=s_data(pop);del x
    days,groups=np.unique(day,return_inverse=True)
    k=len(days);n=20
    rng=np.random.default_rng(2026110702)
    mult=np.r_[np.ones((1,k)),rng.multinomial(k,np.full(k,1/k),1000)]
    scores={}
    cells=CELLS if pop in ('S_April','S_May') else ('q116000',)
    for c in cells:
        for seed in SEEDS:
            with np.load(HERE/f'predictions/{pop}/{c}_s{seed}.npz') as z:
                assert np.array_equal(ids,z['id'])
                for arm in {a for _,terms in WITHIN for a in terms}:
                    loc=groups*n*n+y.astype('i8')*n+z[arm]
                    cm=np.bincount(loc,weights=w,minlength=k*n*n).reshape(k,n*n)
                    s=ci.internal((mult@cm).reshape(-1,n,n),None)
                    for metric,v in s.items():scores[c,seed,arm,metric]=v
    results=[];seeds=[];goals=[]
    def report(family,cond,label,metric,values):
        group=np.stack(values)*100
        avg=group.mean(0);qlo,qhi=np.nanquantile(avg[1:],[.025,.975])
        results.append(dict(population=pop,family=family,condition=cond,effect=label,metric=metric,
            mean_pp=avg[0],seed_sd_pp=group[:,0].std(ddof=1),min_pp=group[:,0].min(),max_pp=group[:,0].max(),
            positive_seeds=int((group[:,0]>1e-9).sum()),paired_seeds=len(SEEDS),days=k,ci_day_low=qlo,ci_day_high=qhi))
        for seed,v in zip(SEEDS,group):
            seeds.append(dict(population=pop,family=family,condition=cond,effect=label,metric=metric,seed=seed,delta_pp=v[0]))
    for metric in ('natural','uniform','accuracy'):
        for c in cells:
            for label,terms in WITHIN:
                values=[sum(t*scores[c,s,a,metric] for a,t in terms.items()) for s in SEEDS]
                report('student and teacher design',c,label,metric,values)
            if metric in ('natural','uniform'):
                for s in SEEDS:
                    for arm,tr,params in [('adapted_KD','dual_teacher',dual),('adapted_singleKD','single_teacher',base)]:
                        tv=scores[c,s,tr,metric][0];sv=scores[c,s,arm,metric][0]
                        gap=100*(tv-sv);factor=params/student
                        goals.append(dict(population=pop,cell=c,seed=s,teacher=tr,student=arm,metric=metric,
                             teacher_percent=tv*100,student_percent=sv*100,gap_pp=gap,teacher_params=params,
                             student_params=student,ratio=factor,within_2pp=gap<=2,at_least_5x=factor>=5,joint=gap<=2 and factor>=5))
        if len(cells)==4:
            for arm in ('single_teacher','dual_teacher','adapted_CE','adapted_KD'):
                for label,terms in BETWEEN:
                    values=[sum(t*scores[c,s,arm,metric] for c,t in terms.items()) for s in SEEDS]
                    report('training date and budget',arm,label,metric,values)
    csvout(HERE/f'{pop}_contrasts.csv',results);csvout(HERE/f'{pop}_contrast_seeds.csv',seeds);csvout(HERE/f'{pop}_goals.csv',goals)
    if pop in ('S_April','S_May'):
        path=HERE.parent/f'literature16k'
        for s in SEEDS:
            receipt=q.read(path/f's{s}/training.json')
            paired=q.read(HERE/f'q116000_s{s}/adapted_KD.json')
            assert receipt['batch_draw']==paired['sampling'] and receipt['ids']==paired['ids']
    print('paired effects and 5-seed goal receipts',pop,len(results),flush=True)
if __name__=='__main__':run(sys.argv[1])
