"""Pair all retraining effects and the exact champion/student goal on dates, including exposure sensitivity."""
from pathlib import Path
import csv,sys
import numpy as np
HERE=Path(__file__).resolve().parent;D=HERE.parent
sys.path.insert(0,str(D/'review'))
import populations as ds
from contrasts import internal
from study_queue import wait_for
SEEDS=(301,302)
CASES={'202504_reference':('202504','202504'),'202505_reference':('202505','202505'),'S_May':('may_S','MayS'),'S_April':('S_April','AprilS')}
EFFECTS=[('continued on original support, KD','base','original_KD'),('continued on expanded support, KD','base','expanded_KD'),
         ('expanded minus original, KD','original_KD','expanded_KD'),('expanded minus original, CE','original_CE','expanded_CE'),
         ('KD minus CE, old support','original_CE','original_KD'),('KD minus CE, expanded support','expanded_CE','expanded_KD'),
         ('expanded vs original B, natural decision','base__natural','expanded_KD__natural'),
         ('expanded student minus champion raw','teacher','expanded_KD'),('expanded student minus champion natural decision','teacher__natural','expanded_KD__natural')]
def study(tag):
    short,teacher_key=CASES[tag];held=tag=='S_April'
    if held:
        wait_for(ds.HERE/'holdout/mixed20/S_April/scores.csv')
        d=ds.load(tag,'mixed20');mask={'all':np.ones(len(d['id']),bool)}
    else:
        wait_for(HERE/f'{tag}_scores.csv',D/f'pair_policy/{short}_scores.csv',D/f'teacher/overlap/{teacher_key}_matches.npz',D/'teacher/overlap/exact.csv')
        with np.load(D/f'errors/signals/{short}.npz') as z:d={k:z[k] for k in ('id','y','weight','day')}
        with np.load(D/'compact/audit'/f'{("S_May" if short=="may_S" else short)}.npz') as z:
            np.testing.assert_array_equal(z['id'],d['id']);keep=z['keep_mixed']
        with np.load(D/f'teacher/overlap/{teacher_key}_matches.npz') as z:seen=z['extended']
        assert seen.shape==keep.shape
        audit=ds.read(D/'compact/audit/ready.json')['populations'][('S_May' if short=='may_S' else short)]
        with (D/'teacher/overlap/exact.csv').open() as f:
            assert {r['source_sha256'] for r in csv.DictReader(f) if r['split']==teacher_key}=={audit['input_sha256']}
        mask={'all':np.ones_like(keep),'exclude_seen':keep&~seen}
        d['cluster']=d['day']
    rr=[];goals=[];src={}
    for sn,s in enumerate(SEEDS):
        if held:
            a=ds.HERE/f'holdout/mixed20/S_April/support_s{s}.npz'
            t=ds.HERE/f'holdout/mixed20/S_April/joint_champion_s{s}.npz'
        else:
            a=HERE/f'{tag}_s{s}.npz';t=D/f'pair_policy/predictions/{short}_champion_{s}.npz'
        with np.load(a) as z:
            np.testing.assert_array_equal(d['id'],z['id'])
            student={k:z[k] for k in z.files if k not in ('id','lock','freeze')}
        with np.load(t) as z:
            np.testing.assert_array_equal(d['id'],z['id'])
            student.update(teacher=z['raw'],teacher__natural=z['natural'])
        src[s]=student
    for subset,keep in mask.items():
        y=d['y'][keep].astype('i8');w=d['weight'][keep]
        days,g=np.unique(d['cluster'][keep],return_inverse=True);k=len(days)
        B=np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.full(k,1/k),1000)]
        vals={}
        for s in SEEDS:
            for name,p in src[s].items():
                q=p[keep].astype('i8');cm=np.bincount(g*400+y*20+q,weights=w,minlength=k*400).reshape(k,400)
                vals[s,name]=internal((B@cm).reshape(-1,20,20),None)
        for contrast,l,r in EFFECTS:
            for metric in ('natural','uniform','accuracy'):
                diffs=[]
                for s in SEEDS:
                    left,right=vals[s,l][metric]*100,vals[s,r][metric]*100;dif=right-left;diffs.append(dif)
                    lo,hi=np.nanquantile(dif[1:],[.025,.975])
                    rr.append(dict(subset=subset,contrast=contrast,metric=metric,seed=s,n=len(y),weighted_n=w.sum(),days=k,
                                   left=left[0],right=right[0],delta_pp=dif[0],lo_day=lo,hi_day=hi))
                    if l.startswith('teacher') and metric!='accuracy':
                        gap=left[0]-right[0];sz=3130618/(443528+(500 if l.endswith('__natural') else 0))
                        # Both roles apply the calibrator. Count its deployed 500 scalar coefficients on both sides.
                        if l.endswith('__natural'):sz=(3130618+500)/(443528+500)
                        goals.append(dict(pop=tag,subset=subset,seed=s,rule=l,metric=metric,teacher=left[0],student=right[0],gap_pp=gap,
                            gap_day_low=-hi,gap_day_high=-lo,teacher_student_ratio=sz,goal_point=bool(gap<=2 and sz>=5),
                            goal_upper_day_ci=bool(-lo<=2 and sz>=5)))
                dif=np.mean(diffs,axis=0);lo,hi=np.nanquantile(dif[1:],[.025,.975])
                rr.append(dict(subset=subset,contrast=contrast,metric=metric,seed='mean2',n=len(y),weighted_n=w.sum(),days=k,
                               left=np.mean([vals[s,l][metric][0]*100 for s in SEEDS]),
                               right=np.mean([vals[s,r][metric][0]*100 for s in SEEDS]),delta_pp=dif[0],lo_day=lo,hi_day=hi))
    ds.csvout(HERE/f'{tag}_contrasts.csv',rr);ds.csvout(HERE/f'{tag}_goals.csv',goals)
if __name__=='__main__':
    for tag in ('S_May','202504_reference','202505_reference','S_April'):study(tag)
