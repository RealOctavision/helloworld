"""Pool paired dates only after all final-stage repeats have arrived."""
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
P,D=OUT.parent,OUT.parent.parent
sys.path.insert(0,str(D/'review'))
import populations as ds
from contrasts import internal

SOURCES=(301,302)
SEEDS=(301,302,303,304,305)
PANELS={'S_May':'may_S','202504_reference':'202504','202505_reference':'202505'}


def summarize():
    points=[]; daily=[]; service_records=[]; similarity=[]
    for src in SOURCES:
        folder=OUT/f't{src}'
        complete=ds.read(folder/'complete.json')
        original=ds.read(P/'lock.json')['checkpoints'][str(src)]['expanded_KD']
        assert complete[str(src)]==original
        for rep in SEEDS:
            with (folder/f'scores_{rep}.csv').open() as f:points.extend(csv.DictReader(f))
    assert len(points)==360
    keys=('population','subset','teacher_seed','student_seed','policy','metric')
    assert len({tuple(r[k] for k in keys) for r in points})==len(points)
    ds.csvout(OUT/'all_seeds.csv',points)
    for panel,short in PANELS.items():
        with np.load(D/f'errors/signals/{short}.npz') as a:
            y=a['y'].astype('i8');ids=a['id'];w=a['weight'];dates=a['day']
        days,group=np.unique(dates,return_inverse=True);k=len(days)
        draws=np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.full(k,1/k),1000)]
        def vectors(pred):
            index=group*400+y*20+pred.astype('i8')
            cm=np.bincount(index,weights=w,minlength=k*400).reshape(k,400)
            return internal((draws@cm).reshape(-1,20,20),None),cm.sum(0).reshape(20,20)
        sv={};tv={};pr={}
        for src in SOURCES:
            with np.load(D/f'pair_policy/predictions/{short}_champion_{src}.npz') as a:
                np.testing.assert_array_equal(ids,a['id'])
                for rule in ('raw','natural'):tv[src,rule]=vectors(a[rule])[0]
            for rep in SEEDS:
                with np.load(OUT/f't{src}/pred_{rep}_{panel}.npz') as a:
                    np.testing.assert_array_equal(ids,a['id'])
                    for rule in ('raw','natural'):
                        p=a[rule]
                        v,cm=vectors(p)
                        sv[src,rep,rule]=v;pr[src,rep,rule]=p
                        val=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
                        for j,name in enumerate(ds.TASKS['mixed20']['classes']):
                            service_records.append(dict(population=panel,teacher_seed=src,student_seed=rep,policy=rule,
                                                        service=name,raw_support=int(np.count_nonzero(y==j)),natural_f1_pct=100*val[j]))
            for rep, rule in product(SEEDS, ('raw','natural')):
                n=np.count_nonzero(pr[src,rep,rule]!=pr[src,src,rule])
                diff=np.average(pr[src,rep,rule]!=pr[src,src,rule],weights=w)
                similarity.append(dict(population=panel,teacher_seed=src,student_seed=rep,policy=rule,
                                       different_vs_original=int(n),n=len(y),weighted_disagreement_pct=100*diff))
        for rule,metric in product(('raw','natural'),('natural','uniform','accuracy')):
            for source_group in ((301,),(302,),SOURCES):
                ss=np.stack([sv[src,rep,rule][metric]*100 for src in source_group for rep in SEEDS])
                tt=np.stack([tv[src,rule][metric]*100 for src in source_group for rep in SEEDS])
                gaps=tt-ss; v=gaps.mean(0)
                lo,hi=np.nanquantile(v[1:],[.025,.975]); individual_hi=np.nanquantile(gaps[:,1:],.975,axis=1)
                rr=dict(population=panel,policy=rule,metric=metric,source_group='both' if len(source_group)>1 else source_group[0],
                    fits=len(ss),teacher_pct=tt[:,0].mean(),student_pct=ss[:,0].mean(),student_min=ss[:,0].min(),student_max=ss[:,0].max(),
                    gap_pp=v[0],gap_min=gaps[:,0].min(),gap_max=gaps[:,0].max(),lo=lo,hi=hi,
                    goal_n=int((gaps[:,0]<=2).sum()),upper_goal_n=int((individual_hi<=2).sum()))
                # Accuracy has no project 2 pp criterion.
                if metric=='accuracy':
                    rr['goal_n']='';rr['upper_goal_n']=''
                daily.append(rr)
    ds.csvout(OUT/'summary.csv',daily);ds.csvout(OUT/'services.csv',service_records);ds.csvout(OUT/'decision_stability.csv',similarity)
    osums={};development=[]
    for src in SOURCES:
        folder=OUT/f't{src}';recs=[]
        for rep in SEEDS:
            q=(P if rep==src else folder)/f'expanded_KD_{rep}.json'
            rec=ds.read(q);ck=q.with_suffix('.pt')
            assert ds.sha(ck)==rec['sha']
            recs.append(rec)
        base=ds.read(P/f'seed_{src}.json')['base']
        admitted=[]
        for s,r in zip(SEEDS,recs,strict=True):
            val=r['dev']
            nat=[100*(val[m]['natural']-base[m]['natural']) for m in ('March_early','March_late')]
            uni={m:100*(val[m]['uniform']-base[m]['uniform']) for m in base}
            passed=all(t>0 for t in nat) and min(uni.values())>=-.30
            admitted.append(passed)
            development.append(dict(teacher_seed=src,student_seed=s,march_early_gain_pp=nat[0],
                march_late_gain_pp=nat[1],worst_uniform_change_pp=min(uni.values()),
                worst_uniform_period=min(uni,key=uni.get),original_gate=passed))
        assert admitted[SEEDS.index(src)]==ds.read(P/'lock.json')['gates'][str(src)]
        osums[src]=dict(original_reused=src,new_fits=4,draws_per_fit=384000,passed_original_dev_gate=sum(admitted),
            distinct_by_fit={s:r['distinct'] for s,r in zip(SEEDS,recs,strict=True)},
            unique_sample_streams=len({r['sampling'] for r in recs}),
            unique_dropout_ends=len({r['dropout_end'] for r in recs}),
            unique_jitter_ends=len({r['jitter_end'] for r in recs}),
            original_sha=recs[SEEDS.index(src)]['sha'],original_inference_mismatches=0)
    ds.csvout(OUT/'development_recheck.csv',development)
    ds.dump(OUT/'complete.json',dict(sources=osums,scored_panels=PANELS,
        raw_or_policy_score_rows=len(points),service_score_rows=len(service_records),implementation={k:ds.sha(OUT/k) for k in (
            'PLAN.md','train.py','evaluate.py','summarize.py')}, outputs={k:ds.sha(OUT/k) for k in (
            'all_seeds.csv','summary.csv','services.csv','decision_stability.csv','development_recheck.csv')}))


if __name__=='__main__':
    summarize()
