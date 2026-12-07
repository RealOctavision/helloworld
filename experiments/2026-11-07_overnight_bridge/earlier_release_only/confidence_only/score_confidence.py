import csv
import json
import sys
from pathlib import Path

import numpy as np
C=Path(__file__).resolve().parent
sys.path.insert(0,str(C.parent))
from w47_utils import HERE,MIX,load,sha,table,dump


def rate(a,b):return float(a/b) if b>0 else None


def stats(w,top,good,accept):
    sumw=w.sum();aw=w[accept].sum();wrong=~good
    err=w[wrong].sum();ah=w[accept&wrong].sum()
    count=dict(rows=len(w),correct=int(good.sum()),errors=int(wrong.sum()),high_conf_count=int(accept.sum()),
        high_conf_wrong=int((accept&wrong).sum()),low_conf_count=int((~accept).sum()),low_conf_wrong=int((~accept&wrong).sum()))
    vals=dict(accuracy=rate(w[good].sum(),sumw),mean_top1=float(np.dot(w,top)/sumw),
              high_conf_coverage=rate(aw,sumw),high_conf_error=rate(ah,aw),
              full_error=rate(err,sumw),error_fraction_high_conf=rate(ah,err),
              low_conf_error=rate(w[~accept&wrong].sum(),w[~accept].sum()),
              mean_top1_high_conf=rate(np.dot(w[accept],top[accept]),aw))
    vals['mean_confidence_minus_accuracy_pp']=100*(vals['mean_top1']-vals['accuracy'])
    return dict(**count,**vals)


def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def select(data,**kw):
    return [v for v in data if all(str(v[k])==str(x) for k,x in kw.items())]


def main():
    verified=load(C/'probability_receipt.json');assert verified['lock_sha']==sha(C/'lock.json')
    names=load(MIX/'classes.json')
    all_rows=[];svc=[];cells=[]
    for tag in ['W47','XS_May']:
        first_id=None
        for role in ['champion','expanded_KD']:
            for s in [301,302]:
                p=C/f'{tag}_{role}_{s}.npz';assert sha(p)==verified['records'][p.name]['sha']
                with np.load(p) as d:
                    ids,y,pred,q=d['id'],d['y'],d['raw'],d['top1'].astype('f8')
                if first_id is None:first_id=ids
                else:np.testing.assert_array_equal(first_id,ids)
                count=np.bincount(y,minlength=20);assert np.all(count>0)
                good=(pred==y);accept=q>=.90
                base=dict(cohort=tag,model=role,seed=s)
                for distribution,w in [('sample',np.ones(len(y))),('equal_service',1/(20*count[y]))]:
                    v=stats(w,q,good,accept)
                    all_rows.append(dict(**base,distribution=distribution,**v))
                for label,name in enumerate(names):
                    i=(y==label)
                    r=stats(np.ones(i.sum()),q[i],good[i],accept[i])
                    wrong=accept&i&~good
                    wrong_labels=np.bincount(pred[wrong],minlength=20)
                    dominant=int(wrong_labels.argmax()) if wrong.any() else None
                    svc.append(dict(**base,service=name,**r,most_common_high_conf_wrong_prediction=names[dominant] if dominant is not None else '',
                        wrong_into_most_common=int(wrong_labels.max())))
                full=all_rows[-2];eq=all_rows[-1]
                cum=select(svc,**base)
                assert sum(r['high_conf_wrong'] for r in cum)==full['high_conf_wrong']
                np.testing.assert_allclose(eq['accuracy'],np.mean([r['accuracy'] for r in cum]),atol=1e-12)
                np.testing.assert_allclose(eq['high_conf_coverage'],np.mean([r['high_conf_coverage'] for r in cum]),atol=1e-12)
                weighted_errors=sum(r['high_conf_wrong']/r['rows'] for r in cum)/20
                np.testing.assert_allclose(eq['high_conf_error'],weighted_errors/eq['high_conf_coverage'],atol=1e-12)
                if tag=='W47':
                    orig=select(rows(HERE/'summary.csv'),role=role,seed=s,operating='raw',view='strict',stratum='both')[0]
                    assert int(orig['n'])==len(y);np.testing.assert_allclose(full['accuracy'],float(orig['sample_accuracy']),atol=1e-12)
                cells.append(dict(**base,q90_equal_rows=int(np.sum(q==.90)),n20=int(len(count)),min_class=int(count.min()),max_class=int(count.max())))
    table(C/'summary.csv',all_rows);table(C/'services.csv',svc)
    mean=[]
    metrics=['accuracy','mean_top1','mean_confidence_minus_accuracy_pp','high_conf_coverage','high_conf_error','full_error','error_fraction_high_conf','low_conf_error','mean_top1_high_conf']
    for tag in ['W47','XS_May']:
        for role in ['champion','expanded_KD']:
            for dist in ['sample','equal_service']:
                r=select(all_rows,cohort=tag,model=role,distribution=dist);assert len(r)==2
                avg={k:float(np.mean([a[k] for a in r])) for k in metrics}
                mean.append(dict(cohort=tag,model=role,distribution=dist,rows=r[0]['rows'],**avg))
    table(C/'two_seed_means.csv',mean)
    chosen=[]
    for role in ['champion','expanded_KD']:
        def both(name):return sorted(select(svc,cohort='W47',model=role,service=name),key=lambda z:z['seed'])
        ranked=sorted(names,key=lambda n:(-np.mean([z['high_conf_wrong'] for z in both(n)]),n))
        for rank,name in enumerate(ranked[:3],1):
            for r in both(name):chosen.append(dict(rank=rank,**r))
    table(C/'w47_top3_wrong.csv',chosen)
    table(C/'support_check.csv',cells)
    dump(C/'verification.json',dict(frozen_probability_run=sha(C/'probability_receipt.json'),n_raw_replays=8,seed_weight_cells=len(all_rows),
        class_cells=len(svc),service_weighted_crosscheck='All 8 checked separately from per-class integer counts; W47 pooled accuracy reproduced on all four.',
        statistics={k:sha(C/k) for k in ['summary.csv','services.csv','two_seed_means.csv','w47_top3_wrong.csv','support_check.csv']}))
    print('Verified score cells',len(all_rows),len(svc))


if __name__=='__main__':main()
