"""Aggregate the four frozen retention cells and check per-service arithmetic."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

OUT=Path(__file__).resolve().parent
D=OUT.parents[2]
sys.path.insert(0,str(D/'review'))
import populations as ds
from contrasts import internal


def read(file):
    with file.open() as f:return list(csv.DictReader(f))


def main():
    summary=[]; contrasts=[]; services=[]
    for tag in ('202504','202505'):
        all_scores={}; bysvc={}
        with np.load(D/f'errors/signals/{tag}.npz') as a:
            ids=a['id']; y=a['y'].astype('i8'); w=a['weight']; day=a['day']
        gd,d=np.unique(day,return_inverse=True);k=len(gd)
        draws=np.r_[np.ones((1,k)),np.random.default_rng(20261107).multinomial(k,np.ones(k)/k,1000)]
        for sd in (301,302):
            receipt=ds.read(OUT/f'receipt_{sd}.json')
            assert receipt['models']==ds.sha(OUT.parent/'models_lock.json')
            for fname,hash0 in receipt['outputs'].items():assert ds.sha(OUT/fname)==hash0
            pt=[r for r in read(OUT/f'{tag}_s{sd}_scores.csv') if r['subset']=='all']
            svc=[r for r in read(OUT/f'{tag}_s{sd}_services.csv') if r['subset']=='all']
            with np.load(OUT/f'{tag}_s{sd}.npz') as a:
                np.testing.assert_array_equal(ids,a['id'])
                for name in a.files:
                    if name=='id':continue
                    dc=np.bincount(d*400+y*20+a[name].astype('i8'),weights=w,minlength=k*400).reshape(k,400)
                    val=internal((draws@dc).reshape(-1,20,20),None)
                    row=next(r for r in pt if r['arm']==name)
                    bysvc[sd,name]={r['service']:r for r in svc if r['arm']==name}
                    for met in ('uniform','natural','accuracy'):
                        assert np.isclose(float(row[met]),100*val[met][0])
                        if met!='accuracy':
                            field='f1' if met=='natural' else 'uniform_f1'
                            assert np.isclose(float(row[met]),mean(float(r[field]) for r in bysvc[sd,name].values()))
                        all_scores[sd,name,met]=100*val[met]
        for arm in sorted({k[1] for k in all_scores}):
            row=dict(month=tag,arm=arm)
            for met in ('natural','uniform','accuracy'):
                row[met]=mean(all_scores[sd,arm,met][0] for sd in (301,302))
            summary.append(row)
        for a,b in [('head_ce','raw_student'),('block_ce','raw_student'),('block_ce','head_ce'),
                     ('block_kd','block_ce'),('residual_student','raw_student'),('residual_teacher','raw_teacher')]:
            for met in ('natural','uniform','accuracy'):
                vv=[all_scores[s,a,met]-all_scores[s,b,met] for s in (301,302)]
                avg=np.mean(vv,axis=0);lo,hi=np.quantile(avg[1:],[.025,.975])
                contrasts.append(dict(month=tag,a=a,b=b,metric=met,delta301=vv[0][0],delta302=vv[1][0],
                                      mean_pp=avg[0],lo=lo,hi=hi))
        for service in bysvc[301,'raw_student']:
            for a,b in [('block_ce','raw_student'),('block_ce','head_ce'),('block_kd','block_ce')]:
                for met in ('f1','uniform_f1'):
                    vals=[float(bysvc[s,a][service][met])-float(bysvc[s,b][service][met]) for s in (301,302)]
                    services.append(dict(month=tag,service=service,a=a,b=b,metric=met,seed301=vals[0],seed302=vals[1],
                                         mean_pp=mean(vals)))
    for name,tab in [('means',summary),('paired_means',contrasts),('per_service_changes',services)]:ds.csvout(OUT/f'{name}.csv',tab)
    ds.dump(OUT/'complete.json',dict(model_lock=ds.sha(OUT.parent/'models_lock.json'),plan=ds.sha(OUT/'PLAN.md'),
        script=ds.sha(Path(__file__)),per_seed={s:ds.sha(OUT/f'receipt_{s}.json') for s in (301,302)},
        outputs={k:ds.sha(OUT/k) for k in ('means.csv','paired_means.csv','per_service_changes.csv')}))


if __name__=='__main__':main()
