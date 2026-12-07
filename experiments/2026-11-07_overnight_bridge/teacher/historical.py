"""Temporal retrospective for two locked production teachers, including 19/20 coverage."""
from pathlib import Path
import numpy as np
import matrix as m
import extended as ext
import evaluate as ev

HERE=m.HERE;OUT=HERE/'historical'
SRC=m.ROOT/'side_experiments/2026-11-05_other_month_check'


def main():
    OUT.mkdir(exist_ok=True)
    assert m.q.sha(ext.OUT/'champion_lock.json')=='c2161b84b2daf20175406d7123624e0949b4fe2921b7f1ec6f122eebaaa81730'
    scores=[];receipt={}
    for seed in m.SEEDS:
        multi=ext.Multi(seed)
        for mo in (202409,202412):
            for kind,folder in [('strict','inputs'),('raw','raw_inputs')]:
                p=SRC/folder/f'mixed20_{mo}.npz'
                with np.load(p) as a:x=a['X'];y=a['y'].astype('i8');ids=a['id'];pop=a['population_counts']
                cnt=np.bincount(y,minlength=20)
                weight=(pop[y]/cnt[y]).astype('f8')
                key=f'{mo}_{kind}'
                with np.load(HERE/'overlap'/f'{key}_matches.npz') as a:keep=~a['extended'].astype(bool)
                yp=multi.predict(x)
                check=ext.r.REPLAY/f'mixed20/confirmation/{key}_{seed}.npz'
                with np.load(check) as a:
                    np.testing.assert_array_equal(a['id'],ids);np.testing.assert_array_equal(a['y'],y)
                    num=int(np.count_nonzero(a['teacher']!=yp['baseline']))
                assert num/len(y)<.0001
                m.to_npz(OUT/f'{key}_{seed}.npz',id=ids,y=y,weight=weight,keep=keep,**yp)
                receipt[key]={'source_sha256':m.q.sha(p),'n':len(y),'n_clean':int(keep.sum()),
                              'classes':int((cnt>0).sum())}
                for scope,ix in [('full',np.arange(len(y))),('filtered',np.flatnonzero(keep))]:
                    for name in ('baseline','champion'):
                        cm=ev.confusion(y[ix],yp[name][ix],weight[ix]);mm=ev.metrics(cm)
                        sup=cm.sum(1);norm=np.divide(cm,sup[:,None],out=np.zeros_like(cm),where=sup[:,None]>0)
                        active=sup>0
                        observed_uniform=ev.metrics(norm)['services'][active].mean()
                        scores.append(dict(month=mo,kind=kind,scope=scope,seed=seed,model=name,n=len(ix),
                                  classes=int(active.sum()),weighted_n=float(weight[ix].sum()),baseline_diff=num,
                                  estimated_natural20=float(mm['natural']),uniform20=float(mm['uniform']),
                                  observed_uniform=float(observed_uniform),estimated_accuracy=float(mm['accuracy'])))
                print('prior month',key,seed,flush=True)
    ev.csvwrite(OUT/'per_seed.csv',scores)
    m.q.dump(OUT/'receipt.json',dict(source=receipt,score=m.q.sha(OUT/'per_seed.csv'),script=m.q.sha(Path(__file__)),
          design=m.q.sha(HERE/'HISTORICAL_PROTOCOL.md'),model=m.q.sha(ext.OUT/'champion_lock.json')))


if __name__=='__main__':
    import fcntl
    OUT.mkdir(exist_ok=True)
    with (OUT/'execution.lock').open('w') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        if not (OUT/'receipt.json').exists():
            m.setup();main()
