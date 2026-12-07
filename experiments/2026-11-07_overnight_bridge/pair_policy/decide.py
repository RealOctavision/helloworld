"""Fit exactly the same decision family and choose a single operating point for all model roles."""
import argparse,joblib,sys
from pathlib import Path
import numpy as np
from prob import HERE,D,ROOT,DEV,ROLES,ds
sys.path.insert(0,str(D/'errors'))
from models import general_names,make_general,general

def data(tag):
    if tag in (*DEV,'202504','202505','may_S'):
        with np.load(D/f'errors/signals/{tag}.npz') as z:return {k:z[k] for k in ('id','day','y','weight')}
    return ds.load(tag,'mixed20')
def scores(y,pred,w):
    n=20
    cm=np.bincount(y*n+pred,weights=w,minlength=n*n).reshape(n,n)
    b=cm/cm.sum(1,keepdims=True)
    ff=lambda a:(2*np.diag(a)/np.maximum(1e-12,a.sum(1)+a.sum(0))).mean()
    return dict(natural=ff(cm),uniform=ff(b),accuracy=cm.trace()/cm.sum(),drive_recall=b[13,13],ima_recall=b[18,18])
def getq(tag,role,seed,ids):
    f=HERE/f'probabilities/{tag}_{role}_{seed}.npz'
    with np.load(f) as z:
        assert np.array_equal(ids,z['id'])
        return z['q']
def fit():
    vals={tag:data(tag) for tag in DEV}
    ids=np.concatenate([v['id'] for v in vals.values()])
    y=np.concatenate([v['y'] for v in vals.values()]).astype('i8')
    month=np.concatenate([np.full(len(v['id']),int(m)) for m,v in vals.items()])
    splits=D/'errors/signals/dev_splits.npz'
    with np.load(splits) as z:
        assert np.array_equal(ids,z['id'])
        fitting,valid=z['fit'],z['select']
    assert not np.any(fitting&valid) and fitting.sum()==52061 and valid.sum()==30252
    models={};dev=[]
    configs=general_names()
    for role in ROLES:
        for seed in (301,302):
            q=np.concatenate([getq(tag,role,seed,vals[tag]['id']) for tag in DEV])
            bundle=make_general(q[fitting],y[fitting],month[fitting])
            models[role,seed]=bundle
            for name in configs:
                preds=general(q[valid],bundle,name).argmax(1)
                dev.append(dict(role=role,seed=seed,config=name,**scores(y[valid],preds,None)))
    b={(r['role'],r['seed']):r for r in dev if r['config']=='raw'}
    selected={'raw':'raw'}
    for mode in ('protected','natural'):
        choices=[]
        for i,name in enumerate(configs[1:],1):
            rows=[v for v in dev if v['config']==name]
            delta={k:np.array([r[k]-b[r['role'],r['seed']][k] for r in rows]) for k in ('natural','uniform','drive_recall','ima_recall')}
            if min(delta['natural']) < -1e-10 or max(delta['natural'])<=1e-10:continue
            if mode=='protected' and (min(delta['uniform'])<-.005-1e-10 or min(np.r_[delta['drive_recall'],delta['ima_recall']])<-.020-1e-10):continue
            choices.append((min(delta['natural']),np.mean(delta['natural']),-i,name))
        selected[mode]=max(choices)[-1] if choices else 'raw'
    folder=HERE/'deployed';folder.mkdir(exist_ok=True)
    for (role,seed),bundle in models.items():joblib.dump(bundle,folder/f'{role}_{seed}.joblib',compress=3)
    ds.csvout(HERE/'dev.csv',dev)
    files=[HERE/'PLAN.md',Path(__file__),HERE/'prob.py',D/'errors/models.py',splits,HERE/'dev.csv',*sorted(folder.glob('*.joblib')),
           *sorted(f for f in (HERE/'probabilities').glob('*.npz') if f.name.split('_')[0] in DEV)]
    record=dict(selected=selected,fit_n=int(fitting.sum()),select_n=int(valid.sum()),files={str(p.relative_to(ROOT)):ds.sha(p) for p in files})
    lock=HERE/'selected.json'
    if lock.exists():assert ds.read(lock)==record
    else:ds.dump(lock,record)
    print(selected,flush=True)
def apply(tag):
    f=HERE/'selected.json';rec=ds.read(f)
    d=data(tag);y,w,ids=d['y'],d['weight'],d['id']
    rows=[]
    for role in ROLES:
        for seed in (301,302):
            file=HERE/f'deployed/{role}_{seed}.joblib'
            assert rec['files'][str(file.relative_to(ROOT))]==ds.sha(file)
            bundle=joblib.load(file);q=getq(tag,role,seed,ids);pred={}
            for mode,name in rec['selected'].items():
                p=general(q,bundle,name).argmax(1);pred[mode]=p.astype('u1')
                # In sparse external cohorts only calculate observed-service metrics via common evaluator.
                if len(np.unique(y))==20:rows.append(dict(tag=tag,role=role,seed=seed,operating=mode,config=name,**scores(y,p,w)))
            out=HERE/'predictions'/f'{tag}_{role}_{seed}.npz';out.parent.mkdir(exist_ok=True)
            np.savez_compressed(out,id=ids,freeze=ds.sha(f),**pred)
            if tag in ('S_April','Mingled','VisPages'):
                ds.save(ds.HERE/f'holdout/mixed20/{tag}/joint_{role}_s{seed}.npz',d,pred,ds.binding())
    ds.csvout(HERE/f'{tag}_scores.csv',rows)
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:apply(sys.argv[1])
