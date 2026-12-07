"""Frozen 206–210, old versus expanded301 temperature-swap readout on paired rows."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
EXP=OUT.parents[1]
ROOT=EXP.parents[1]
FACT=EXP/'factorial_replication'
PRED=OUT/'predictions'
sys.path[:0]=[str(EXP/'evaluation'),str(FACT)]
import readout as ev
from model import load_run
from summarize import NAMES,scores,write_csv
import json

SEEDS=tuple(range(206,211)); ARMS=('B_oldKD','B_newKD'); TEMPS=(1,2,4)
POLICIES=('fixed_T1','fixed_T2','fixed_T4','feb_shared','feb_per_seed')


def read(p):return json.loads(p.read_text())


def cells():
    lock=read(OUT/'selection_lock.json'); verify={}
    for seed in SEEDS:
        for arm in ARMS:
            for t in TEMPS:
                rec=lock['outputs'][str(seed)][arm][str(t)]; path=ROOT/rec['checkpoint']; assert ev.file_sha(path)==rec['sha256']
                verify[seed,arm,t]=path
    return lock,verify


def select_t(policy,lock,arm,seed):
    if policy.startswith('fixed'):return int(policy[-1])
    if policy=='feb_shared':return int(lock['shared_choices'][arm])
    return int(lock['choices'][str(seed)][arm])


@torch.inference_mode()
def infer(seeds):
    lock,paths=cells(); lock_sha=ev.file_sha(OUT/'selection_lock.json'); PRED.mkdir(exist_ok=True)
    for month in ev.MONTHS:
        meta=ev.full_meta(month)
        with np.load(ev.PREP/f'evaluation_{month}.npz') as d: x=d['X'];assert np.array_equal(d['y'],meta['y']) and np.array_equal(d['id'],meta['id'])
        for seed in seeds:
            for arm in ARMS:
                for t in TEMPS:
                    key=f'{arm}_T{t}_s{seed}_{month}'; out=PRED/f'{key}.npy'; mfile=out.with_suffix('.json'); cur=paths[seed,arm,t]; expected=ev.file_sha(cur)
                    if mfile.exists():
                        m=read(mfile);assert ev.file_sha(out)==m['pred_sha256'] and m['checkpoint_sha256']==expected and m['temperature_lock_sha256']==lock_sha;continue
                    source='fresh_forward'; tick=time.monotonic(); prior=FACT/'predictions'/f'{arm}_s{seed}_{month}.npy'
                    if arm=='B_oldKD' and t==1 and prior.with_suffix('.json').exists():
                        m=read(prior.with_suffix('.json')); assert m['sha256']==ev.file_sha(prior) and m['checkpoint']==expected and m['id_sha256']==ev.arr_sha(meta['id']) and m['y_sha256']==ev.arr_sha(meta['y']); pred=np.load(prior);source='reused_factorial_prediction'
                    else:
                        model=load_run(cur.parent);pred=np.empty(len(x),dtype=np.uint8)
                        for start in range(0,len(x),128):
                            z=model(torch.from_numpy(x[start:start+128]).float());assert z.isfinite().all() and z.shape[1]==20;pred[start:start+len(z)]=z.argmax(1).numpy()
                    assert pred.shape==meta['y'].shape and pred.max()<20
                    tmp=out.with_suffix('.tmp');
                    with tmp.open('wb') as f:np.save(f,pred,allow_pickle=False)
                    tmp.replace(out)
                    ev.write_json(mfile,dict(key=key,pred_sha256=ev.file_sha(out),checkpoint_sha256=expected,source=source,temperature_lock_sha256=lock_sha,ordered_ids_sha256=ev.arr_sha(meta['id']),ordered_y_sha256=ev.arr_sha(meta['y']),seconds=time.monotonic()-tick))
            print('DONE',seed,month,flush=True)


def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))


def summary():
    lock,paths=cells(); lock_sha=ev.file_sha(OUT/'selection_lock.json'); allrows=[]; paired=[]; contrast=[]; means=[]; maxerr=0
    older={(r['split'],r['month'],r['policy']):r for r in csvrows(OUT.parent/'temperature_sensitivity/paired_effects.csv') if r['left']=='B_newKD' and r['right']=='B_oldKD'}
    for month in ev.MONTHS:
        meta=ev.full_meta(month); pred={}
        for seed in SEEDS:
            for arm in ARMS:
                for t in TEMPS:
                    path=PRED/f'{arm}_T{t}_s{seed}_{month}.npy';rec=read(path.with_suffix('.json'));assert rec['temperature_lock_sha256']==lock_sha and rec['checkpoint_sha256']==ev.file_sha(paths[seed,arm,t]) and rec['pred_sha256']==ev.file_sha(path) and rec['ordered_ids_sha256']==ev.arr_sha(meta['id']) and rec['ordered_y_sha256']==ev.arr_sha(meta['y']); pred[seed,arm,t]=np.load(path)
        for split,mask in [('school_full',np.ones(len(meta['y']),dtype=bool)),('historical_common',meta['common'])]:
            y=meta['y'][mask].astype('i4');days,di=np.unique(meta['day'][mask],return_inverse=True); n=len(days);rng=np.random.default_rng(20261107+int(month));dw=rng.multinomial(n,np.ones(n)/n,2000);sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
            point={};boot={}
            for k,val in pred.items():
                p=val[mask];cmday=np.bincount(di*400+y*20+p,minlength=n*400).reshape(n,400); cm=cmday.sum(0).reshape(20,20); point[k]=100*scores(cm); boot[k]=100*scores((dw@cmday).reshape(-1,20,20));
                check=np.array([f1_score(y,p,average='macro'),f1_score(y,p,average='macro',sample_weight=1/np.bincount(y)[y]),(y==p).mean()])*100; maxerr=max(maxerr,np.max(np.abs(check-point[k])))
            for policy in POLICIES:
                pts={}; boots={}
                for arm in ARMS:
                    selected=[select_t(policy,lock,arm,s) for s in SEEDS]; keys=[(s,arm,t) for s,t in zip(SEEDS,selected,strict=True)]; pvals=np.stack([point[k] for k in keys]); pts[arm]=pvals;boots[arm]=np.stack([boot[k] for k in keys]);
                    for (s,_,t),values in zip(keys,pvals,strict=True):allrows.append(dict(split=split,month=month,policy=policy,arm=arm,seed=s,temperature=t,n=len(y),**dict(zip(NAMES,values))))
                    means.append(dict(split=split,month=month,policy=policy,arm=arm,temperatures='_'.join(map(str,selected)),**dict(zip(NAMES,pvals.mean(0)))))
                delta=pts['B_newKD']-pts['B_oldKD']; b=boots['B_newKD']-boots['B_oldKD']; lo,hi=np.quantile((b*sw).sum(0),[.025,.975],axis=0)
                for j,metric in enumerate(NAMES):
                    before=older[split,month,policy][['mean_natural_delta_pp','mean_uniform_delta_pp','mean_accuracy_delta_pp'][j]]
                    contrast.append(dict(split=split,month=month,policy=policy,metric=metric,expanded_minus_old_pp=delta[:,j].mean(),min_pp=delta[:,j].min(),max_pp=delta[:,j].max(),positive_seeds=int((delta[:,j]>0).sum()),negative_seeds=int((delta[:,j]<0).sum()),paired_seed_day_95lo=lo[j],paired_seed_day_95hi=hi[j],original_201_205_pp=before))
                for s,row in zip(SEEDS,delta,strict=True):paired.append(dict(split=split,month=month,policy=policy,seed=s,old_T=select_t(policy,lock,'B_oldKD',s),expanded_T=select_t(policy,lock,'B_newKD',s),**{k+'_delta_pp':v for k,v in zip(NAMES,row)}))
    assert maxerr<1e-7
    files={'per_seed.csv':allrows,'paired_seeds.csv':paired,'summary.csv':means,'paired_effects.csv':contrast}
    for k,v in files.items():write_csv(OUT/k,v)
    ev.write_json(OUT/'verification.json',dict(selection_lock_sha256=lock_sha,prediction_sets=60,model_temperature_cells=30,new_fits=25,existing_T1_fits=5,ordinary_uniform_accuracy_sklearn_parity_checks=len(SEEDS)*len(ARMS)*len(TEMPS)*2*2*3,max_abs_metric_error_pp=float(maxerr),outputs={k:ev.file_sha(OUT/k) for k in files}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['infer','summary']);p.add_argument('--seeds',nargs='*',type=int,choices=SEEDS,default=SEEDS);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=1):
        if a.stage=='infer': infer(a.seeds)
        else: summary()
