"""Replay hard packet limits and 1,000-ms deadlines. Only visible prefixes reach a frozen model."""
import argparse
import os
import sys
import time

import numpy as np

from shared import HERE,SEEDS,replay,metrics,save_csv,save_json,setup
sys.path.insert(0,str(HERE))
from evaluate import (OUT,checked_lock,population,files,pred_from,baseline_model,predict,COUNTS,NAMES)
from selection import TEACHER_PARAMS,timestamp
from serve_compact import load as load_compact

DEST=HERE/'prefix'
ARMS=('teacher','prefix3','cnn33','representative')
POLICY=('full30','first10','first20','by1s_30','by1s_10','by1s_20')
CAP=(30,10,20,30,10,20)


def boundaries(x):
    valid=x[:,1]!=0
    lens=valid.sum(1)
    assert x.shape[1:]==(3,30) and x.dtype.kind in 'if' and np.all(lens>=1)
    assert np.array_equal(valid,np.arange(30)[None,:]<lens[:,None])
    assert set(np.unique(x[:,1]))<=set([-1,0,1])
    assert not x[:,0,0].any() and x[:,0].min()>=0 and not x.transpose(0,2,1)[~valid].any()
    ages=x[:,0].cumsum(1,dtype=np.int64)
    timed=((ages<=1000)&valid).sum(1)
    assert timed.min()>=1
    n={'full30':lens,'first10':np.minimum(lens,10),'first20':np.minimum(lens,20),
       'by1s_30':timed,'by1s_10':np.minimum(timed,10),'by1s_20':np.minimum(timed,20)}
    return ages,n


def wait_stats(ages,n):
    rows=[]
    for pol,k in zip(POLICY,CAP):
        nn=n[pol]
        bytime=pol.startswith('by1s')
        hits=nn==k
        kth=ages[hits,k-1]
        if bytime:
            wait=np.where(hits,ages[:,k-1],1000)
            assert wait.max()<=1000
            p50,p95=np.quantile(wait,[.5,.95])
        else: p50=p95=None
        q50,q95=np.quantile(kth,[.5,.95]) if kth.size else (None,None)
        rows.append(dict(policy=pol,n=len(nn),packets_mean=nn.mean(),packets_median=np.median(nn),cap_k=k,
                         cropped=int((nn<n['full30']).sum()),cap_reached=int(hits.sum()),
                         cap_reached_pct=100*hits.mean(),cap_arrival_p50_ms=q50,cap_arrival_p95_ms=q95,
                         timer_required=int((~hits).sum()) if bytime else None,
                         no_bounded_decision=int((~hits).sum()) if not bytime else 0,
                         all_rows_stop_p50_ms=p50,all_rows_stop_p95_ms=p95))
    return rows


def clip(x,n):
    return np.where(np.arange(30)[None,None,:]<n[:,None,None],x,0)


def probe_logic():
    x=np.zeros((4,3,30),'i4')
    x[:,1,:4]=1
    x[:,2,:4]=50
    x[:,0,:4]=[[0,500,500,1],[0,1001,0,0],[0,0,0,0],[0,1000,0,1]]
    _,n=boundaries(x)
    np.testing.assert_array_equal(n['by1s_30'],[3,1,4,3])
    y=clip(x,n['by1s_30'])
    np.testing.assert_array_equal(y[:,1].sum(1),[3,1,4,3])


def run(month,seed):
    lock=checked_lock()
    d=population(month)
    x,y=d['X'],d['y']
    ages,n=boundaries(x)
    cover=wait_stats(ages,n)
    p,recpath=files(month,seed)
    rec=replay.read(recpath)
    assert rec['predictions_sha256']==replay.sha(p)
    report=[]
    per_class=[]
    stored={}
    for arm in ARMS:
        src=DEST/f'{month}_s{seed}_{arm}.npz'
        meta=src.with_suffix('.json')
        if meta.exists():
            note=replay.read(meta)
            assert note['lock_sha256']==replay.sha(HERE/'confirm_lock.json') and replay.sha(src)==note['sha256']
            with np.load(src) as z: forecasts={pol:z[pol] for pol in POLICY}
        else:
            tic=time.perf_counter()
            model=load_compact(seed) if arm=='representative' else baseline_model(arm,seed)
            with np.load(p) as z: full=pred_from(z,rec,arm).astype('u1')
            forecasts={'full30':full}
            for pol in ('first10','first20','by1s_30'):
                changed=np.flatnonzero(n[pol]<n['full30'])
                pred=full.copy()
                for i in range(0,len(changed),2048):
                    sel=changed[i:i+2048]
                    pred[sel]=predict(model,clip(x[sel],n[pol][sel]))
                forecasts[pol]=pred
            for k in (10,20):
                pol=f'by1s_{k}'
                use=n['by1s_30']>=k
                forecasts[pol]=np.where(use,forecasts[f'first{k}'],forecasts['by1s_30'])
                # The selected input is exactly the same visible prefix. Spot-check a direct model call.
                rng=np.random.default_rng(20261107+seed+k)
                sample=rng.choice(len(y),256,replace=False)
                qa=predict(model,clip(x[sample],n[pol][sample]))
                switches=int((qa!=forecasts[pol][sample]).sum())
                if switches: raise AssertionError((arm,pol,switches))
            tmp=src.with_suffix('.tmp')
            with tmp.open('wb') as out:
                np.savez_compressed(out,id=d['id'],**forecasts)
            os.replace(tmp,src)
            save_json(meta,dict(utc=timestamp(),lock_sha256=replay.sha(HERE/'confirm_lock.json'),
                              sha256=replay.sha(src),seconds=time.perf_counter()-tic,n=len(y)))
        print('cutoffs',month,seed,arm,flush=True)
        for pol in POLICY:
            pred=forecasts[pol]
            result=metrics(y,pred,d['weight'])
            cm=np.asarray(result['cm'])
            den=cm.sum(0)+cm.sum(1)
            f=100*np.divide(2*cm.diagonal(),den,out=np.zeros(20),where=den>0)
            stored[(arm,pol)]=result
            count=lock['representative']['seeds'][str(seed)]['nparams'] if arm=='representative' else COUNTS[arm]
            teacher=stored[('teacher',pol)]['natural']
            gap=teacher-result['natural']
            report.append(dict(month=month,seed=seed,arm=arm,policy=pol,n=len(y),natural=result['natural'],
                               uniform=result['uniform'],accuracy=result['accuracy'],
                               loss_local_vs_full_pp=stored[(arm,'full30')]['natural']-result['natural'],
                               same_budget_teacher_minus_pp=gap,param_ratio=TEACHER_PARAMS/count,
                               both_goals=(gap<=2 and TEACHER_PARAMS/count>=5),switches_vs_full=int((pred!=forecasts['full30']).sum())))
            per_class.extend(dict(month=month,seed=seed,arm=arm,policy=pol,service=name,n=int(cm[i,:].sum()),f1=f[i])
                             for i,name in enumerate(NAMES))
    save_csv(DEST/f'{month}_s{seed}_scores.csv',report)
    save_csv(DEST/f'{month}_s{seed}_services.csv',per_class)
    save_csv(DEST/f'{month}_coverage.csv',cover)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--month',nargs='+',default=['202504','202505'])
    a=p.parse_args()
    setup()
    DEST.mkdir(exist_ok=True)
    probe_logic()
    for m in a.month:
        for s in SEEDS: run(m,s)
