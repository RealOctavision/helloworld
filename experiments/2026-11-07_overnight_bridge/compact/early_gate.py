"""Choose one common early-exit policy on development, then replay it on cache-free packet streams."""
import argparse
import itertools

import numpy as np
import torch

from shared import HERE,DEV,SEEDS,replay,metrics,save_csv,save_json,setup,dev_sets
from selection import timestamp
from serve_compact import load
from evaluate import population,OUT,NAMES,checked_lock
from prefix_eval import boundaries,clip

DEST=HERE/'early_gate'
LEVELS=(None,.90,.95,.98,.99,.995,.999)


def bank(model,x,full=None):
    ages,n=boundaries(x)
    seen=n['by1s_30']
    # Byte-identical student input across the replay. Get probabilities only at eligible checkpoints.
    if full is None:
        q=replay.infer(model,clip(x,seen),batch=128)
        full=q.argmax(1).astype('u1')
    ret={'seen':seen,'age10':ages[:,9],'age20':ages[:,19],'age30':ages[:,29],'p30':full}
    for k in (10,20):
        ix=np.flatnonzero(seen>=k)
        threshold=np.full(len(ix),k)
        ret[f'p{k}']=np.zeros(len(seen),'u1')
        ret[f'gap{k}']=np.zeros(len(seen),'f4')
        for i in range(0,len(ix),2048):
            idx=ix[i:i+2048]
            q=replay.infer(model,clip(x[idx],threshold[i:i+len(idx)]),batch=128)
            top=np.partition(q,-2,axis=1)[:,-2:]
            ret[f'p{k}'][idx]=q.argmax(1)
            ret[f'gap{k}'][idx]=top.max(1)-top.min(1)
    return ret


def apply_gate(b,t10,t20):
    seen=b['seen']
    active=np.ones(len(seen),dtype=bool)
    y=b['p30'].copy()
    last=np.zeros(len(seen),dtype=int)
    calls=last.copy()
    exit_stage=last.copy()
    wait=np.where(seen==30,b['age30'],1000)
    for k,t in ((10,t10),(20,t20)):
        if t is None: continue
        use=active&(seen>=k)
        calls[use]+=1
        last[use]=k
        stop=use&(b[f'gap{k}']>=t)
        y[stop]=b[f'p{k}'][stop]
        active[stop]=False
        exit_stage[stop]=k
        wait[stop]=b[f'age{k}'][stop]
    calls+=active&(last!=seen)
    exit_stage[active]=np.where(seen[active]==30,30,1)
    assert np.all((calls>=1)&(calls<=3)) and wait.max()<=1000
    return y,calls,wait,exit_stage


def dev_lock():
    checked_lock()
    path=DEST/'locked.json'
    if path.exists():
        lock=replay.read(path)
        assert lock['confirm_lock_sha256']==replay.sha(HERE/'confirm_lock.json')
        return
    dev=dev_sets()
    per={}
    for s in SEEDS:
        model=load(s)
        for m,d in dev.items():
            b=bank(model,d['X'])
            y=d['y']
            q=metrics(y,b['p30'])
            cm=np.asarray(q['cm'])
            n=cm.sum(1)
            rare=np.argsort(n,kind='stable')[:5]
            baseline=cm.diagonal()/n*100
            for t10,t20 in itertools.product(LEVELS,repeat=2):
                p,c,w,stage=apply_gate(b,t10,t20)
                scr=metrics(y,p)
                conf=np.array(scr['cm'])
                recall=100*conf.diagonal()/n
                per.setdefault((t10,t20),[]).append(dict(seed=s,month=m,t10=t10,t20=t20,
                    natural=scr['natural'],uniform=scr['uniform'],diff_natural=scr['natural']-q['natural'],
                    diff_uniform=scr['uniform']-q['uniform'],lowest_five_recall_diff=min((recall-baseline)[rare]),
                    lowest_five=','.join(NAMES[k] for k in rare),mean_calls=c.mean(),mean_wait_ms=w.mean(),
                    p50_wait_ms=np.median(w),p95_wait_ms=np.quantile(w,.95)))
    candidates=[]
    for key,rows in per.items():
        recent=[r for r in rows if r['month']=='202503']
        allowed=(min(r['diff_natural'] for r in recent)>=-.3 and min(r['diff_uniform'] for r in rows)>=-.4
                 and min(r['lowest_five_recall_diff'] for r in recent)>=-2 and max(r['mean_calls'] for r in recent)<=1.5)
        candidates.append(dict(t10=key[0],t20=key[1],allowed=bool(allowed),
            avg_wait_ms=float(np.mean([r['mean_wait_ms'] for r in recent])),avg_calls=float(np.mean([r['mean_calls'] for r in recent])),
            min_natural=min(r['natural'] for r in recent)))
    chosen=min([r for r in candidates if r['allowed']],key=lambda r:(r['avg_wait_ms'],r['avg_calls'],-r['min_natural']))
    save_csv(DEST/'development.csv',[r for v in per.values() for r in v])
    save_csv(DEST/'candidates.csv',candidates)
    save_json(path,dict(utc=timestamp(),confirm_lock_sha256=replay.sha(HERE/'confirm_lock.json'),
                       protocol_sha256=replay.sha(HERE/'EARLY_GATE.md'),code_sha256=replay.sha(HERE/'early_gate.py'),
                       trials_sha256=replay.sha(DEST/'development.csv'),candidates_sha256=replay.sha(DEST/'candidates.csv'),
                       chosen=chosen,allowed=int(sum(c['allowed'] for c in candidates)),n_candidates=len(candidates)))
    print('early freeze',chosen,flush=True)


def confirm():
    lock=replay.read(DEST/'locked.json')
    assert lock['confirm_lock_sha256']==replay.sha(HERE/'confirm_lock.json') and lock['code_sha256']==replay.sha(HERE/'early_gate.py')
    t10,t20=lock['chosen']['t10'],lock['chosen']['t20']
    import csv
    with (HERE/'deployment/cost.csv').open() as o: costs=list(csv.DictReader(o))
    scores=[]; services=[]
    for m in ('202504','202505'):
        d=population(m)
        for s in SEEDS:
            p=HERE/'prefix'/f'{m}_s{s}_representative.npz'
            meta=replay.read(p.with_suffix('.json'))
            assert meta['sha256']==replay.sha(p)
            with np.load(p) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                full=z['by1s_30']
                f10,f20=z['first10'],z['first20']
            cache=DEST/f'{m}_s{s}_bank.npz'
            receipt=cache.with_suffix('.json')
            if receipt.exists():
                r=replay.read(receipt)
                assert r['sha256']==replay.sha(cache) and r['lock_sha256']==replay.sha(DEST/'locked.json')
                with np.load(cache) as z: b={k:z[k] for k in z.files}
            else:
                b=bank(load(s),d['X'],full)
                np.savez_compressed(cache,**b)
                save_json(receipt,dict(sha256=replay.sha(cache),lock_sha256=replay.sha(DEST/'locked.json'),
                                      source_sha256=meta['sha256']))
            for k,f in ((10,f10),(20,f20)):
                sel=b['seen']>=k
                mism=(b[f'p{k}'][sel]!=f[sel]).sum()
                # Backend's CPU accumulation may differ by batch size. Direct scores are retained for gates.
                if mism>max(1,sel.sum()*1e-4): raise AssertionError((m,s,k,mism))
            cost=float(next(r['single_p50_ms'] for r in costs if r['arm']=='representative' and int(r['seed'])==s))
            ref=metrics(d['y'],full)
            for name,l10,l20 in [('fixed_30_or_1s',None,None),('validation_selected',t10,t20)]:
                pred,calls,wait,stage=apply_gate(b,l10,l20)
                q=metrics(d['y'],pred)
                scores.append(dict(month=m,seed=s,policy=name,t10=l10,t20=l20,n=len(pred),natural=q['natural'],
                     uniform=q['uniform'],accuracy=q['accuracy'],natural_diff_pp=q['natural']-ref['natural'],
                     mean_calls=calls.mean(),p50_calls=np.median(calls),p95_calls=np.quantile(calls,.95),
                     mean_wait_ms=wait.mean(),p50_wait_ms=np.median(wait),p95_wait_ms=np.quantile(wait,.95),
                     estimated_mean_model_ms=calls.mean()*cost,estimated_mean_wait_plus_compute_ms=wait.mean()+calls.mean()*cost,
                     exit10=int((stage==10).sum()),exit20=int((stage==20).sum()),cap30=int((stage==30).sum()),timer=int((stage==1).sum())))
                cm=np.asarray(q['cm'])
                rc=np.array(ref['cm'])
                for i,c in enumerate(NAMES):
                    choose=d['y']==i
                    services.append(dict(month=m,seed=s,policy=name,service=c,n=int(choose.sum()),
                      recall=100*cm[i,i]/cm[i].sum(),f1=200*cm[i,i]/(cm[i].sum()+cm[:,i].sum()),
                      recall_diff=100*(cm[i,i]-rc[i,i])/cm[i].sum(),mean_calls=calls[choose].mean(),
                      mean_wait_ms=wait[choose].mean(),exit10=int((choose&(stage==10)).sum()),exit20=int((choose&(stage==20)).sum()),
                      timer=int((choose&(stage==1)).sum()),cap30=int((choose&(stage==30)).sum())))
            print('early confirm',m,s,flush=True)
    save_csv(DEST/'scores.csv',scores)
    save_csv(DEST/'services.csv',services)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['lock','confirm']);a=p.parse_args()
    setup();DEST.mkdir(exist_ok=True)
    dev_lock() if a.stage=='lock' else confirm()
