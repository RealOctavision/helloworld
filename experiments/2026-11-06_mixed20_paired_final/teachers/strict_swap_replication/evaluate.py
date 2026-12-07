"""Replay selected February checkpoints and read locked classifiers on full school months."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fit import ARMS, HERE, INPUTS, evaluate, read_input, sha, write_json
from model import load_run
from prepare import CAMPAIGN, FACTORIAL, NEW, SEEDS, strict
sys.path.insert(0,str(CAMPAIGN/'evaluation'))
from readout import MONTHS, PREP, arr_sha, full_meta
from summarize import NAMES, scores, write_csv

PRED=HERE/'predictions'
PAIRS=(('strict','M2'),('B_strictKD','B_oldKD'),('B_strictInKD','B_oldKD'),('B_strictKD','B_strictInKD'))


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def lock():
    target=read(HERE/'target_lock.json')
    assert target['protocol_sha256']==sha(HERE/'protocol.json')
    valid=read_input(INPUTS/'google_included20_validation.npz');checks={}
    x=torch.from_numpy(valid['X']).float();y=torch.from_numpy(valid['y']).long()
    for s in SEEDS:
        with np.load(HERE/'weights'/f's{s}.npz') as w:
            assert arr_sha(w['id'])==target['models'][str(s)]['train_ids_sha256']
        assert sha(HERE/'weights'/f's{s}.npz')==target['models'][str(s)]['weights_sha256']
        for a in ARMS:
            key=f'{a}_s{s}';path=HERE/'runs'/key
            m=read(path/'metrics.json');h=read(path/'history.json')
            assert len(h)==50 and m['steps']==1600 and m['parameters']==49308
            assert m['protocol_sha256']==target['protocol_sha256'] and m['target']['sha256']==target['models'][str(s)]['targets'][a]['file_sha256']
            assert m['target']['probabilities_sha256']==target['models'][str(s)]['targets'][a]['probs_sha256']
            assert m['train_ids_sha256']==target['models'][str(s)]['train_ids_sha256']
            assert m['validation_ids_sha256']==target['models'][str(s)]['validation_ids_sha256']
            assert m['selection']==max(h,key=lambda row:(row['macro_f1'],-row['ce'],-row['epoch']))
            result=evaluate(load_run(path),x,y)
            assert all(abs(v-m['selection'][k])<1e-7 for k,v in result.items())
            baseline=read(FACTORIAL/'runs'/f'B_oldKD_s{s}'/'metrics.json')
            for k in ('initial_state_sha256','batch_order_sha256','parameters','steps','train_ids_sha256','validation_ids_sha256'):
                assert m[k]==baseline[k]
            checks[key]=dict(checkpoint=sha(path/'best.pt'),epoch=m['selected_epoch'],val_f1=result['macro_f1'],
                             matched_B_oldKD_metrics=sha(FACTORIAL/'runs'/f'B_oldKD_s{s}'/'metrics.json'))
    write_json(HERE/'student_lock.json',dict(models=checks,target_lock_sha256=sha(HERE/'target_lock.json'),
          comparison_school_rows=['202504','202505'],matched_baseline_ids_order_init=True))


@torch.inference_mode()
def infer():
    selected=read(HERE/'student_lock.json');p=read(HERE/'target_lock.json')
    assert selected['target_lock_sha256']==sha(HERE/'target_lock.json') and len(selected['models'])==10
    encoder=strict.public_encoder(); teachers={};students={}
    for s in SEEDS:
        src=HERE/'weights'/f's{s}.npz'
        assert sha(src)==p['models'][str(s)]['weights_sha256']
        with np.load(src) as f: teachers[s]=strict.StrictTeacher(f['support'],f['y'],f['coef'],f['bias'],f['id'])
        for a in ARMS:
            key=f'{a}_s{s}'; modeldir=HERE/'runs'/key
            assert sha(modeldir/'best.pt')==selected['models'][key]['checkpoint']
            students[a,s]=load_run(modeldir)
    PRED.mkdir(exist_ok=True)
    for tag in MONTHS:
        meta=full_meta(tag);src=PREP/f'evaluation_{tag}.npz'
        with np.load(src) as f:x=f['X']
        n=len(x);print('READING',tag,n,flush=True)
        outs={(a,s):np.empty(n,dtype='u1') for a in ('strict',*ARMS) for s in SEEDS}
        for i in range(0,n,512):
            z=strict.features(encoder,x[i:i+512]); xb=torch.from_numpy(x[i:i+512]).float()
            for s in SEEDS:
                prob=teachers[s].predict(z)
                assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=2e-6)
                outs['strict',s][i:i+len(z)]=prob.argmax(1)
                for a in ARMS:
                    logits=torch.cat([students[a,s](v) for v in xb.split(256)])
                    assert logits.shape==(len(z),20) and logits.isfinite().all()
                    outs[a,s][i:i+len(z)]=logits.argmax(1).numpy()
        for (a,s),pred in outs.items():
            dst=PRED/f'{a}_s{s}_{tag}.npy'
            np.save(dst,pred,allow_pickle=False)
            key=f'{a}_s{s}'
            checkpoint=(p['models'][str(s)]['weights_sha256'] if a=='strict' else selected['models'][key]['checkpoint'])
            write_json(dst.with_suffix('.json'),dict(sha256=sha(dst),checkpoint=checkpoint,source=src.name,
                      id_sha256=arr_sha(meta['id']),y_sha256=arr_sha(meta['y']),lock_sha256=sha(HERE/'student_lock.json')))
        print('SCORED',tag,flush=True)


def prediction(a,s,tag,meta):
    if a=='M2':
        dst=NEW/'readout/predictions'/f'M2_s{s}_{tag}.npy'
        rec=read(dst.with_suffix('.json'));expected=rec['pred_sha256']
        assert rec['checkpoint_sha256']==sha(NEW/f'teachers/s{s}/best.pt') and rec['lock_sha256']==sha(NEW/'lock.json')
    elif a=='B_oldKD':
        dst=FACTORIAL/'predictions'/f'B_oldKD_s{s}_{tag}.npy'
        rec=read(dst.with_suffix('.json'));expected=rec['sha256']
        assert rec['lock_sha256']==sha(FACTORIAL/'lock.json')
        assert rec['checkpoint']==sha(FACTORIAL/'runs'/f'B_oldKD_s{s}'/'best.pt')
    else:
        dst=PRED/f'{a}_s{s}_{tag}.npy'
        rec=read(dst.with_suffix('.json'));expected=rec['sha256']
        assert rec['lock_sha256']==sha(HERE/'student_lock.json')
    assert rec['id_sha256']==arr_sha(meta['id']) and rec['y_sha256']==arr_sha(meta['y']) and sha(dst)==expected
    val=np.load(dst);assert val.shape==meta['y'].shape and np.all((val>=0)&(val<20))
    return val


def summarize():
    rows=[];effects=[];means=[];kpi=[]
    for tag in MONTHS:
        meta=full_meta(tag);y=meta['y'].astype(int)
        days,di=np.unique(meta['day'],return_inverse=True)
        rng=np.random.default_rng(20261107+int(tag))
        day_draw=rng.multinomial(len(days),np.full(len(days),1/len(days)),2000)
        seed_draw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
        point={};boot={}
        for a in ('M2','strict','B_oldKD',*ARMS):
            for s in SEEDS:
                guess=prediction(a,s,tag,meta)
                cm=np.bincount(di*400+y*20+guess,minlength=len(days)*400).reshape(-1,20,20)
                point[a,s]=scores(cm.sum(0))*100
                boot[a,s]=scores((day_draw@cm.reshape(-1,400)).reshape(-1,20,20))*100
                rows.append(dict(month=tag,arm=a,seed=s,rows=len(y),**dict(zip(NAMES,point[a,s]))))
            means.append(dict(month=tag,arm=a,rows=len(y),**dict(zip(NAMES,np.mean([point[a,s] for s in SEEDS],axis=0)))))
        for left,right in PAIRS:
            delta=np.stack([point[left,s]-point[right,s] for s in SEEDS]);sample=np.stack([boot[left,s]-boot[right,s] for s in SEEDS]);q=np.quantile((sample*seed_draw).sum(0),[.025,.975],axis=0)
            for j,metric in enumerate(NAMES):
                effects.append(dict(month=tag,arm=left,reference=right,metric=metric,difference_pp=delta[:,j].mean(),
                    positive_seeds=int((delta[:,j]>0).sum()),seed_deltas='/'.join(f'{d:.6f}' for d in delta[:,j]),
                    seed_date_low=q[0,j],seed_date_high=q[1,j]))
        for s in SEEDS:
            for a in ('B_oldKD',*ARMS):
                gap=point['M2',s][0]-point[a,s][0]
                kpi.append(dict(month=tag,seed=s,arm=a,M2_pp_gap=gap,strict_pp_gap=point['strict',s][0]-point[a,s][0],
                                M2_parameter_ratio=695593/49308,meets_both=gap<=2))
    for name,tab in (('per_seed',rows),('effects',effects),('summary',means),('school_kpi',kpi)):
        write_csv(HERE/f'{name}.csv',tab)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('lock','infer','summarize'));args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=1):
        {'lock':lock,'infer':infer,'summarize':summarize}[args.stage]()
