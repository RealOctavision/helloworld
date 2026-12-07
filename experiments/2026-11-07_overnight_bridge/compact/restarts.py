"""Cross five optimizer seeds with two *fixed* teacher/data seeds. No further selection."""
import argparse
import copy
import math
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from shared import (HERE,SEEDS,replay,data_for_fit,blend_state,n_params,metrics,save_csv,save_json,setup)
from selection import timestamp,MONTHS,TEACHER_PARAMS,checkpoint
from serve_compact import load
from evaluate import checked_lock,population,predict,files,pred_from
from residual import WithReadout,vectorize,restored_core

OUT=HERE/'restarts'
OPT_SEEDS=(301,302,303,304,305)


def init_core(family,seed):
    if family=='prefix2': return replay.student('mixed20',seed,'prefix2')
    from lowrank import load_initial
    return load_initial(family,seed)


def train_core(row,data_seed,opt_seed,train,soft):
    family=row['family']
    mode,steps,frac=row['setting'].split('_')
    steps=int(steps); fraction=int(frac[1:])/100
    old=init_core(family,data_seed).eval()
    initial=copy.deepcopy(old.state_dict())
    model=copy.deepcopy(old).requires_grad_(True)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    rates=[.00006,.0002] if family=='prefix2' else [.00018,.00035]
    torch.manual_seed(opt_seed+20261105)
    g=torch.Generator().manual_seed(opt_seed+20261105)
    rd=list(model.readout.parameters())
    ids={id(p) for p in rd}
    enc=[p for p in model.parameters() if id(p) not in ids]
    opt=torch.optim.AdamW([{'params':enc,'lr':rates[0]},{'params':rd,'lr':rates[1]}],weight_decay=.0005)
    x,y=torch.from_numpy(train['X']),torch.from_numpy(train['y']).long()
    weights=replay.sample_weights(train)
    for j in range(1,steps+1):
        for grp,lr in zip(opt.param_groups,rates):grp['lr']=lr*(.25+.75*.5*(1+math.cos(math.pi*(j-1)/3000)))
        i=torch.multinomial(weights,128,replacement=True,generator=g)
        b=x[i].clone()
        if j%2:
            v=torch.randint(-8,9,b[:,2].shape,generator=g)
            b[:,2]=torch.where(b[:,1]!=0,(b[:,2]+v).clamp(1,1500),0)
        model.train()
        z=model(b)
        ce=F.cross_entropy(z,y[i],label_smoothing=.015)
        loss=ce if mode=='ce' else .65*ce+.35*(-soft[i]*z.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,.02)
            for a,b in zip(ema.buffers(),model.buffers()): a.copy_(b)
    ema.load_state_dict(blend_state(initial,ema.state_dict(),fraction))
    return ema.eval()


def train_res(row,data_seed,opt_seed,train,soft,vec,base):
    group=row['family'].split('_')[-1]
    mode,steps,scale=row['setting'].split('_')
    steps=int(steps)
    scale=int(scale[1:])/100
    source=replay.read(HERE/'core_lock.json')['representative']
    torch.manual_seed(opt_seed+20261107)
    model=WithReadout(restored_core(source,data_seed),group)
    model.mean.copy_(base.mean);model.std.copy_(base.std)
    ema=copy.deepcopy(model.head)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.001,weight_decay=.001)
    y=torch.from_numpy(train['y']).long()
    w=np.empty(len(y),'f4')
    for month in np.unique(train['month']):
        sel=train['month']==month
        cnt=np.bincount(train['y'][sel],minlength=20)
        val=cnt[train['y'][sel]]**-.75
        w[sel]=val/val.sum()*(.5 if month==202500 else .5/3)
    weights=torch.from_numpy(w)
    g=torch.Generator().manual_seed(opt_seed+20261107)
    for j in range(1,steps+1):
        opt.param_groups[0]['lr']=.0001+.0009*.5*(1+math.cos(math.pi*(j-1)/4000))
        i=torch.multinomial(weights,256,replacement=True,generator=g)
        z=model.read(vec[i])
        ce=F.cross_entropy(z,y[i],label_smoothing=.015)
        loss=ce if mode=='ce' else .65*ce+.35*(-soft[i]*z.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.head.parameters()):a.lerp_(b,.02)
    model.head=ema;model.scale=scale
    return model.eval()


def paths(s,r):
    return OUT/f'model_teacher{s}_optim{r}.pt',OUT/f'fit_teacher{s}_optim{r}.json'


def fit():
    lock=checked_lock(); row=lock['representative']
    if row['setting']=='initial':
        save_json(OUT/'no_training.json',dict(reason='frozen untrained final candidate',source=replay.sha(HERE/'confirm_lock.json')))
        return
    for s in SEEDS:
        primary=load(s)
        train,soft=data_for_fit(s)
        is_res=row['family'].startswith('residual_')
        transient=OUT/f'.features_s{s}.npy'
        vec=vectorize(primary,train['X'],transient) if is_res else None
        for r in OPT_SEEDS:
            cp,rec=paths(s,r)
            if rec.exists():
                prev=replay.read(rec)
                assert prev['protocol_sha256']==replay.sha(HERE/'RESTART.md')
                if s!=r: assert replay.sha(cp)==prev['state_sha256']
                continue
            tic=time.perf_counter()
            model=(train_res(row,s,r,train,soft,vec,primary) if is_res else train_core(row,s,r,train,soft))
            if s==r:
                dif=[]
                for k,v in model.state_dict().items():
                    exp=primary.state_dict()[k]
                    dif.append(float((v.double()-exp.double()).abs().max()))
                err=max(dif)
                if err>3e-6: raise RuntimeError(f'restart replay mismatch for {s}, max weight discrepancy {err}')
                sha=row['seeds'][str(s)]['sha256']
            else:
                err=None
                tmp=cp.with_suffix('.tmp')
                torch.save(model.state_dict(),tmp);os.replace(tmp,cp)
                sha=replay.sha(cp)
            save_json(rec,dict(data_teacher_seed=s,optimizer_seed=r,state_sha256=sha,seconds=time.perf_counter()-tic,
                original_replay_max_weight_error=err,selection_sha256=replay.sha(HERE/'confirm_lock.json'),
                protocol_sha256=replay.sha(HERE/'RESTART.md'),code_sha256=replay.sha(HERE/'restarts.py')))
            print('restart fit',s,r,err,flush=True)
        if vec is not None:
            del vec
            transient.unlink()


def confirm():
    lock=checked_lock()
    if (OUT/'no_training.json').exists():return
    rows=[]
    for m in MONTHS:
        d=population(m)
        for s in SEEDS:
            archive,meta=files(m,s)
            note=replay.read(meta)
            assert note['predictions_sha256']==replay.sha(archive)
            with np.load(archive) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                teach=pred_from(z,note,'teacher')
                old=pred_from(z,note,'representative')
            teacher=metrics(d['y'],teach,d['weight'])['natural']
            for r in OPT_SEEDS:
                cp,rec=paths(s,r)
                fitrec=replay.read(rec)
                assert fitrec['code_sha256']==replay.sha(HERE/'restarts.py')
                model=load(s)
                if r==s: pred=old
                else:
                    assert fitrec['state_sha256']==replay.sha(cp)
                    model.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu'))
                    pred=predict(model,d['X'])
                p=OUT/f'{m}_teacher{s}_optim{r}.npz'
                np.savez_compressed(p,id=d['id'],prediction=pred.astype('u1'))
                q=metrics(d['y'],pred,d['weight']);ratio=TEACHER_PARAMS/n_params(model)
                rows.append(dict(month=m,data_teacher_seed=s,optimizer_seed=r,n=len(d['y']),natural=q['natural'],
                     uniform=q['uniform'],accuracy=q['accuracy'],teacher_gap_pp=teacher-q['natural'],parameter_ratio=ratio,
                     both_goals=ratio>=5 and teacher-q['natural']<=2,reference_combo=(r==s),prediction_sha256=replay.sha(p)))
                print('restart confirm',m,s,r,round(q['natural'],3),flush=True)
    save_csv(OUT/'scores.csv',rows)
    save_json(OUT/'receipt.json',dict(utc=timestamp(),scores_sha256=replay.sha(OUT/'scores.csv'),
                                     selection_sha256=replay.sha(HERE/'confirm_lock.json'),n=len(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','confirm']);a=p.parse_args()
    setup();OUT.mkdir(exist_ok=True)
    fit() if a.stage=='fit' else confirm()
