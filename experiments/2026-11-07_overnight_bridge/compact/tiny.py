"""A standalone sub-33k student. No inherited neural or tree weights in the CE arm."""
import argparse
import copy
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import (HERE,Q1,DATA,SEEDS,DEV,replay,array_hash,data_for_fit,dev_sets,metrics,n_params,
                    save_csv,save_json,save_model,setup)
from selection import rank,timestamp

sys.path.insert(0,str(Q1.parent))
from tree import features as phase_features

GROUPS=('phase','size','both')


def transformed(x):
    f=phase_features(x)
    return np.sign(f)*np.log1p(np.abs(f))


class Tiny(nn.Module):
    def __init__(self,group):
        super().__init__()
        assert group in GROUPS
        self.group=group
        self.emb=nn.Embedding(1501,4,padding_idx=0)
        self.hidden=nn.Sequential(nn.Linear(490,48),nn.LayerNorm(48),nn.GELU(),nn.Linear(48,40),nn.LayerNorm(40),
                                  nn.GELU(),nn.Linear(40,20))
        self.register_buffer('mean',torch.zeros(370))
        self.register_buffer('std',torch.ones(370))
        assert n_params(self)<=32956

    def read(self,phase,sizes):
        f=((phase-self.mean)/self.std).clamp(-12,12)
        v=self.emb(sizes).flatten(1)
        if self.group=='size': f=torch.zeros_like(f)
        if self.group=='phase': v=torch.zeros_like(v)
        return self.hidden(torch.cat((f,v),dim=1))

    def forward(self,x):
        return self.read(torch.from_numpy(transformed(x.detach().numpy())),x[:,2].long())


def restore(row,seed):
    entry=row['seeds'][str(seed)]
    cp=HERE/entry['path']
    assert replay.sha(cp)==entry['sha256']
    model=Tiny(row['family'].split('_')[-1])
    model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    return model.eval()


def bank(x):
    feats=torch.empty(len(x),370)
    ss=torch.from_numpy(x[:,2].astype('int32'))
    for i in range(0,len(x),2048):
        f=transformed(x[i:i+2048])
        assert np.isfinite(f).all()
        feats[i:i+len(f)]=torch.from_numpy(f)
    return feats,ss


@torch.no_grad()
def predict_bank(model,features):
    phase,size=features
    return torch.cat([model.read(p,s.long()).argmax(1) for p,s in zip(phase.split(1024),size.split(1024))]).numpy()


def run(seed):
    train,soft=data_for_fit(seed)
    dev=dev_sets()
    tv=bank(train['X'])
    dv={m:bank(d['X']) for m,d in dev.items()}
    y=torch.from_numpy(train['y']).long()
    std,mean=torch.std_mean(tv[0],dim=0,correction=0)
    std=std.clamp_min(.001)
    w=np.empty(len(y),'f4')
    for m in np.unique(train['month']):
        sel=train['month']==m
        cnt=np.bincount(train['y'][sel],minlength=20)
        v=cnt[train['y'][sel]]**(-.75)
        w[sel]=v/v.sum()*(.5 if m==202500 else .5/3)
    weights=torch.from_numpy(w)
    for group in GROUPS:
        for mode in ('ce','kd'):
            file=HERE/'training'/f'tiny_{group}_s{seed}_{mode}.json'
            if file.exists():
                for c in replay.read(file)['candidates']: assert replay.sha(HERE/c['path'])==c['sha256']
                continue
            tic=time.perf_counter()
            torch.manual_seed(20261108+seed)
            model=Tiny(group)
            model.mean.copy_(mean);model.std.copy_(std)
            ema=copy.deepcopy(model).eval().requires_grad_(False)
            opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.001)
            gen=torch.Generator().manual_seed(20261107+seed)
            stream=hashlib.sha256()
            candidates=[]
            for step in range(1,10001):
                opt.param_groups[0]['lr']=.00018+.00162*.5*(1+math.cos(math.pi*(step-1)/10000))
                ids=torch.multinomial(weights,256,replacement=True,generator=gen)
                stream.update(ids.numpy().tobytes())
                logits=model.read(tv[0][ids],tv[1][ids].long())
                ce=F.cross_entropy(logits,y[ids],label_smoothing=.015)
                loss=ce if mode=='ce' else .65*ce+.35*(-soft[ids]*logits.log_softmax(1)).sum(1).mean()
                if not torch.isfinite(loss): raise FloatingPointError((seed,step))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                with torch.no_grad():
                    for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,.015)
                if step not in (3000,6000,10000): continue
                cp=HERE/'checkpoints'/f'tiny_{group}_s{seed}_{mode}_{step}.pt'
                save_model(cp,ema)
                scores={m:metrics(d['y'],predict_bank(ema,dv[m])) for m,d in dev.items()}
                candidates.append(dict(path=str(cp.relative_to(HERE)),sha256=replay.sha(cp),step=step,scores=scores,
                                      nparams=n_params(ema),stream=stream.hexdigest()))
                print('tiny',group,seed,mode,step,[round(scores[m]['natural'],3) for m in DEV],flush=True)
            save_json(file,dict(seed=seed,group=group,mode=mode,protocol_sha256=replay.sha(HERE/'TINY.md'),
                 train_n=len(y),train_ids_sha256=array_hash(train['id']),normalization_sha256=array_hash(torch.stack([mean,std]).numpy()),
                 candidates=candidates,stream=stream.hexdigest(),seconds=time.perf_counter()-tic))


def select():
    ref=replay.read(DATA/'cnn33_selected.json')['scores']
    teacher=replay.read(DATA/'teacher_selected.json')['scores']
    rows=[]
    arms={}
    for group in GROUPS:
        for mode in ('ce','kd'):
            meta={s:replay.read(HERE/'training'/f'tiny_{group}_s{s}_{mode}.json') for s in SEEDS}
            subset=[]
            for i in range(3):
                v={str(s):meta[s]['candidates'][i] for s in SEEDS}
                gaps=[v[str(s)]['scores'][m]['uniform']-100*ref[str(s)][m]['uniform'] for s in SEEDS for m in DEV[:2]]
                hist=[v[str(s)]['scores'][m]['uniform'] for s in SEEDS for m in DEV[:2]]
                rec=[v[str(s)]['scores'][DEV[2]]['natural'] for s in SEEDS]
                teachergap=max(100*teacher[str(s)][DEV[2]]['natural']-r for s,r in zip(SEEDS,rec))
                st=v[str(SEEDS[0])]['step']
                a=dict(family=f'tiny_{group}',setting=f'{mode}_{st}',seeds=v,max_params=max(t['nparams'] for t in v.values()),
                       history_gate=min(gaps)>=-.5,history_min_delta=min(gaps),min_history=min(hist),min_march=min(rec),
                       avg_march=sum(rec)/2,max_march_gap=teachergap,meets_dev_target=teachergap<=2 and min(gaps)>=-.5)
                rows.append(a);subset.append(a)
            arms[f'tiny_{group}_{mode}']=max(subset,key=rank)
            if group=='both': arms[f'tiny_both_{mode}_10000']=subset[-1]
    for s in SEEDS:
        for i in range(3):
            hashes={r['seeds'][str(s)]['stream'] for r in rows if r['seeds'][str(s)]['step']==(3000,6000,10000)[i]}
            assert len(hashes)==1
    arms['tiny_representative']=max(rows,key=rank)
    return rows,arms


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',nargs='+',type=int,default=list(SEEDS));a=p.parse_args()
    setup()
    for seed in a.seed:run(seed)
