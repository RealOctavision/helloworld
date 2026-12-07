"""Conditional frozen-student tap/packet-stat readout. The main model runs once per call."""
import argparse
import copy
import hashlib
import importlib.util
import math
import os
import time
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import (HERE,Q1,SEEDS,DEV,array_hash,data_for_fit,dev_sets,metrics,n_params,replay,
                    save_json,setup)
from selection import checkpoint

sys.path.insert(0,str(Q1.parent))
from tree import features as phase_features

GROUPS=("phase","tap","both")
DIMS=(20,192+320,370)
DIM=sum(DIMS)


def restored_core(row,seed):
    spec=importlib.util.spec_from_file_location("mixed20_compact_training",HERE/"train.py")
    training=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    entry=row["seeds"][str(seed)]
    p=checkpoint(entry)
    assert replay.sha(p)==entry["sha256"]
    model=training.initial_model(row["family"],seed)
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    assert n_params(model)==entry["nparams"]
    return model.eval()


class ResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIM,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,64),
                               nn.LayerNorm(64),nn.GELU(),nn.Linear(64,20))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)


class WithReadout(nn.Module):
    def __init__(self,backbone,group):
        super().__init__()
        self.backbone=backbone.requires_grad_(False).eval()
        channels=backbone.readout.project.in_channels
        gen=torch.Generator().manual_seed(20261107+channels)
        proj=torch.linalg.qr(torch.randn(channels,32,generator=gen),mode="reduced")[0].T.contiguous()
        self.register_buffer("projection",proj)
        self.register_buffer("mean",torch.zeros(DIM))
        self.register_buffer("std",torch.ones(DIM))
        self.register_buffer("gate",torch.ones(DIM))
        if group=="phase": self.gate[20:532]=0
        if group=="tap": self.gate[532:]=0
        if group not in GROUPS: raise ValueError(group)
        self.group=group
        self.head=ResidualHead()
        self.scale=1.

    @torch.no_grad()
    def extract(self,x):
        taps=[]
        def capture(_,inputs,output):
            h=inputs[0]
            taps.extend(((self.projection @ F.adaptive_avg_pool1d(h,6)).flatten(1),
                         F.adaptive_avg_pool1d(output,4).flatten(1),output.amax(-1)))
        handle=self.backbone.readout.project.register_forward_hook(capture)
        try: logits=self.backbone(x)
        finally: handle.remove()
        raw=torch.from_numpy(phase_features(x.detach().numpy()))
        f=torch.cat([logits,*taps,raw],dim=1)
        if f.shape[1]!=DIM: raise ValueError(tuple(f.shape))
        return f

    def read(self,f):
        a=((f-self.mean)/self.std).clamp(-12,12)*self.gate
        return f[:,:20]+self.scale*self.head.net(a)

    def forward(self,x):
        return self.read(self.extract(x))


def export_head(model,p):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(".tmp")
    torch.save({k:v for k,v in model.state_dict().items() if not k.startswith("backbone.")},tmp)
    os.replace(tmp,p)


def restore(row,seed):
    src=replay.read(HERE/"core_lock.json")["representative"]
    obj=WithReadout(restored_core(src,seed),row["family"].split("_")[-1])
    entry=row["seeds"][str(seed)]
    assert src["seeds"][str(seed)]["sha256"]==entry["backbone_sha256"]
    cp=checkpoint(entry)
    assert replay.sha(cp)==entry["sha256"]
    d=torch.load(cp,map_location="cpu",weights_only=True)
    obj.load_state_dict({**obj.state_dict(),**d},strict=True)
    obj.scale=entry["scale"]
    return obj.eval()


def vectorize(model,x,path):
    # Transient arrays streamed to disk so the two seed jobs can share the host.
    dest=np.lib.format.open_memmap(path,dtype="float32",shape=(len(x),DIM),mode="w+")
    for i in range(0,len(x),128):
        f=model.extract(torch.as_tensor(x[i:i+128],dtype=torch.float32))
        assert torch.isfinite(f).all()
        dest[i:i+len(f)]=f.numpy()
    dest.flush()
    return torch.from_numpy(dest)


def normalize_from_training(features):
    s=torch.zeros(DIM,dtype=torch.float64)
    ss=torch.zeros_like(s)
    for chunk in features.split(1024):
        c=chunk.double()
        s+=c.sum(0)
        ss+=c.square().sum(0)
    mean=s/len(features)
    std=(ss/len(features)-mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)
    return mean.float(),std.float()


@torch.no_grad()
def dev_eval(model,devvec,dev):
    out={}
    for month,f in devvec.items():
        ids=torch.cat([model.read(t).argmax(1) for t in f.split(1024)]).numpy()
        out[month]=metrics(dev[month]["y"],ids)
    return out


def fit_one(seed,group,mode,train,soft,v,devvec,dev,source,stats):
    path=HERE/"training"/f"residual_{group}_s{seed}_{mode}.json"
    if path.exists():
        r=replay.read(path)
        for e in r['candidates']: assert replay.sha(checkpoint(e))==e['sha256']
        return
    tic=time.perf_counter()
    torch.manual_seed(seed+20261107)
    model=WithReadout(restored_core(source,seed),group)
    model.mean.copy_(stats[0])
    model.std.copy_(stats[1])
    ema=copy.deepcopy(model.head)
    opt=torch.optim.AdamW(model.head.parameters(),lr=.001,weight_decay=.001)
    y=torch.from_numpy(train['y']).long()
    w=np.empty(len(y),'f4')
    for m in np.unique(train['month']):
        choose=train['month']==m
        counts=np.bincount(train['y'][choose],minlength=20)
        weighted=counts[train['y'][choose]]**-.75
        w[choose]=weighted/weighted.sum()*(.5 if m==202500 else .5/3)
    weights=torch.from_numpy(w)
    gen=torch.Generator().manual_seed(20261107+seed)
    stream=hashlib.sha256()
    candidates=[]
    for step in range(1,4001):
        rate=.0001+.0009*.5*(1+math.cos(math.pi*(step-1)/4000))
        for group_par in opt.param_groups: group_par["lr"]=rate
        ids=torch.multinomial(weights,256,replacement=True,generator=gen)
        stream.update(ids.numpy().tobytes())
        logits=model.read(v[ids])
        hard=F.cross_entropy(logits,y[ids],label_smoothing=.015)
        loss=hard if mode=="ce" else .65*hard+.35*(-soft[ids]*logits.log_softmax(1)).sum(1).mean()
        if not torch.isfinite(loss): raise FloatingPointError((seed,group,step))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.head.parameters()): a.lerp_(b,.02)
        if step not in (2000,4000): continue
        live=model.head
        model.head=ema
        cp=HERE/"checkpoints"/f"residual_{group}_s{seed}_{mode}_{step}.pt"
        export_head(model,cp)
        for scale in (.5,1.):
            model.scale=scale
            scores=dev_eval(model,devvec,dev)
            print("residual",group,seed,mode,step,scale,[round(scores[m]['natural'],3) for m in DEV],flush=True)
            candidates.append(dict(path=str(cp.relative_to(HERE)),sha256=replay.sha(cp),scale=scale,
                step=step,scores=scores,stream=stream.hexdigest(),backbone_sha256=source["seeds"][str(seed)]["sha256"]))
        model.scale=1.
        model.head=live
    save_json(path,dict(group=group,seed=seed,mode=mode,nparams=n_params(model),train_n=len(y),
                        train_ids_sha256=array_hash(train["id"]),train_stream=stream.hexdigest(),
                        source_sha256=replay.sha(HERE/"core_lock.json"),policy_sha256=replay.sha(HERE/"ESCALATION.md"),
                        train_stats_sha256=array_hash(torch.stack(stats).numpy()),candidates=candidates,
                        seconds=time.perf_counter()-tic))


def run(seed):
    gate=replay.read(HERE/"core_lock.json")
    if not gate["escalate"]: return
    group="both"
    source=gate["representative"]
    model=WithReadout(restored_core(source,seed),group).eval()
    train,target=data_for_fit(seed)
    dev=dev_sets()
    cache=HERE/".tmp_features"
    cache.mkdir(exist_ok=True)
    path=cache/f"train_{seed}.npy"
    v=vectorize(model,train["X"],path)
    dev_paths={m:cache/f"dev_{m}_{seed}.npy" for m in DEV}
    devvec={m:vectorize(model,dev[m]["X"],dev_paths[m]) for m in DEV}
    stats=normalize_from_training(v)
    for g in GROUPS:
        for mode in ("ce","kd"): fit_one(seed,g,mode,train,target,v,devvec,dev,source,stats)
    del v,devvec
    # These are private inputs duplicated from the retained canonical sources. Remove our transient copies.
    for p in [path,*dev_paths.values()]: p.unlink()


def trials():
    result=[]
    for group in GROUPS:
        pairs={}
        seed_hash={}
        for s in SEEDS:
            for mode in ("ce","kd"):
                meta=replay.read(HERE/"training"/f"residual_{group}_s{s}_{mode}.json")
                if s not in seed_hash: seed_hash[s]=meta["train_stream"]
                assert seed_hash[s]==meta['train_stream']
                for c in meta["candidates"]:
                    assert replay.sha(checkpoint(c))==c['sha256']
                    k=f'{mode}_{c["step"]}_s{int(c["scale"]*100)}'
                    pairs.setdefault(k,{})[str(s)]={**c,"nparams":meta["nparams"]}
        result.extend(dict(family=f'residual_{group}',setting=k,seeds=pp) for k,pp in pairs.items())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",nargs="+",type=int,default=list(SEEDS))
    a=p.parse_args()
    setup()
    for s in a.seed: run(s)
