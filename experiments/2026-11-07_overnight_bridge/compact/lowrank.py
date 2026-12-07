"""Fit-data response-preserving compression of the deployed multimonth three-block CNN."""
import copy
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import HERE, ROOT, Q1, RESEARCH, array_hash, data_for_fit, n_params, replay, save_json, save_model

sys.path.insert(0, str(RESEARCH/"factorized_control"))
from factor_model import Pair, layers, window
sys.path.insert(0, str(Q1.parent))
from common import Readout

SPECS = [(name, cin, cout, k) for name, cin, cout, k in layers() if int(name[1]) < 3]
BUDGET = {"rank227":227592, "rank139":139118}


class LowRankPrefix(nn.Module):
    def __init__(self, ranks, ipt_len=200):
        super().__init__()
        self.ranks=dict(ranks)
        self.packet_ipt=nn.Embedding(200,10,padding_idx=0)
        self.packet_size=nn.Embedding(1501,10,padding_idx=0)
        self.size_up=nn.Linear(10,20,bias=False)
        self.register_buffer("ipt_bins",torch.zeros(ipt_len))
        self.parts=nn.ModuleDict({n:Pair(i,o,k,ranks[n]) for n,i,o,k in SPECS})
        self.readout=Readout(384,20)

    def embed(self,x):
        t=self.packet_ipt(torch.bucketize(x[:,0].contiguous(),self.ipt_bins))
        direction=x[:,1,:,None]
        size=self.size_up(self.packet_size(x[:,2].long()))
        return torch.cat((t,(direction>0).float(),(direction<0).float(),size),dim=-1)

    def forward(self,x):
        h=self.embed(x)
        for i in range(3):
            skip=self.parts[f"b{i}_skip"](h)
            y=F.relu(self.parts[f"b{i}_one"](h))
            y=F.relu(self.parts[f"b{i}_wide"](y))
            h=F.relu(skip+self.parts[f"b{i}_out"](y))
        return self.readout(h.transpose(1,2))


def collect(parent,x):
    outputs={n:[] for n,*_ in SPECS}
    hooks=[]
    def hook(name):
        def save(module, inputs, output):
            outputs[name].append(output.transpose(1,2).contiguous().clone())
        return save
    for i,b in enumerate(parent.encoder.cnn_ppi):
        for suffix,mod in (("skip",b.downsample[2]),("one",b.norm1),("wide",b.norm2),("out",b.norm3)):
            hooks.append(mod.register_forward_hook(hook(f"b{i}_{suffix}")))
    try:
        pred=torch.cat([parent(v) for v in x.split(32)])
    finally:
        for h in hooks: h.remove()
    return {n:torch.cat(a) for n,a in outputs.items()},pred


def choose_ranks(targets, budget):
    ranks={n:4 for n,*_ in SPECS}
    count=n_params(LowRankPrefix(ranks))
    basis, spec={},{}
    for name, *_ in SPECS:
        y=targets[name].flatten(0,1).double()
        y-=y.mean(0)
        ev,u=torch.linalg.eigh(y.T@y)
        ev=ev.flip(0).clamp_min(0)
        spec[name]=(ev/ev.sum().clamp_min(1e-20)).tolist()
        basis[name]=u.flip(1)
    while True:
        choices=[]
        for n,i,o,k in SPECS:
            cost=i*k+o
            if count+cost<=budget and ranks[n]<min(i*k,o):
                choices.append((spec[n][ranks[n]]/cost,n,cost))
        if not choices: break
        _,name,cost=max(choices)
        ranks[name]+=1
        count+=cost
    return ranks, basis, count, {n:sum(spec[n][:r]) for n,r in ranks.items()}


@torch.no_grad()
def calibrate(family, seed, train):
    parent=replay.Student("mixed20",seed,"prefix3").model.eval()
    rng=np.random.default_rng(20261107+seed)
    y=train["y"]
    idx=np.concatenate([rng.choice(np.flatnonzero(y==i),32,replace=False) for i in range(20)])
    raw=torch.as_tensor(train["X"][idx],dtype=torch.float32)
    targets,logits=collect(parent,raw)
    ranks,basis,count,retained=choose_ranks(targets,BUDGET[family])
    model=LowRankPrefix(ranks,len(parent.encoder.ipt_bins))
    assert n_params(model)==count<=BUDGET[family]
    model.ipt_bins.copy_(parent.encoder.ipt_bins)
    model.packet_ipt.weight.copy_(parent.encoder.packet_ipt_nn_embedding.weight)
    model.readout.load_state_dict(parent.readout.state_dict())
    emb=parent.encoder.packet_size_nn_embedding.weight.double()
    freq=np.bincount(train["X"][:,2].astype("int32").ravel(),minlength=1501)+1
    _,_,vt=torch.linalg.svd(emb*torch.from_numpy(freq).sqrt()[:,None],full_matrices=False)
    model.packet_size.weight.copy_((emb@vt[:10].T).float())
    model.size_up.weight.copy_(vt[:10].T.float())
    def fit(n,x):
        layer=model.parts[n]
        a=window(x,layer.k).flatten(0,1).double()
        response=targets.pop(n).flatten(0,1).double()
        am,ym=a.mean(0),response.mean(0)
        a-=am
        proj=basis[n][:,:ranks[n]]
        cov=a.T@a
        cov.diagonal().add_(.001*cov.diagonal().mean().clamp_min(1e-12))
        coeff=torch.linalg.solve(cov,a.T@((response-ym)@proj))
        layer.first.weight.copy_(coeff.T.float())
        layer.last.weight.copy_(proj.float())
        layer.last.bias.copy_((ym-(am@coeff)@proj.T).float())
        return layer(x)
    h=model.embed(raw)
    for i in range(3):
        skip=fit(f"b{i}_skip",h)
        v=F.relu(fit(f"b{i}_one",h))
        v=F.relu(fit(f"b{i}_wide",v))
        h=F.relu(skip+fit(f"b{i}_out",v))
    model.eval()
    check=model(raw)
    assert torch.isfinite(check).all()
    return model,dict(seed=seed,ranks=ranks,capacity=n_params(model),budget=BUDGET[family],
                      calibration_n=len(idx),calibration_id_sha256=array_hash(train["id"][idx]),
                      calibration_rmse=(check-logits).square().mean().sqrt().item(),
                      calibration_agreement=(check.argmax(1)==logits.argmax(1)).float().mean().item(),
                      response_energy=retained)


def load_initial(family,seed,train=None):
    cp=HERE/"checkpoints"/f"{family}_s{seed}_initial.pt"
    config=cp.with_suffix(".json")
    if config.exists():
        data=json.loads(config.read_text())
        assert cp.exists() and replay.sha(cp)==data["sha256"]
        m=LowRankPrefix(data["ranks"])
        m.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True))
        return m.eval()
    if train is None: raise FileNotFoundError(cp)
    model,data=calibrate(family,seed,train)
    save_model(cp,model)
    save_json(config,dict(**data,sha256=replay.sha(cp),protocol_sha256=replay.sha(HERE/"PROTOCOL.md")))
    return model.eval()
