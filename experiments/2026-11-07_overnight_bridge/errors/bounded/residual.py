"""Small score correction learned from label-balanced, time-stratified batches."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from assets import CLASSES, TARGETS, floats
from models import N, OUTSIDE, logq
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCOPES=("old","expanded")
FEATURES=("q","packet")
MIX=(0.5,1.0)
GAMMA=(0.,0.25,0.5,0.75)
GATE_PRIOR=(0.,0.25)
# score gaps (nats) to remove an old target and to add a missed target. 99 means never.
TRADES=((99.,99.),(99.,1.),(99.,0.),(4.,1.),(4.,0.),(2.,1.),(2.,0.5),(2.,0.),
        (1.,1.),(1.,0.5),(1.,0.),(0.,0.),(2.,99.))
STEPS=1800
BATCH=400


class Corrector(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.GELU(),
                               nn.Dropout(0.12),nn.Linear(96,96),nn.LayerNorm(96),nn.GELU(),
                               nn.Dropout(0.10),nn.Linear(96,N))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,x): return self.net(x)


def feature(q,x,kind):
    h=logq(q)
    return np.concatenate([h,x],axis=1) if kind=="packet" else h


def sampled(y,m,seed):
    # Each class gets 20 examples per update. March = .2, other months share .8.
    rng=np.random.default_rng(38760+seed)
    blocks=[]
    hist=np.unique(m[m!=202503])
    for cls in range(N):
        for month in np.unique(m):
            n=4 if month==202503 else (BATCH//N-4)//len(hist)
            pool=np.flatnonzero((y==cls)&(m==month))
            blocks.append(rng.choice(pool,(STEPS,n)))
    arr=np.column_stack(blocks)
    assert arr.shape==(STEPS,BATCH)
    return arr


def fit(q,x,kind,y,m,seed):
    torch.manual_seed(seed+19000)
    h=feature(q,x,kind)
    mu=h.mean(0,dtype="f8").astype("f4")
    sd=np.maximum(h.std(0,dtype="f8"),0.1).astype("f4")
    hv=torch.from_numpy(np.clip((h-mu)/sd,-12,12))
    prior=torch.from_numpy(logq(q));labels=torch.from_numpy(y.astype("i8"))
    net=Corrector(h.shape[1])
    optimizer=torch.optim.AdamW(net.parameters(),lr=0.001,weight_decay=0.005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=STEPS,eta_min=0.00006)
    batches=sampled(y,m,seed)
    net.train()
    for step in batches:
        logits=prior[step]+net(hv[step])
        loss=F.cross_entropy(logits,labels[step],label_smoothing=0.008)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3)
        optimizer.step();scheduler.step()
    net.eval()
    return {"model":net.state_dict(),"mu":torch.from_numpy(mu),"sd":torch.from_numpy(sd),
            "count":sum(p.numel() for p in net.parameters())}


@torch.inference_mode()
def correction(q,x,kind,state):
    h=feature(q,x,kind)
    net=Corrector(h.shape[1]).eval();net.load_state_dict(state["model"])
    h=torch.from_numpy(h)
    return np.concatenate([net(torch.clamp((b-state["mu"])/state["sd"],-12,12)).numpy() for b in h.split(4096)])


def full(z,lp,g):
    return (z+g*lp).argmax(1)


def gate_parts(q,z,lp,out_g,target_g,out_gap):
    raw=q.argmax(1)
    u=z+out_g*lp
    o=OUTSIDE[u[:,OUTSIDE].argmax(1)]
    old_target=np.isin(raw,TARGETS)
    row=np.arange(len(q))
    # If an old target is vetoed, it goes to best other class; outside swaps may be restricted.
    outpred=np.where(old_target|(u[row,o]-u[row,raw]>=out_gap),o,raw)
    t=z+target_g*lp
    target=np.array(TARGETS)[t[:,TARGETS].argmax(1)]
    outside_max=t[:,OUTSIDE].max(1)
    margin_in=outside_max-t[row,raw]
    margin_out=t[row,target]-outside_max
    return raw,old_target,target,outpred,margin_in,margin_out


def gated(parts,veto,rescue):
    raw,was,t,out,mi,mo=parts
    return np.where(was,np.where((veto<99)&(mi>=veto),out,raw),
                        np.where((rescue<99)&(mo>=rescue),t,out))


def predict(q,x,recipe,state,lp):
    if recipe["kind"]=="raw":return q.argmax(1)
    corr=correction(q,x,recipe["features"],state)
    z=logq(q)+recipe["alpha"]*corr
    if recipe["kind"]=="full":return full(z,lp,recipe["g"])
    parts=gate_parts(q,z,lp,recipe["g"],recipe["tg"],recipe["outgap"])
    return gated(parts,recipe["veto"],recipe["rescue"])
