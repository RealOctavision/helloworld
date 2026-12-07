"""One original-sized paired run on the released W46 domain split, plus the released reference.

Input table: [time (uint16), direction (int16), size (uint16)] in each 30-packet record.
Training state is checkpointed at each epoch; final test scores are opened only after model selection.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_domains import DomainModel, core

HERE=Path(__file__).resolve().parent
OUT=HERE/"full"
SEED=1646
EPOCHS=30
BATCH=1024
PER_EPOCH=1_000_000
DEVICE="cuda" if torch.cuda.is_available() else "mps"

class Corpus:
    def __init__(self):
        days=sorted(OUT.glob("2022*/done.json"))
        assert len(days)==7
        self.labels=np.concatenate([np.fromfile(p.parent/"y.bin","int16") for p in days])
        self.train=np.flatnonzero(self.labels<1000)
        self.counts=np.bincount(self.labels[self.train],minlength=1000)
        self.weights=self.counts[self.labels[self.train]].astype("f8")**-.5
        self.weights/=self.weights.sum()
        parts=[np.memmap(p.parent/"x.bin","int16",mode="r").reshape(-1,3,30) for p in days]
        n=sum(map(len,parts))
        assert n==len(self.labels)
        # CPU and GPU peak memory stay bounded; materialize one day at a time.
        self.packets=torch.empty((n,3,30),dtype=torch.int16,device=DEVICE)
        pos=0
        for a in parts:
            for i in range(0,len(a),65536):
                arr=np.array(a[i:i+65536],copy=True)
                self.packets[pos:pos+len(arr)].copy_(torch.from_numpy(arr))
                pos+=len(arr)
        self.y=torch.as_tensor(self.labels.astype("int32"),device=DEVICE)
    def get(self,indices):
        x=self.packets[indices].to(torch.float32)
        # Reinterpret high uint16 times after the signed torch indexing step.
        x[:,0]=torch.remainder(x[:,0],65536)
        return x
    def epoch(self,e):
        rng=np.random.default_rng(SEED*100+e)
        return rng.choice(self.train,size=PER_EPOCH,p=self.weights,replace=False).astype("int32")

def exact_ranks(query,db):
    best_all=[]
    # All vectors in DB are considered; ties go to the first database row.
    for b in query.split(1024):
        score=torch.full((len(b),),-float("inf"),device=DEVICE)
        row=torch.zeros(len(b),dtype=torch.long,device=DEVICE)
        for i in range(0,len(db),65536):
            v,j=(b@db[i:i+65536].T).max(1)
            better=v>score
            row=torch.where(better,j+i,row);score=torch.maximum(v,score)
        best_all.append(row.cpu().numpy())
    return np.concatenate(best_all)

@torch.inference_mode()
def evaluate(model,data,phase,name,epoch):
    model.eval()
    torch.set_float32_matmul_precision("highest")
    rows=[np.load(OUT/f"{phase}_{g}.npy") for g in ("db","q")]
    def encode(ix):
        result=torch.empty((len(ix),256),device=DEVICE)
        for i in range(0,len(ix),512):
            a=torch.as_tensor(ix[i:i+512],device=DEVICE)
            result[i:i+len(a)] = F.normalize(model(data.get(a)).float())
        assert torch.isfinite(result).all().item()
        return result
    ref=encode(rows[0]);query=encode(rows[1])
    start=time.monotonic()
    indices=exact_ranks(query,ref)
    pred=data.labels[rows[0]][indices]
    truth=data.labels[rows[1]]
    labels,yy=np.unique(truth,return_inverse=True)
    counts=np.bincount(yy)
    hits=np.bincount(yy[pred==truth],minlength=len(counts))
    assert len(counts)==500
    if phase=="test":
        np.savez_compressed(OUT/(name+"_prediction.npz"),pred=pred,truth=truth,db_indices=indices)
    out=dict(phase=phase,name=name,epoch=epoch,acc=float((pred==truth).mean()),recall=float((hits/counts).mean()),
             labels=labels.tolist(),hits=hits.tolist(),counts=counts.tolist(),search_seconds=round(time.monotonic()-start,1))
    core.dump(OUT/f"{name}_{phase}_{epoch:02}.json",out)
    print(name,phase,epoch,round(out["acc"]*100,3),round(out["recall"]*100,3),"search_s",out["search_seconds"],flush=True)
    return out

def net(kind):
    torch.manual_seed(SEED)
    model=DomainModel(kind)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name.endswith(".bias"):p.zero_()
    return model.to(DEVICE)

def train_one(kind,data):
    done=OUT/f"{kind}_complete.json"
    if done.exists():return
    model=net(kind)
    g=torch.Generator().manual_seed(SEED+10000)
    centers=nn.Parameter((torch.randn(3000,256,generator=g)*.02).to(DEVICE))
    decay=[]; other=[]
    for name,p in model.named_parameters():
        (other if p.ndim<=1 or "embedding" in name or name.endswith(".p") else decay).append(p)
    opt=torch.optim.AdamW([{"params":decay+[centers],"weight_decay":.0017},{"params":other,"weight_decay":0}],lr=.0025)
    t=data.counts.astype(float)**-.25
    margins=torch.from_numpy((.15+.1*(t-t.min())/(t.max()-t.min())).astype("f4")).to(DEVICE)
    best=-1;start_epoch=0
    best_path=OUT/f"{kind}_best.pt";restart=OUT/f"{kind}_resume.pt"
    if restart.exists():
        ck=torch.load(restart,map_location=DEVICE,weights_only=True)
        model.load_state_dict(ck["model"]);centers.data.copy_(ck["centers"]);opt.load_state_dict(ck["optimizer"])
        start_epoch=ck["epoch"];best=ck["best"]
    nsteps=math.ceil(PER_EPOCH/BATCH)
    for epoch in range(start_epoch,EPOCHS):
        order=data.epoch(epoch)
        core.dump(OUT/f"{kind}_sample_{epoch:02}.json",{"seed":SEED,"row_hash":hashlib.sha256(order.tobytes()).hexdigest()})
        current=torch.tensor(order,device=DEVICE)
        torch.manual_seed(SEED+epoch)
        model.train()
        torch.set_float32_matmul_precision("high")
        started=time.monotonic()
        for i,idx in enumerate(current.split(BATCH)):
            it=epoch*nsteps+i
            lr=.0025*(1/3+2*it/(3*150)) if it<150 else .0025*(1+math.cos(math.pi*(it-150)/(nsteps*EPOCHS-150)))/2
            for group in opt.param_groups:group["lr"]=lr
            # Both models use the identical training precision, data and sampler.
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=DEVICE=="cuda"):
                embedding=model(data.get(idx))
            z=F.normalize(embedding.float())
            y=data.y[idx].long()
            cosine=F.linear(z,F.normalize(centers)).reshape(len(idx),1000,3).amax(2)
            direct=cosine.gather(1,y[:,None]).clamp(-.999999,.999999)
            margin=margins[y,None]
            positive=direct*margin.cos()-(1-direct.square()).sqrt()*margin.sin()
            # The authors publish the three subcenters. Their numerical scale is unspecified.
            logits=cosine.scatter(1,y[:,None],positive)*32.
            with torch.no_grad():
                affinity=z@z.T
                affinity.fill_diagonal_(-float("inf"));near=affinity.argmax(1)
            koleo=-F.pairwise_distance(z,z[near],eps=1e-8).clamp_min(1e-8).log().mean()
            loss=F.cross_entropy(logits,y)+koleo
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if i in (99,499):
                assert torch.isfinite(loss).item()
                print(kind,epoch+1,i+1,"sec",round(time.monotonic()-started,1),flush=True)
        if (epoch+1)%2==0:
            metrics=evaluate(model,data,"val",kind,epoch+1)
            if metrics["recall"]>best:
                best=metrics["recall"]
                torch.save(model.state_dict(),best_path)
        ck={"model":model.state_dict(),"optimizer":opt.state_dict(),"centers":centers.detach(),"epoch":epoch+1,"best":best}
        temp=restart.with_suffix(".tmp");torch.save(ck,temp);os.replace(temp,restart)
        print(kind,"epoch",epoch+1,"complete",round(time.monotonic()-started,1),flush=True)
    core.dump(done,dict(best_recall=best,sha256=core.sha(best_path)))

def official():
    m=core.model_30pktTCNET_256(weights=None)
    state=torch.load(core.PUBLIC,weights_only=True,map_location="cpu")
    assert state.pop("arcface_module.W").shape==(3000,256)
    m.load_state_dict(state);m.backbone_model.save_psizes_hist=False
    return m.eval().to(DEVICE)

def main():
    while not (OUT/"split.json").exists():time.sleep(8)
    core.setup(3)
    print("start",DEVICE,flush=True)
    data=Corpus()
    for k in ("author","three_regions"):train_one(k,data)
    for epoch in range(EPOCHS):
        assert json.loads((OUT/f"author_sample_{epoch:02}.json").read_text())==json.loads((OUT/f"three_regions_sample_{epoch:02}.json").read_text())
    for k in ("author","three_regions","published"):
        if k=="published":m=official()
        else:
            p=OUT/f"{k}_best.pt"
            assert core.sha(p)==json.loads((OUT/f"{k}_complete.json").read_text())["sha256"]
            m=net(k);m.load_state_dict(torch.load(p,map_location=DEVICE,weights_only=True))
        evaluate(m,data,"test",k,EPOCHS)
    print("FULL_COMPLETE",flush=True)

if __name__=="__main__":main()
