"""Paired, from-scratch domain retrieval. Models differ only in the packet readout."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import recall_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"2026-11-18_report_followup/remote"))
import core

class DomainModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.network=core.model_30pktTCNET_256(weights=None)
        backbone=self.network.backbone_model
        backbone.save_psizes_hist=False
        backbone.cnn_ppi_global_pool[0]=core.StableGeM(backbone.cnn_ppi_global_pool[0])
        self.kind=kind
        if kind=="three_regions":
            backbone.cnn_ppi.register_forward_hook(self._capture)
            backbone.mlp_shared=nn.Identity()
            self.network.fc=nn.Sequential(nn.LayerNorm(1792),nn.Linear(1792,256),nn.GELU(),nn.Dropout(.1))
    def _capture(self,module,inputs,out):
        self.sequence=out
    def forward(self,x):
        if self.kind=="author":
            return self.network(x)
        n=self.network
        pooled=n.backbone_model.forward_features(x,None)
        regions=F.adaptive_avg_pool1d(self.sequence,3).flatten(1)
        return F.normalize(n.bn(n.fc(torch.cat([pooled,regions],1))))

def read(name):
    with np.load(HERE/(name+".npz")) as d:
        return torch.from_numpy(d["x"]), d["y"].astype("i8")

@torch.inference_mode()
def score(m,device,db,q):
    m.eval()
    def encode(x):
        return torch.cat([m(t.to(device,dtype=torch.float32)).cpu() for t in x.split(256)])
    a, da=encode(db[0]),db[1]
    b, true=encode(q[0]),q[1]
    pred=da[torch.cat([(batch@a.T).argmax(1) for batch in b.split(256)]).numpy()]
    assert np.isfinite(a.numpy()).all() and np.isfinite(b.numpy()).all()
    return dict(accuracy=float(np.mean(pred==true)),macro_recall=float(recall_score(true,pred,average="macro",zero_division=0))),pred

def train(kind,seed,device,trainset,valid):
    x, labels=trainset
    counts=np.bincount(labels,minlength=1000)
    p=1/np.sqrt(counts[labels])
    p/=p.sum()
    freq=np.maximum(counts,1)**-.25
    margins=torch.from_numpy((.15+.10*(freq-freq.min())/(freq.max()-freq.min())).astype("f4")).to(device)
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    m=DomainModel(kind).to(device)
    # Shared metrics objective and sampler. Both representations have 256 output features.
    generator=torch.Generator().manual_seed(seed+10000)
    centers=nn.Parameter((torch.randn(1000*3,256,generator=generator)*.02).to(device))
    decay=[]; exempt=[]
    for name,param in m.named_parameters():
        (exempt if param.ndim==1 or "embedding" in name or name.endswith(".p") else decay).append(param)
    opt=torch.optim.AdamW([{"params":decay,"weight_decay":.0017},{"params":exempt+[centers],"weight_decay":0}],lr=.0025)
    y=torch.from_numpy(labels)
    best=-1
    batch=128; steps=768; history=[]; digest=hashlib.sha256()
    path=HERE/f"{kind}_{seed}.pt"
    for epoch in range(4):
        indices=rng.choice(len(labels),batch*(steps//4),replace=False,p=p)
        digest.update(indices.astype("<i8").tobytes())
        m.train()
        for j,idx in enumerate(indices.reshape(-1,batch)):
            at=epoch*(steps//4)+j
            lr=.0025*(1/3+2*at/(3*48)) if at<48 else .0025*(1+math.cos(math.pi*(at-48)/(steps-48)))/2
            for group in opt.param_groups:group["lr"]=lr
            z=m(x[idx].to(device,dtype=torch.float32))
            ty=y[idx].to(device)
            cosine=F.linear(z,F.normalize(centers)).reshape(batch,1000,3).amax(2)
            direct=cosine.gather(1,ty[:,None]).clamp(-.999999,.999999)
            margin=margins[ty,None]
            shifted=direct*margin.cos()-(1-direct.square()).sqrt()*margin.sin()
            logits=cosine.scatter(1,ty[:,None],shifted)*32
            distances=2-2*(z@z.T)
            nearest=distances.masked_fill(torch.eye(batch,device=device,dtype=torch.bool),float("inf")).amin(1)
            loss=F.cross_entropy(logits,ty)-.01*torch.log(nearest.clamp_min(1e-8)).mean()/2
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch in (1,3):
            metrics,_=score(m,device,*valid)
            history.append(dict(update=at+1,**metrics))
            if metrics["macro_recall"]>best:
                best=metrics["macro_recall"]
                torch.save(m.cpu().state_dict(),path)
                m.to(device)
            print(kind,seed,at+1,metrics,flush=True)
    return dict(kind=kind,seed=seed,validation=history,batches_sha256=digest.hexdigest(),checkpoint_sha256=core.sha(path))

def main():
    core.setup(4)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    print("device",device,flush=True)
    trainset=read("train");valid=[read("val_"+k) for k in ("db","q")]
    records=[]
    for seed in (461,462,463):
        for kind in ("author","three_regions"):
            records.append(train(kind,seed,device,trainset,valid))
        assert records[-1]["batches_sha256"]==records[-2]["batches_sha256"]
    core.dump(HERE/"pilot_freeze.json",records)
    test=[read("test_"+k) for k in ("db","q")]
    pred_dict={"truth":test[1][1]}
    for run in records:
        name=f"{run['kind']}_{run['seed']}"
        m=DomainModel(run["kind"]).to(device)
        path=HERE/(name+".pt")
        assert core.sha(path)==run["checkpoint_sha256"]
        m.load_state_dict(torch.load(path,weights_only=True,map_location=device))
        run["test"],pred_dict[name]=score(m,device,*test)
    np.savez_compressed(HERE/"pilot_predictions.npz",**pred_dict)
    core.dump(HERE/"pilot_results.json",records)
    print([(r["kind"],r["seed"],r["test"]) for r in records],flush=True)

if __name__=="__main__":main()
