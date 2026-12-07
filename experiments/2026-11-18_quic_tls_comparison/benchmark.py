"""Fine-tune reference implementations and the capstone networks on matched batches."""
from pathlib import Path
import argparse, json, math, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cesnet_models.models import (MM_CESNET_V1_Weights, MM_CESNET_V2_Weights,
                                mm_cesnet_v1, mm_cesnet_v2)
HERE=Path(__file__).resolve().parent
UP=HERE.parent/"2026-11-18_report_followup/remote"
sys.path.insert(0,str(UP))
import core
from context_model import ContextClassifier
from features import stats69
MM={"v1":(MM_CESNET_V1_Weights.DEFAULT,mm_cesnet_v1),"v2":(MM_CESNET_V2_Weights.DEFAULT,mm_cesnet_v2)}
STEPS=768
BATCH=128
SEEDS=(811,812,813)
def load(p,split):
    with np.load(HERE/p/f"{split}.npz") as z: return dict(z)
def names(p):
    return json.loads((HERE/p/"classes.json").read_text())
def inputs(d,kind):
    x=d["x"].astype("f4")
    arm="no_ipt" if kind.endswith("notime") else "with_ipt"
    if kind.split("_")[0] in MM:
        w,_=MM[kind.split("_")[0]]; t=w.value.transforms; s=d["s"]; e=d["extra"]
        x=t["ppi_transform"](x)
        cont=t["flowstats_transform"](np.column_stack([s[:,:4],s[:,20],e[:,:3]]))
        if kind.startswith("v1"): f=np.column_stack([cont,d["flags"]])
        else:
            h=t["flowstats_phist_transform"](np.column_stack([s[:,4:20],s[:,21:]]))
            f=np.column_stack([cont,e[:,3:],h])
    else: f=stats69(d["s"],arm)
    return tuple(torch.from_numpy(np.ascontiguousarray(v,dtype="f4")) for v in (x,f))
def make(kind,c,seed,labels=None):
    torch.manual_seed(seed)
    if kind.split("_")[0] in MM:
        w,fn=MM[kind.split("_")[0]]; meta=w.value.meta
        m=fn(num_classes=meta["num_classes"],flowstats_input_size=meta["flowstats_input_size"],ppi_input_channels=3)
        m.load_state_dict(torch.load(HERE/"public_data"/w.value.file_name,weights_only=True,map_location="cpu"))
        old=m.classifier
        m.classifier=nn.Linear(old.in_features,c)
        if kind.endswith("_warm"):
            source=list(meta["classes"])
            with torch.no_grad():
                for j,label in enumerate(labels):
                    if label in source:
                        k=source.index(label);m.classifier.weight[j].copy_(old.weight[k]);m.classifier.bias[j].copy_(old.bias[k])
        return m
    if kind=="author_ft":
        w=core.model_30pktTCNET_256(weights=None)
        state=torch.load(core.PUBLIC,weights_only=True,map_location="cpu");state.pop("arcface_module.W",None);w.load_state_dict(state)
        bb=w.backbone_model;bb.save_psizes_hist=False
        bb.cnn_ppi_global_pool[0]=core.StableGeM(bb.cnn_ppi_global_pool[0])
        class Transfer(nn.Module):
            def __init__(self):
                super().__init__();self.bb=bb;self.out=nn.Linear(bb.num_features,c)
            def forward(self,x):return self.out(self.bb.forward_features(x,None))
        return Transfer()
    arm="no_ipt" if kind.endswith("notime") else "with_ipt"
    core.C=c
    base=core.Classifier(seed,arm,"mlp" if kind=="pooled" else "position","public","train")
    if not kind.startswith("joint"): return base
    m=ContextClassifier(dict(seed=seed,context_seed=seed,readout="position",bn_mode="train",context_scope="stats"),arm)
    m.base=base
    m.residual[-1]=nn.Linear(256,c)
    nn.init.zeros_(m.residual[-1].weight);nn.init.zeros_(m.residual[-1].bias)
    return m
def forward(m,kind,x,f):
    if kind.split("_")[0] in MM or kind.startswith("joint"): return m(x,f)
    return m(x)
@torch.inference_mode()
def infer(m,kind,inp,device):
    m.eval()
    x,f=inp
    return np.concatenate([forward(m,kind,x[i:i+512].to(device),f[i:i+512].to(device)).cpu().numpy() for i in range(0,len(x),512)])
def macro(y,p,c):
    cm=np.bincount(y.astype("i8")*c+p,minlength=c*c).reshape(c,c)
    return (2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()
def tuning(z,y,c):
    assert np.isfinite(z).all()
    prior=np.log((np.bincount(y,minlength=c)+1)/(len(y)+c))
    score,alpha=max([(macro(y,(z+a*prior).argmax(1),c),float(a)) for a in (0,.25,.5,.75,1)],key=lambda v:v[0])
    return score,alpha,prior
def run(p,kind,seed,device,tr,va,te):
    out=HERE/p/(f"{kind}_{seed}"+(f"_{STEPS}" if STEPS!=768 else ""));out.mkdir(exist_ok=True)
    if (out/"metrics.json").exists():return
    c=len(names(p)); start=time.monotonic()
    train=inputs(tr,kind); val=inputs(va,kind)
    y=tr["y"].astype("i8"); target=torch.from_numpy(y)
    groups=[np.flatnonzero(y==i) for i in range(c)]
    m=make(kind,c,seed,names(p)).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=0.0004,weight_decay=.01)
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    best=-1;history=[]
    for step in range(1,STEPS+1):
        labels=rng.integers(0,c,BATCH); u=rng.random(BATCH)
        ix=np.array([groups[k][int(v*len(groups[k]))] for k,v in zip(labels,u)])
        m.train(); opt.param_groups[0]["lr"]=.0004*min(step/32,1)*(.15+.85*(1+math.cos(math.pi*step/STEPS))/2)
        z=forward(m,kind,train[0][ix].to(device),train[1][ix].to(device))
        loss=F.cross_entropy(z,target[ix].to(device))
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step in (STEPS//3,STEPS):
            logits=infer(m,kind,val,device)
            score,a,prior=tuning(logits,va["y"],c);history.append([step,score,a])
            if score>best:
                best=score; alpha=a;selected=step
                torch.save({k:v.cpu() for k,v in m.state_dict().items()},out/"weights.pt")
                np.save(out/"val_logits.npy",logits.astype("f2"))
    m.load_state_dict(torch.load(out/"weights.pt",weights_only=True,map_location="cpu"))
    z=infer(m,kind,inputs(te,kind),device)
    assert np.isfinite(z).all()
    np.save(out/"test_logits.npy",z.astype("f2"))
    record=dict(kind=kind,protocol=p,seed=seed,device=device,history=history,step=selected,alpha=alpha,prior=prior.tolist(),budget=STEPS,params=sum(v.numel() for v in m.parameters()),seconds=round(time.monotonic()-start,1),F1=macro(te["y"],(z+alpha*prior).argmax(1),c))
    (out/"metrics.json").write_text(json.dumps(record,indent=2))
    print(p,kind,seed,record["seconds"],round(record["F1"],4),flush=True)
def main():
    global STEPS
    ap=argparse.ArgumentParser();ap.add_argument("protocol");ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS));ap.add_argument("--kinds",nargs="+");ap.add_argument("--steps",type=int,default=768);args=ap.parse_args()
    STEPS=args.steps
    p=args.protocol
    device="mps" if torch.backends.mps.is_available() else "cpu"
    core.setup(3)
    tr,va,te=(load(p,s) for s in ("train","val","test"))
    kinds=args.kinds or ["v2","joint","pooled","position","joint_notime","position_notime"]+(["v1"] if p=="tls" else [])
    print("start",p,kinds,device,flush=True)
    for seed in args.seeds:
        for kind in kinds: run(p,kind,seed,device,tr,va,te)
if __name__=="__main__":main()
