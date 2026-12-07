"""Two-way transfer and unmapped services. No target fitting or threshold tuning."""
from pathlib import Path
import csv,json,time,sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from scipy.special import softmax
from benchmark import HERE,make,load,names,inputs,infer,core
from runpy import run_path
packet_key=run_path(str(HERE/"prepare.py"))["packet_key"]

def maps():
    qpath=HERE.parents[1]/"research/2026-09-22_plan_support/data/servicemap.csv"
    def read(f):return {r["Tag"]:r for r in csv.DictReader(f.open())}
    return read(qpath),read(HERE/"public_data/tls-servicemap.csv")
def common_score(z,truth,labels,common):
    common=sorted(common);ids=[labels.index(k) for k in common]
    keep=np.isin(truth,common)
    y=np.searchsorted(common,truth[keep])
    def metric(p):
        n=len(common);cm=np.bincount(y*(n+1)+p,minlength=(n+1)**2).reshape(n+1,n+1)
        return dict(f1=float((2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1)))[:-1].mean()),accuracy=float(np.trace(cm)/cm.sum()))
    pred=np.array(labels)[z[keep].argmax(1)]; index={s:i for i,s in enumerate(common)}
    return dict(rows=int(keep.sum()),unrestricted=metric(np.array([index.get(s,len(common)) for s in pred])),forced=metric(z[keep][:,ids].argmax(1)))
def start():
    q,t=maps(); common=sorted(set(names("quic"))&set(names("tls")))
    def dom(row):return {x.strip().lower() for x in row["Domains"].split(",")}
    strict=[k for k in common if dom(q[k])==dom(t[k])]
    meta=[dict(tag=k,quic_name=q[k]["Service"],tls_name=t[k]["Service"],identical_domains=k in strict,
               intersecting_patterns=sorted(dom(q[k])&dom(t[k]))) for k in common]
    (HERE/"label_mapping.json").write_text(json.dumps(meta,indent=2))
    device="mps" if torch.backends.mps.is_available() else "cpu";core.setup(2)
    result={}
    for source,target in [("quic","tls"),("tls","quic")]:
        tr,va=(load(source,s) for s in ("train","val"))
        te=load(target,"test"); labels=names(source);target_labels=names(target)
        mask=~np.isin(packet_key(te["x"]),np.union1d(packet_key(tr["x"]),packet_key(va["x"])))
        te={k:v[mask] for k,v in te.items()}
        truth=np.array(target_labels)[te["y"]]; known=np.isin(truth,common)
        result[source]=dict(removed=int((~mask).sum()),known=int(known.sum()),unmapped=int((~known).sum()),models={})
        kinds=["position","position_notime","joint","joint_notime","v2","author_ft"]
        for kind in kinds:
            d=HERE/source/f"{kind}_811"
            while not (d/"metrics.json").exists():time.sleep(5)
            r=json.loads((d/"metrics.json").read_text())
            m=make(kind,len(labels),811,labels).to(device)
            m.load_state_dict(torch.load(d/"weights.pt",weights_only=True,map_location="cpu"))
            prior=r["alpha"]*np.array(r["prior"],dtype="f4")
            z=infer(m,kind,inputs(te,kind),device)+prior
            val=np.load(d/"val_logits.npy").astype("f4")+prior
            valknown=np.isin(np.array(labels)[va["y"]],common)
            thr=float(np.quantile(softmax(val[valknown],axis=1).max(1),.05))
            conf=softmax(z,axis=1).max(1)
            native=HERE/target/f"{kind}_811"
            while not (native/"metrics.json").exists():time.sleep(5)
            nr=json.loads((native/"metrics.json").read_text())
            nz=np.load(native/"test_logits.npy",mmap_mode="r")[mask].astype("f4")+nr["alpha"]*np.array(nr["prior"],dtype="f4")
            result[source]["models"][kind]=dict(common=common_score(z,truth,labels,common),strict=common_score(z,truth,labels,strict),target_trained=common_score(nz,truth,target_labels,common),threshold=thr,known_accept=float((conf[known]>=thr).mean()),unmapped_accept=float((conf[~known]>=thr).mean()),known_detection_AUC=float(roc_auc_score(known,conf)))
            print(source,target,kind,result[source]["models"][kind]["common"],flush=True)
        (HERE/f"transfer_{source}.json").write_text(json.dumps(result[source],indent=2))
    (HERE/"transfer.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":start()
