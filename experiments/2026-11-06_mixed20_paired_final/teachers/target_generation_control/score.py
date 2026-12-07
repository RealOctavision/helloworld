"""Read out new target-generation arm and original locked B-only comparisons."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fit import HERE, INPUTS, evaluate, read_input, sha, write_json
from model import load_run
EXP=HERE.parents[1]
sys.path.insert(0,str(EXP/"evaluation"))
from readout import C, CLASSES, MONTHS, PREP, SEEDS, arr_sha, full_meta, get_prediction
from summarize import NAMES, scores, write_csv

SOURCE=EXP/"review/replication"
ARMS=("B_oldKD","B_strictKD","B_strictInKD")
TAGS=(*MONTHS,"S_May")
PRED=HERE/"predictions"


def lock():
    p=json.loads((HERE/"protocol.json").read_text())
    t=json.loads((HERE/"target_lock.json").read_text())
    assert t["protocol_sha256"]==sha(HERE/"protocol.json")
    va=read_input(INPUTS/"google_included20_validation.npz")
    vx=torch.from_numpy(va["X"]).float()
    vy=torch.from_numpy(va["y"]).long()
    checks={}
    for s in SEEDS:
        k=f"B_strictInKD_s{s}"
        job=HERE/"runs"/k
        m=json.loads((job/"metrics.json").read_text())
        assert m["protocol_sha256"]==t["protocol_sha256"] and m["target"]["sha256"]==t["targets_sha256"][str(s)]
        assert sha(HERE/"targets"/f"s{s}.npz")==m["target"]["sha256"]
        for orig in ARMS[:2]:
            old=json.loads((EXP/"training/runs"/f"{orig}_s{s}"/"metrics.json").read_text())
            for key in ("initial_state_sha256","batch_order_sha256","train_ids_sha256",
                        "validation_ids_sha256","steps","parameters"): assert m[key]==old[key]
        h=json.loads((job/"history.json").read_text())
        assert len(h)==50 and max(h,key=lambda d:(d["macro_f1"],-d["ce"],-d["epoch"]))==m["selection"]
        scores_val=evaluate(load_run(job),vx,vy)
        assert all(abs(v-m["selection"][k])<1e-7 for k,v in scores_val.items())
        checks[k]=dict(checkpoint_sha256=m["best_sha256"],epoch=m["selected_epoch"],val_f1=scores_val["macro_f1"])
    write_json(HERE/"student_lock.json",dict(protocol_sha256=t["protocol_sha256"],models=checks,
        all_five_matched_parameter_initialization_batch_order_steps_fit_val_ids=True))


def source(tag):
    if tag!="S_May":
        meta=full_meta(tag)
        path=PREP/f"evaluation_{tag}.npz"
        with np.load(path) as f:x=f["X"]
    else:
        path=SOURCE/"S_May.npz"
        m=json.loads((SOURCE/"manifest.json").read_text())
        assert sha(path)==m["data_hashes"][tag] and m["classes"]==CLASSES
        with np.load(path) as f:
            x=f["X"];meta={k:f[k] for k in ("id","day","weight","y")}
    return x,meta,path


@torch.inference_mode()
def infer(s):
    l=json.loads((HERE/"student_lock.json").read_text())
    assert len(l["models"])==5
    PRED.mkdir(exist_ok=True)
    k=f"B_strictInKD_s{s}"
    cp=HERE/"runs"/k
    assert sha(cp/"best.pt")==l["models"][k]["checkpoint_sha256"]
    model=load_run(cp)
    for tag in TAGS:
        x,meta,path=source(tag)
        pred=np.empty(len(x),np.uint8)
        for i in range(0,len(x),256):
            z=model(torch.from_numpy(x[i:i+256]).float())
            assert z.isfinite().all()
            pred[i:i+len(z)]=z.argmax(1).numpy()
        file=PRED/f"{k}_{tag}.npy"
        np.save(file,pred,allow_pickle=False)
        write_json(PRED/f"{k}_{tag}.json",dict(sha256=sha(file),id_sha256=arr_sha(meta["id"]),
            y_sha256=arr_sha(meta["y"]),source_sha256=sha(path),checkpoint_sha256=sha(cp/"best.pt")))
        print(k,tag,len(pred),flush=True)


def aggregate():
    out=[];diff=[];means=[]
    for tag in TAGS:
        x,meta,src=source(tag);del x
        y=meta["y"].astype(int);w=meta.get("weight",np.ones(len(y)))
        ds,days=np.unique(meta["day"],return_inverse=True)
        rng=np.random.default_rng(20261107+(int(tag) if tag in MONTHS else 505))
        dw=rng.multinomial(len(ds),np.full(len(ds),1/len(ds)),2000)
        sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
        pt,sim={},{}
        for s in SEEDS:
            for arm in ARMS:
                name=f"{arm}_s{s}"
                if arm=="B_strictInKD":
                    dest=PRED/f"{name}_{tag}.npy"
                    r=json.loads((PRED/f"{name}_{tag}.json").read_text())
                    assert sha(dest)==r["sha256"] and sha(src)==r["source_sha256"]
                    assert r["id_sha256"]==arr_sha(meta["id"]) and r["y_sha256"]==arr_sha(meta["y"])
                    assert sha(HERE/"runs"/name/"best.pt")==r["checkpoint_sha256"]
                    pred=np.load(dest)
                elif tag=="S_May":
                    r=json.loads((SOURCE/f"{name}.json").read_text())
                    dest=SOURCE/f"{name}_pred.npz"
                    assert sha(dest)==r["predictions_sha256"] and r["inputs"][tag]==sha(src)
                    with np.load(dest) as f: pred=f[tag]
                else:
                    pred,_=get_prediction(arm,s,tag,meta)
                assert pred.shape==y.shape and pred.max()<20
                cm=np.bincount(days*400+y*20+pred,weights=w,minlength=len(ds)*400).reshape(len(ds),20,20)
                pt[arm,s]=scores(cm.sum(0))*100
                sim[arm,s]=scores((dw@cm.reshape(len(ds),400)).reshape(-1,20,20))*100
                out.append(dict(source=tag,n=len(y),seed=s,arm=arm,**dict(zip(NAMES,pt[arm,s]))))
        for arm in ARMS:
            means.append(dict(source=tag,arm=arm,**dict(zip(NAMES,np.mean([pt[arm,s] for s in SEEDS],axis=0)))))
        for b,a in ((ARMS[2],ARMS[1]),(ARMS[2],ARMS[0]),(ARMS[1],ARMS[0])):
            d=np.stack([pt[b,s]-pt[a,s] for s in SEEDS])
            bt=np.stack([sim[b,s]-sim[a,s] for s in SEEDS])
            ci=np.quantile(bt.mean(0),[.025,.975],axis=0)
            sc=np.quantile((bt*sw).sum(0),[.025,.975],axis=0)
            for j,mm in enumerate(NAMES):
                diff.append(dict(source=tag,contrast=f"{b} minus {a}",metric=mm,mean_pp=d[:,j].mean(),
                    positive_seeds=int((d[:,j]>0).sum()),seed_values_pp="/".join(f"{v:.5f}" for v in d[:,j]),
                    date_low=ci[0,j],date_high=ci[1,j],seed_day_low=sc[0,j],seed_day_high=sc[1,j]))
    write_csv(HERE/"per_seed.csv",out);write_csv(HERE/"summary.csv",means);write_csv(HERE/"effects.csv",diff)


if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--lock",action="store_true");g.add_argument("--seed",type=int,choices=SEEDS);g.add_argument("--summarize",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if a.lock:lock()
    elif a.seed:infer(a.seed)
    else:aggregate()
