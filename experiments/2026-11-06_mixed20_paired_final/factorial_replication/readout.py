"""Five new seeds of the previously specified factorial comparison, full April and May only."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fit import ARMS, HERE, INPUTS, evaluate, read_input, sha, write_json
from model import load_run
# Avoid naming collision with this file with the primary evaluation's readout module.
import importlib.util
EVAL=HERE.parent/"evaluation"
spec=importlib.util.spec_from_file_location("primary_school_readout",EVAL/"readout.py")
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
sys.modules["readout"]=ev
sys.path.insert(0,str(EVAL))
from summarize import CONTRASTS,NAMES,scores,write_csv
SEEDS=tuple(range(206,211))
TERMS=("position_with_CE","position_with_old_KD","KD_on_global","KD_on_position",
       "position_by_KD_interaction","position_main_effect_mean","KD_main_effect_mean")
PRED=HERE/"predictions"


def lock():
    scope=json.loads((HERE/"protocol.json").read_text())
    assert all(sha(HERE/k)==v for k,v in scope["code_sha256"].items())
    valid=read_input(INPUTS/"google_included20_validation.npz")
    vx=torch.from_numpy(valid["X"]).float();vy=torch.from_numpy(valid["y"]).long()
    locked={}
    for seed in SEEDS:
        group=[]
        for arm in ARMS:
            name=f"{arm}_s{seed}";d=HERE/"runs"/name
            m=json.loads((d/"metrics.json").read_text());group.append(m)
            assert m["protocol_sha256"]==sha(HERE/"protocol.json") and m["parameters"]==49308 and m["steps"]==1600
            h=json.loads((d/"history.json").read_text())
            assert len(h)==50 and m["selection"]==max(h,key=lambda r:(r["macro_f1"],-r["ce"],-r["epoch"]))
            val=evaluate(load_run(d),vx,vy)
            assert all(abs(m["selection"][k]-v)<1e-7 for k,v in val.items())
            locked[name]=dict(sha256=m["best_sha256"],epoch=m["selected_epoch"],val_f1=val["macro_f1"])
        assert group[1]["target"]==group[3]["target"] and group[0]["target"] is group[2]["target"] is None
        for k in ("initial_state_sha256","batch_order_sha256","train_ids_sha256","validation_ids_sha256"):
            assert len({m[k] for m in group})==1
    write_json(HERE/"lock.json",dict(models=locked,protocol_sha256=sha(HERE/"protocol.json"),
        matched_ids_init_order_steps=True,n_verified=20))


@torch.inference_mode()
def infer(seed):
    all_=json.loads((HERE/"lock.json").read_text())
    assert all_["n_verified"]==20
    PRED.mkdir(exist_ok=True)
    for tag in ev.MONTHS:
        meta=ev.full_meta(tag)
        with np.load(ev.PREP/f"evaluation_{tag}.npz") as f:x=f["X"]
        for arm in ARMS:
            key=f"{arm}_s{seed}";m=load_run(HERE/"runs"/key)
            dest=PRED/f"{key}_{tag}.npy"
            rpath=dest.with_suffix(".json")
            if rpath.exists():
                prev=json.loads(rpath.read_text())
                assert prev["sha256"]==sha(dest) and prev["checkpoint"]==all_["models"][key]["sha256"]
                continue
            pred=np.empty(len(x),dtype="u1")
            for i in range(0,len(x),256):
                z=m(torch.from_numpy(x[i:i+256]).float());assert z.isfinite().all()
                pred[i:i+len(z)]=z.argmax(1).numpy()
            np.save(dest,pred,allow_pickle=False)
            write_json(rpath,dict(sha256=sha(dest),id_sha256=ev.arr_sha(meta["id"]),y_sha256=ev.arr_sha(meta["y"]),
                    checkpoint=all_["models"][key]["sha256"],lock_sha256=sha(HERE/"lock.json")))
            print(key,tag,len(pred),flush=True)


def analyze():
    previous={}
    with (EVAL/"paired_effects.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"]=="school_full": previous[row["month"],row["contrast"],row["metric"]]=row
    tab=[];effects=[];ms=[];kpi=[]
    for tag in ev.MONTHS:
        meta=ev.full_meta(tag);y=meta["y"].astype(int)
        days,di=np.unique(meta["day"],return_inverse=True)
        rng=np.random.default_rng(20261107+int(tag))
        dw=rng.multinomial(len(days),np.full(len(days),1/len(days)),2000)
        sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
        pt,bt={},{}
        for arm in ARMS:
            for s in SEEDS:
                key=f"{arm}_s{s}_{tag}";dest=PRED/(key+".npy");r=json.loads((PRED/(key+".json")).read_text())
                assert r["sha256"]==sha(dest) and r["lock_sha256"]==sha(HERE/"lock.json")
                assert r["id_sha256"]==ev.arr_sha(meta["id"]) and r["y_sha256"]==ev.arr_sha(meta["y"])
                pp=np.load(dest);assert pp.shape==y.shape and pp.max()<20
                cm=np.bincount(di*400+y*20+pp,minlength=len(days)*400).reshape(len(days),20,20)
                pt[arm,s]=scores(cm.sum(0))*100
                bt[arm,s]=scores((dw@cm.reshape(len(days),400)).reshape(-1,20,20))*100
                tab.append(dict(month=tag,seed=s,arm=arm,n=len(y),**dict(zip(NAMES,pt[arm,s]))))
            ms.append(dict(month=tag,arm=arm,**dict(zip(NAMES,np.mean([pt[arm,s] for s in SEEDS],axis=0)))))
        for term in TERMS:
            coeff=CONTRASTS[term]
            d=np.stack([sum(v*pt[a,s] for a,v in coeff.items()) for s in SEEDS])
            sim=np.stack([sum(v*bt[a,s] for a,v in coeff.items()) for s in SEEDS])
            c=np.quantile(sim.mean(0),[.025,.975],axis=0);sc=np.quantile((sim*sw).sum(0),[.025,.975],axis=0)
            for j,metric in enumerate(NAMES):
                ref=previous[tag,term,metric]
                old=float(ref["delta_pp"])
                effects.append(dict(month=tag,contrast=term,metric=metric,new_mean_pp=d[:,j].mean(),old_mean_pp=old,
                    new_minus_old_series_pp=d[:,j].mean()-old,positive_seeds=int((d[:,j]>0).sum()),
                    seed_values_pp="/".join(f"{u:.5f}" for u in d[:,j]),date_low=c[0,j],date_high=c[1,j],
                    seed_date_low=sc[0,j],seed_date_high=sc[1,j]))
        newdir=HERE.parent/"factorized_control/new_seed_replication/readout"
        with (newdir/"per_seed.csv").open() as f:
            m2={int(r["seed"]):float(r["natural_f1"]) for r in csv.DictReader(f)
                if r["source"]==tag and r["split"]=="full" and r["arm"]=="M2"}
        for s in SEEDS:
            gap=m2[s]-pt["B_oldKD",s][0]
            kpi.append(dict(month=tag,seed=s,M2=m2[s],B_oldKD=pt["B_oldKD",s][0],gap_pp=gap,
                param_ratio=695593/49308,meets_both=bool(gap<=2)))
    for name,rows in (("per_seed",tab),("summary",ms),("effects",effects),("B_oldKD_kpi",kpi)): write_csv(HERE/f"{name}.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--lock",action="store_true");g.add_argument("--seed",type=int,choices=SEEDS);g.add_argument("--analyze",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if a.lock:lock()
    elif a.seed:infer(a.seed)
    else:analyze()
