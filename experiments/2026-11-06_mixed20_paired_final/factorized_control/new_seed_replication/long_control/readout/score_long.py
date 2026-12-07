"""Evaluate the locked supplementary long schedule without duplicating teacher/short inference."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
LONG=HERE.parent
NEW=LONG.parent
SHORT=NEW/"readout"
sys.path.insert(0,str(SHORT))
import read_new as base
from read_new import C, NAMES, PRED as SHORT_PRED, SEEDS, TAGS, arr_sha, dataset, file_sha, forward, load_compact, scores, write_csv, write_json

ARM="I_KD_50"
PRED=HERE/"predictions"


def locks():
    l=json.loads((LONG/"lock.json").read_text())
    hashes=l["artifacts"]
    basehash=base.all_locked()
    for s in SEEDS:
        rel=f"runs/s{s}/{ARM}.pt"
        assert file_sha(LONG/rel)==hashes[rel]
        for src in (f"teachers/s{s}/best.pt",f"inputs/s{s}.npz"):
            assert hashes["../"+src]==basehash[src]
    return hashes


def infer(seed):
    hashes=locks()
    rel=f"runs/s{seed}/{ARM}.pt"
    m=load_compact(LONG/rel)
    PRED.mkdir(exist_ok=True)
    for tag in TAGS:
        name=f"{ARM}_s{seed}_{tag}"
        f=PRED/f"{name}.npy";rec=PRED/f"{name}.json"
        if rec.exists():
            r=json.loads(rec.read_text())
            assert file_sha(f)==r["pred_sha256"] and hashes[rel]==r["checkpoint_sha256"]
            continue
        x,meta,source=dataset(tag)
        start=time.monotonic()
        pred=forward(m,x)
        tmp=f.with_suffix(".tmp")
        with tmp.open("wb") as out:np.save(out,pred,allow_pickle=False)
        tmp.replace(f)
        write_json(rec,dict(arm=ARM,seed=seed,checkpoint_sha256=hashes[rel],pred_sha256=file_sha(f),
            source_sha256=file_sha(source),id_sha256=arr_sha(meta["id"]),y_sha256=arr_sha(meta["y"]),
            lock_sha256=file_sha(LONG/"lock.json"),params=sum(p.numel() for p in m.parameters()),seconds=time.monotonic()-start))
        print(name,len(pred),flush=True)


def analyze():
    hashes=locks()
    p=json.loads((SHORT/"populations.json").read_text())
    assert p["lock_sha256"]==file_sha(NEW/"lock.json")
    rows,goals,effects,aggregate=[],[],[],[]
    for tag in TAGS:
        x,meta,source=dataset(tag);del x
        y=meta["y"].astype(int);w=meta.get("weight",np.ones(len(y)))
        ds,di=np.unique(meta["day"],return_inverse=True)
        rng=np.random.default_rng(20261107+(int(tag) if tag in base.MONTHS else 505))
        dw=rng.multinomial(len(ds),np.full(len(ds),1/len(ds)),2000)
        sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
        mask_f=SHORT/f"clean_{tag}.npy"
        assert file_sha(mask_f)==p["sources"][tag]["mask_sha256"]
        assert p["sources"][tag]["file_sha256"]==file_sha(source)
        pp,params={},{}
        for s in SEEDS:
            for arm in (*base.ARMS,ARM):
                new=(arm==ARM); directory=PRED if new else SHORT_PRED
                key=f"{arm}_s{s}_{tag}"
                r=json.loads((directory/f"{key}.json").read_text());f=directory/f"{key}.npy"
                cp=hashes[f"runs/s{s}/{ARM}.pt"] if new else p["source_artifacts"][str(base.weight_path(arm,s).relative_to(NEW))]
                assert file_sha(f)==r["pred_sha256"] and r["checkpoint_sha256"]==cp
                assert r["source_sha256" if new else "input_sha256"]==p["sources"][tag]["file_sha256"]
                assert r["id_sha256"]==arr_sha(meta["id"]) and r["y_sha256"]==arr_sha(meta["y"])
                pp[arm,s]=np.load(f);params[arm,s]=r["params"]
        for split,keep in (("full",np.ones(len(y),bool)),("fit_val_clean",np.load(mask_f))):
            pts,boots={},{}
            for key,pr in pp.items():
                assert pr.shape==y.shape and pr.max()<20
                cm=np.bincount(di[keep]*400+y[keep]*20+pr[keep],weights=w[keep],minlength=len(ds)*400).reshape(len(ds),20,20)
                pts[key]=scores(cm.sum(0))*100
                boots[key]=scores((dw@cm.reshape(len(ds),400)).reshape(-1,20,20))*100
                rows.append(dict(source=tag,split=split,arm=key[0],seed=key[1],n=int(keep.sum()),
                    weighted_support=float(w[keep].sum()),**dict(zip(NAMES,pts[key]))))
            for arm in (*base.ARMS,ARM):
                gg=np.mean([pts[arm,s] for s in SEEDS],axis=0)
                aggregate.append(dict(source=tag,split=split,arm=arm,n=int(keep.sum()),**dict(zip(NAMES,gg))))
            for s in SEEDS:
                ratio=params["M2",s]/params[ARM,s]
                assert params["D_KD",s]==params[ARM,s]
                gap=pts["M2",s][0]-pts[ARM,s][0]
                goals.append(dict(source=tag,split=split,seed=s,student_params=params[ARM,s],param_ratio=ratio,
                   M2=pts["M2",s][0],short=pts["D_KD",s][0],long=pts[ARM,s][0],
                   M2_minus_long=gap,long_minus_short=pts[ARM,s][0]-pts["D_KD",s][0],meets_both=(ratio>=5 and gap<=2)))
            for b,a in (("M2",ARM),(ARM,"D_KD")):
                d=np.stack([pts[b,s]-pts[a,s] for s in SEEDS])
                boot=np.stack([boots[b,s]-boots[a,s] for s in SEEDS])
                ci=np.quantile(boot.mean(0),[.025,.975],axis=0);both=np.quantile((boot*sw).sum(0),[.025,.975],axis=0)
                for j,metric in enumerate(NAMES):
                    effects.append(dict(source=tag,split=split,contrast=f"{b} minus {a}",metric=metric,mean_pp=d[:,j].mean(),
                       positive_seeds=int((d[:,j]>0).sum()),min=d[:,j].min(),max=d[:,j].max(),
                       date_low=ci[0,j],date_high=ci[1,j],seed_date_low=both[0,j],seed_date_high=both[1,j]))
    for k,rs in (("per_seed",rows),("summary",aggregate),("kpi",goals),("effects",effects)):write_csv(HERE/f"{k}.csv",rs)


if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed",type=int,choices=SEEDS);g.add_argument("--analyze",action="store_true")
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if a.seed:infer(a.seed)
    else:analyze()
