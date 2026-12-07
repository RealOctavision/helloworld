"""Read out the fixed equal-update, full-parameter continuation for new seeds only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
FULL=HERE.parent
NEW=FULL.parent
SHORT=NEW/"readout"
LONG=NEW/"long_control"
PRED=HERE/"predictions"
sys.path.insert(0,str(SHORT))
import read_new as b
sys.path.insert(0,str(b.FAC/"init_control/full_teacher_continuation"))
from train_full import load_full

ORIG="M2"
STUDENT="I_KD_50"
EXT="M2_KD_50"


def locks():
    base=b.all_locked()
    l=json.loads((FULL/"training_lock.json").read_text())
    assert l["design_sha256"]==b.file_sha(FULL/"design_lock.json") and set(l["outputs"])==set(map(str,b.SEEDS))
    long=json.loads((LONG/"lock.json").read_text())
    models={}
    for s in b.SEEDS:
        strong=l["outputs"][str(s)]
        key=f"runs/s{s}/{EXT}.pt"
        cp=FULL/key
        assert strong["sha256"]==b.file_sha(cp) and strong["params"]==695593 and strong["steps"]==1600
        assert strong["source_M2_sha256"]==base[f"teachers/s{s}/best.pt"]
        student=LONG/f"runs/s{s}/{STUDENT}.pt"
        assert b.file_sha(student)==long["artifacts"][str(student.relative_to(LONG))]
        assert long["artifacts"][f"../teachers/s{s}/best.pt"]==strong["source_M2_sha256"]
        models[s]={ORIG:strong["source_M2_sha256"],STUDENT:b.file_sha(student),EXT:strong["sha256"]}
    return models


def infer(seed):
    hashes=locks()
    cp=FULL/f"runs/s{seed}/{EXT}.pt"
    m=load_full(cp)
    PRED.mkdir(exist_ok=True)
    for tag in b.TAGS:
        path=PRED/f"{EXT}_s{seed}_{tag}.npy"
        record=path.with_suffix(".json")
        if record.is_file():
            r=json.loads(record.read_text())
            assert b.file_sha(path)==r["pred_sha256"] and hashes[seed][EXT]==r["checkpoint_sha256"]
            continue
        x,meta,src=b.dataset(tag)
        pred=b.forward(m,x)
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:np.save(f,pred,allow_pickle=False)
        tmp.replace(path)
        b.write_json(record,dict(arm=EXT,seed=seed,params=sum(p.numel() for p in m.parameters()),
            checkpoint_sha256=hashes[seed][EXT],pred_sha256=b.file_sha(path),id_sha256=b.arr_sha(meta["id"]),
            y_sha256=b.arr_sha(meta["y"]),source_sha256=b.file_sha(src),lock_sha256=b.file_sha(FULL/"training_lock.json")))
        print(EXT,seed,tag,len(pred),flush=True)


def analyze():
    hashes=locks()
    pops=json.loads((SHORT/"populations.json").read_text())
    assert pops["lock_sha256"]==b.file_sha(NEW/"lock.json")
    rows,kpis,effects,averages=[],[],[],[]
    for tag in b.TAGS:
        x,meta,src=b.dataset(tag);del x
        y=meta["y"].astype(int);w=meta.get("weight",np.ones(len(y)))
        days,di=np.unique(meta["day"],return_inverse=True)
        rng=np.random.default_rng(20261107+(int(tag) if tag in b.MONTHS else 505))
        dw=rng.multinomial(len(days),np.full(len(days),1/len(days)),2000)
        sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
        mask=SHORT/f"clean_{tag}.npy"
        assert b.file_sha(mask)==pops["sources"][tag]["mask_sha256"] and b.file_sha(src)==pops["sources"][tag]["file_sha256"]
        preds,params={},{}
        for s in b.SEEDS:
            for arm,root,lockfile in ((ORIG,SHORT/"predictions",NEW/"lock.json"),
                    (STUDENT,LONG/"readout/predictions",LONG/"lock.json"),(EXT,PRED,FULL/"training_lock.json")):
                f=root/f"{arm}_s{s}_{tag}.npy"
                r=json.loads(f.with_suffix(".json").read_text())
                assert r["checkpoint_sha256"]==hashes[s][arm] and r["pred_sha256"]==b.file_sha(f)
                assert r["lock_sha256"]==b.file_sha(lockfile) and r["id_sha256"]==b.arr_sha(meta["id"])
                assert r["y_sha256"]==b.arr_sha(meta["y"]) and r["source_sha256" if arm!=ORIG else "input_sha256"]==pops["sources"][tag]["file_sha256"]
                preds[arm,s]=np.load(f);params[arm,s]=r["params"]
        for split,keep in (("full",np.ones(len(y),bool)),("fit_val_clean",np.load(mask))):
            pt,bt={},{}
            for key,pr in preds.items():
                assert pr.shape==y.shape and pr.max()<20
                cm=np.bincount(di[keep]*400+y[keep]*20+pr[keep],weights=w[keep],minlength=len(days)*400).reshape(len(days),20,20)
                pp=b.scores(cm.sum(0))*100
                pt[key]=pp;bt[key]=b.scores((dw@cm.reshape(len(days),400)).reshape(-1,20,20))*100
                rows.append(dict(source=tag,split=split,n=int(keep.sum()),arm=key[0],seed=key[1],params=params[key],**dict(zip(b.NAMES,pp))))
            for arm in (ORIG,STUDENT,EXT):
                means=np.mean([pt[arm,s] for s in b.SEEDS],axis=0)
                averages.append(dict(source=tag,split=split,n=int(keep.sum()),arm=arm,**dict(zip(b.NAMES,means))))
            for s in b.SEEDS:
                ratio=params[ORIG,s]/params[STUDENT,s]
                assert params[ORIG,s]==params[EXT,s]
                for T in (ORIG,EXT):
                    gap=pt[T,s][0]-pt[STUDENT,s][0]
                    kpis.append(dict(source=tag,split=split,seed=s,reference=T,params=params[STUDENT,s],
                        ratio=ratio,teacher=pt[T,s][0],student=pt[STUDENT,s][0],gap_pp=gap,pass_both=(gap<=2 and ratio>=5)))
            for later,earlier in ((ORIG,STUDENT),(EXT,STUDENT),(EXT,ORIG)):
                delta=np.stack([pt[later,s]-pt[earlier,s] for s in b.SEEDS])
                sim=np.stack([bt[later,s]-bt[earlier,s] for s in b.SEEDS])
                ci=np.quantile(sim.mean(0),[.025,.975],axis=0);both=np.quantile((sim*sw).sum(0),[.025,.975],axis=0)
                for j,metric in enumerate(b.NAMES):
                    effects.append(dict(source=tag,split=split,contrast=f"{later} minus {earlier}",metric=metric,
                        delta_pp=delta[:,j].mean(),positive_seeds=int((delta[:,j]>0).sum()),
                        per_seed_pp="/".join(f"{v:.5f}" for v in delta[:,j]),date_low=ci[0,j],date_high=ci[1,j],
                        seed_date_low=both[0,j],seed_date_high=both[1,j]))
    for k,out in (("per_seed",rows),("summary",averages),("kpi",kpis),("effects",effects)):
        b.write_csv(HERE/f"{k}.csv",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed",type=int,choices=b.SEEDS);g.add_argument("--analyze",action="store_true")
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if args.seed:infer(args.seed)
    else:analyze()
