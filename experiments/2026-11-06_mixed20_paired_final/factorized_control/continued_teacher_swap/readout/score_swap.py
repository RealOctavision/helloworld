"""Evaluate the 10 selected switched-target students only after the combined SHA gate."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
SWAP=HERE.parent;FACTOR=SWAP.parent;EXP=FACTOR.parent
INIT=FACTOR/"init_control";HIST_FULL=INIT/"full_teacher_continuation"
NEW=FACTOR/"new_seed_replication";NEW_LONG=NEW/"long_control";NEW_FULL=NEW/"full_teacher_continuation"
sys.path[:0]=[str(HIST_FULL),str(INIT),str(NEW/"readout")]
from assess_init import population,checked_prediction,frozen,read
from assess_full import full_locks,read_new as historical_full_prediction
from read_new import forward
from factor_model import load_compact
from readout import arr_sha,file_sha,write_json
from summarize import scores,NAMES,write_csv

SUB="I_contTeacher_KD_50";BASE="I_KD_50";STRONG="M2_KD_50";M2="M2"
ARMS=(M2,STRONG,BASE,SUB)
SEEDS=tuple(range(201,211));SERIES={"201–205":SEEDS[:5],"206–210":SEEDS[5:]}
TAGS=("202504","202505","S_May")
PRED=HERE/"predictions"

def swap_lock():
    path=SWAP/"training_lock.json"
    ledger=read(path)
    assert ledger["design_sha256"]==file_sha(SWAP/"design_lock.json")
    assert set(ledger["outputs"])==set(map(str,SEEDS))
    target=read(SWAP/"target_lock.json")
    assert ledger["target_lock_sha256"]==file_sha(SWAP/"target_lock.json")
    assert target["design_sha256"]==ledger["design_sha256"]
    historical=read(INIT/"training_lock.json")["outputs"]
    out={}
    for seed in SEEDS:
        row=ledger["outputs"][str(seed)];cp=SWAP/row["checkpoint"]
        assert cp==SWAP/"runs"/f"s{seed}"/(SUB+".pt")
        assert row["seed"]==seed and row["arm"]==SUB and file_sha(cp)==row["sha256"]
        baseline=historical[str(seed)][BASE] if seed<=205 else read(NEW_LONG/"runs"/f"s{seed}"/"done.json")["result"]
        for key in ("steps","epochs","learning_rate","warmup","initial_sha256","batch_indices_sha256"):
            assert baseline[key]==row[key],(seed,key)
        assert row["frozen_reference_sha256"]==baseline["sha256"]
        teacher=target["outputs"][str(seed)]
        assert row["soft_teacher_sha256"]==teacher["new_teacher"]
        assert row["target_logits_sha256"]==teacher["logits_sha256"] and row["raw_input_sha256"]==teacher["X_sha256"]
        assert row["ids_sha256"]==teacher["ids_sha256"]
        state=torch.load(cp,map_location="cpu",weights_only=True)
        assert (state["seed"],state["arm"],state["epoch"])==(seed,SUB,row["epoch"])
        model=load_compact(cp);n=sum(p.numel() for p in model.parameters())
        assert n==row["params"] and 695593/n>=5
        out[seed]=dict(checkpoint=cp,n_params=n,sha=row["sha256"])
    return out,file_sha(path)

def new_ref(arm,seed,tag,z):
    if arm==M2:
        rd=NEW/"readout";lockp=NEW/"lock.json";ckkey=f"teachers/s{seed}/best.pt"
        cp=NEW/ckkey;expected=read(lockp)["artifacts"][ckkey]
    elif arm==BASE:
        rd=NEW_LONG/"readout";lockp=NEW_LONG/"lock.json";ckkey=f"runs/s{seed}/{arm}.pt"
        cp=NEW_LONG/ckkey;expected=read(lockp)["artifacts"][ckkey]
    elif arm==STRONG:
        rd=NEW_FULL/"readout";lockp=NEW_FULL/"training_lock.json";cp=NEW_FULL/"runs"/f"s{seed}"/(arm+".pt")
        expected=read(lockp)["outputs"][str(seed)]["sha256"]
    else: raise ValueError(arm)
    path=rd/"predictions"/f"{arm}_s{seed}_{tag}.npy";r=read(path.with_suffix(".json"))
    assert r["checkpoint_sha256"]==expected==file_sha(cp)
    assert r["lock_sha256"]==file_sha(lockp) and r["pred_sha256"]==file_sha(path)
    assert r["source_sha256" if arm!=M2 else "input_sha256"]==z["archive"]
    assert r["id_sha256"]==z["id_sha"] and r["y_sha256"]==z["y_sha"]
    return np.load(path,allow_pickle=False)

@torch.inference_mode()
def infer(seed):
    records,locked=swap_lock();rec=records[seed]
    PRED.mkdir(exist_ok=True)
    model=load_compact(rec["checkpoint"])
    for tag in TAGS:
        z=population(tag,True); path=PRED/f"{SUB}_s{seed}_{tag}.npy";mp=path.with_suffix(".json")
        if mp.exists():
            row=read(mp)
            assert row["lock_sha256"]==locked and row["model_sha256"]==rec["sha"] and row["pred_sha256"]==file_sha(path)
            assert row["x_archive_sha256"]==z["archive"] and row["id_sha256"]==z["id_sha"] and row["y_sha256"]==z["y_sha"]
            continue
        t=time.monotonic();pred=forward(model,z["X"])
        assert len(pred)==len(z["y"]) and pred.max()<20
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as buf:np.save(buf,pred,allow_pickle=False)
        tmp.replace(path)
        write_json(mp,dict(arm=SUB,seed=seed,n=len(pred),params=rec["n_params"],model_sha256=rec["sha"],
            lock_sha256=locked,x_archive_sha256=z["archive"],id_sha256=z["id_sha"],y_sha256=z["y_sha"],pred_sha256=file_sha(path),seconds=time.monotonic()-t))
        print("saved",seed,tag,len(pred),flush=True)

def swapped_prediction(seed,tag,z,rec,locked):
    path=PRED/f"{SUB}_s{seed}_{tag}.npy";row=read(path.with_suffix(".json"))
    assert row["lock_sha256"]==locked and row["model_sha256"]==rec[seed]["sha"] and row["pred_sha256"]==file_sha(path)
    assert row["id_sha256"]==z["id_sha"] and row["y_sha256"]==z["y_sha"] and row["x_archive_sha256"]==z["archive"]
    return np.load(path,allow_pickle=False)

def analyze():
    from sklearn.metrics import f1_score,accuracy_score
    rec,locked=swap_lock()
    historic,prior,initsha=frozen(); full_records=full_locks()
    populations=read(NEW/"readout/populations.json")["sources"]
    targets={};aggregate=[];per=[];raw_kpi=[];effects=[];track=[];both=[]
    maxerr=0.;compared=0
    for tag in TAGS:
        z=population(tag,False)
        for series,seeds in SERIES.items():
            preds={}
            for s in seeds:
                for a in ARMS:
                    if a==SUB:p=swapped_prediction(s,tag,z,rec,locked)
                    elif s>=206:p=new_ref(a,s,tag,z)
                    elif a==STRONG:p=historical_full_prediction(a,s,tag,z,full_records)
                    else:p=checked_prediction(a,s,tag,z,historic,prior,initsha)
                    assert p.shape==z["y"].shape and p.min()>=0 and p.max()<20
                    preds[a,s]=p
                if s<=205:
                    assert rec[s]["n_params"]==historic[BASE,s]["parameters"]
                else:
                    n=read(NEW_LONG/"runs"/f"s{s}"/"done.json")["n_params"]
                    assert rec[s]["n_params"]==n
            raw_mask=np.ones(len(z["y"]),bool);masks=[("full",raw_mask)]
            if seeds[0]==201 and tag!="S_May":masks.append(("historical_common",z["common"]))
            if seeds[0]==206:
                path=NEW/"readout"/f"clean_{tag}.npy"
                assert file_sha(path)==populations[tag]["mask_sha256"]
                masks.append(("fit_val_clean",np.load(path)))
            for subset,mask in masks:
                y=z["y"][mask].astype("i4");w=z.get("weight",np.ones(raw_mask.size))[mask].astype(float)
                _,day=np.unique(z["day"][mask],return_inverse=True);days=day.max()+1
                rng=np.random.default_rng(20261107+(int(tag) if tag!="S_May" else 505))
                dw=rng.multinomial(days,np.full(days,1/days),2000).astype(float)
                sw=rng.multinomial(5,np.full(5,.2),2000).T[:,:,None]/5
                point={};boot={}
                for k,raw in preds.items():
                    a,s=k;p=raw[mask]
                    mats=np.bincount(day*400+y*20+p,weights=w,minlength=days*400).reshape(days,400)
                    cm=mats.sum(0).reshape(20,20);pt=100*scores(cm)
                    point[k]=pt;boot[k]=100*scores((dw@mats).reshape(-1,20,20))
                    if a==SUB:
                        double_check=np.array([f1_score(y,p,average="macro",sample_weight=w),f1_score(y,p,average="macro",sample_weight=w/cm.sum(1)[y]),accuracy_score(y,p,sample_weight=w)])*100
                        delta=float(abs(double_check-pt).max());assert delta<1e-8;maxerr=max(maxerr,delta);compared+=3
                    per.append(dict(series=series,source=tag,subset=subset,arm=a,seed=s,n=len(y),**dict(zip(NAMES,pt))))
                for a in ARMS:
                    avg=np.mean([point[a,s] for s in seeds],axis=0)
                    aggregate.append(dict(series=series,source=tag,subset=subset,arm=a,n=len(y),**dict(zip(NAMES,avg))))
                for a,b in ((SUB,BASE),(M2,BASE),(M2,SUB),(STRONG,BASE),(STRONG,SUB)):
                    d=np.stack([point[a,s]-point[b,s] for s in seeds]);res=np.stack([boot[a,s]-boot[b,s] for s in seeds])
                    fixed=np.quantile(res.mean(0),[.025,.975],axis=0);cross=np.quantile((res*sw).sum(0),[.025,.975],axis=0)
                    for i,n in enumerate(NAMES):
                        effects.append(dict(series=series,source=tag,subset=subset,contrast=f"{a} minus {b}",metric=n,delta_pp=d[:,i].mean(),positive=int((d[:,i]>0).sum()),
                            date_low=fixed[0,i],date_high=fixed[1,i],cross_low=cross[0,i],cross_high=cross[1,i],
                            min_pp=d[:,i].min(),max_pp=d[:,i].max()))
                    for s,dv in zip(seeds,d):
                        track.append(dict(series=series,source=tag,subset=subset,seed=s,contrast=f"{a} minus {b}",**dict(zip(NAMES,dv))))
                for ref in (M2,STRONG):
                    for stud in (BASE,SUB):
                        passed=[];gaps=[]
                        for s in seeds:
                            g=point[ref,s][0]-point[stud,s][0];r=695593/rec[s]["n_params"];ok=r>=5 and g<=2
                            raw_kpi.append(dict(series=series,source=tag,subset=subset,reference=ref,student=stud,seed=s,
                                teacher_f1=point[ref,s][0],student_f1=point[stud,s][0],gap_pp=g,params=rec[s]["n_params"],ratio=r,joint_pass=bool(ok)))
                            passed.append(ok);gaps.append(g)
                            if subset=="full":targets[series,ref,stud,s,tag]=bool(ok)
                        raw_kpi.append(dict(series=series,source=tag,subset=subset,reference=ref,student=stud,seed="mean",
                            teacher_f1=np.mean([point[ref,s][0] for s in seeds]),student_f1=np.mean([point[stud,s][0] for s in seeds]),
                            gap_pp=np.mean(gaps),params="",ratio=min(695593/rec[s]["n_params"] for s in seeds),joint_pass=bool(np.mean(gaps)<=2)))
    for series,seeds in SERIES.items():
        for ref in (M2,STRONG):
            for a in (BASE,SUB):
                for s in seeds:
                    apr,may,sm=[targets[series,ref,a,s,t] for t in TAGS]
                    both.append(dict(series=series,reference=ref,student=a,seed=s,April_pass=apr,May_pass=may,S_pass=sm,April_and_May=apr and may,all_three=apr and may and sm))
    for name,data in (("summary",aggregate),("per_seed",per),("effects",effects),("paired_deltas",track),("kpi",raw_kpi),("joint_by_seed",both)):
        write_csv(HERE/(name+".csv"),data)
    assert compared==165
    write_json(HERE/"verification.json",dict(number_new_checkpoints=10,prediction_files=30,sklearn_metrics=compared,max_abs_pp=maxerr,all_locks_sha256=locked,
        seed_blocks=[list(ss) for ss in SERIES.values()],sensitivity_note="201–205 historical_common; 206–210 union of current five January fits and fixed February validation removed; not the same masks."))
if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed",type=int,choices=SEEDS);g.add_argument("--analyze",action="store_true")
    opt=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    infer(opt.seed) if opt.seed else analyze()
