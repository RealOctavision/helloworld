"""Evaluate the four February-selected controls after the all-seed training lock."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FACTOR = HERE.parent
EXP = FACTOR.parent
REPL = EXP / "review/replication"
sys.path[:0] = [str(FACTOR),str(EXP/"evaluation")]
from factor_model import load_compact
from readout import SEEDS, PREP, MONTHS, full_meta, arr_sha, get_prediction, file_sha, write_json
from summarize import NAMES, scores, write_csv, aggregate
from assess import lock_all as lock_reference

NEW = ("R_CE_20", "R_KD_20", "R_KD_50", "I_KD_50")
REFERENCE = ("M2", "D_CE", "D_KD")
COMPARISONS = [
    ("D_CE","R_CE_20"), ("D_KD","R_KD_20"), ("I_KD_50","R_KD_50"),
    ("R_KD_50","R_KD_20"), ("I_KD_50","D_KD"),
    ("R_KD_20","R_CE_20"), ("D_KD","D_CE"),
    *(("M2",a) for a in ("D_CE","D_KD",*NEW))]
POPS = ("202504","202505","S_May")
PRED = HERE/"predictions"


def read(path):
    return json.loads(path.read_text())


def frozen():
    lockpath=HERE/"training_lock.json"
    if not lockpath.is_file():
        raise RuntimeError("All-seed training lock required before evaluation")
    lock=read(lockpath)
    assert file_sha(HERE/"design_lock.json")==lock["design_sha256"]
    assert sorted(map(int,lock["outputs"]))==list(SEEDS)
    assert lock["parity"]["selected_model_tensors_identical"]
    records={}
    old=lock_reference()
    for seed in SEEDS:
        selected=lock["outputs"][str(seed)]
        assert set(selected)==set(NEW)
        init=read(HERE/"runs"/f"s{seed}"/"initial.json")
        for arm in ("R0",*NEW):
            path=HERE/"runs"/f"s{seed}"/f"{arm}.pt"
            sha=file_sha(path)
            expected=init["cold_sha256"] if arm=="R0" else selected[arm]["sha256"]
            assert sha==expected, (arm,seed,"checkpoint is not training-locked")
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert state["arm"]==arm and state["seed"]==seed,(arm,seed)
            assert state["epoch"]==(0 if arm=="R0" else selected[arm]["epoch"])
            model=load_compact(path)
            params=sum(p.numel() for p in model.parameters())
            assert params==old["D_KD",seed]["params"]
            records[arm,seed]=dict(sha256=sha,checkpoint=str(path.relative_to(HERE)),
                                   epoch=int(state["epoch"]),parameters=params)
    return records,old,file_sha(lockpath)


def population(tag, include_x):
    if tag=="S_May":
        path=REPL/"S_May.npz"
        source=read(REPL/"manifest.json")["data_hashes"][tag]
        assert source==file_sha(path)
        with np.load(path) as z:
            info={k:z[k] for k in ["id","y","day","weight"]}
            if include_x:info["X"]=z["X"]
        assert len(info["y"])==65270 and np.min(info["weight"])>0
    else:
        info=full_meta(int(tag))
        path=PREP/f"evaluation_{tag}.npz"
        source=file_sha(path)
        if include_x:
            with np.load(path) as z:info["X"]=z["X"]
    info["archive"]=source
    info["id_sha"]=arr_sha(info["id"])
    info["y_sha"]=arr_sha(info["y"])
    return info


def artifact(arm,seed,tag):
    name=f"{arm}_s{seed}_{tag}"
    return PRED/(name+".npy"), PRED/(name+".json")


def checked_prediction(arm,seed,tag,z,records,old,lock_sha):
    if arm in NEW:
        path,mp=artifact(arm,seed,tag)
        m=read(mp)
        assert m["lock_sha256"]==lock_sha and m["sha256"]==records[arm,seed]["sha256"]
        assert m["data_sha256"]==z["archive"] and m["ordered_ids_sha256"]==z["id_sha"] and m["ordered_labels_sha256"]==z["y_sha"]
        assert file_sha(path)==m["prediction_sha256"]
        p=np.load(path,allow_pickle=False)
    elif arm=="M2" and tag=="S_May":
        mp=REPL/f"M2_s{seed}.json";path=REPL/f"M2_s{seed}_pred.npz"
        m=read(mp)
        assert m["inputs"][tag]==z["archive"] and m["predictions_sha256"]==file_sha(path)
        with np.load(path) as f:p=f[tag]
    elif arm=="M2":
        p,_=get_prediction(arm,seed,int(tag),z)
    elif tag=="S_May":
        stub=FACTOR/"replication"/f"{tag}__{arm}_s{seed}"
        m=read(stub.with_suffix(".json")); path=stub.with_suffix(".npy")
        assert m["sha256"]==old[arm,seed]["sha256"] and m["data_sha256"]==z["archive"]
        assert m["ordered_id_sha256"]==z["id_sha"] and m["ordered_y_sha256"]==z["y_sha"] and m["prediction_sha256"]==file_sha(path)
        p=np.load(path,allow_pickle=False)
    else:
        stub=FACTOR/"predictions"/f"{arm}_s{seed}_{tag}"
        m=read(stub.with_suffix(".json"));path=stub.with_suffix(".npy")
        assert m["sha256"]==old[arm,seed]["sha256"] and m["ordered_ids_sha256"]==z["id_sha"]
        assert m["ordered_labels_sha256"]==z["y_sha"] and m["pred_sha256"]==file_sha(path)
        p=np.load(path,allow_pickle=False)
    assert p.shape==z["y"].shape and p.min()>=0 and p.max()<20
    return p


@torch.inference_mode()
def infer(seeds,batch,shard):
    frozen_new,old,lock_sha=frozen()
    PRED.mkdir(exist_ok=True)
    for tag in POPS:
        z=population(tag,True)
        x=z["X"]
        for seed in seeds:
            for aidx,arm in enumerate(NEW):
                if shard is not None and (len(NEW)*(seed-SEEDS[0])+aidx)%2!=shard:
                    continue
                path,mp=artifact(arm,seed,tag)
                if mp.exists():
                    checked_prediction(arm,seed,tag,z,frozen_new,old,lock_sha)
                    continue
                rec=frozen_new[arm,seed]
                model=load_compact(HERE/rec["checkpoint"])
                tic=time.monotonic()
                p=np.empty(len(x),np.uint8)
                for offset in range(0,len(x),batch):
                    tensor=torch.from_numpy(x[offset:offset+batch]).float()
                    out=model(tensor)
                    assert out.shape==(len(tensor),20) and out.isfinite().all()
                    p[offset:offset+len(tensor)]=out.argmax(1).numpy()
                with path.with_suffix(".tmp").open("wb") as f:np.save(f,p,allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
                write_json(mp,dict(**rec,arm=arm,seed=seed,population=tag,n=len(x),batch=batch,
                    lock_sha256=lock_sha,data_sha256=z["archive"],ordered_ids_sha256=z["id_sha"],
                    ordered_labels_sha256=z["y_sha"],prediction_sha256=file_sha(path),seconds=time.monotonic()-tic))
                print("scored",tag,arm,seed,round(time.monotonic()-tic,1),flush=True)


def summarize():
    from sklearn.metrics import f1_score,accuracy_score
    rec,old,lock_sha=frozen()
    rows=[]; comparisons=[]; seedpairs=[]; kpis=[]; check=[]
    for tag in POPS:
        z=population(tag,False)
        weights=z.get("weight",np.ones(len(z["id"]),np.float64)).astype("f8")
        store={(a,s):checked_prediction(a,s,tag,z,rec,old,lock_sha) for a in (*REFERENCE,*NEW) for s in SEEDS}
        masks=[("S_May" if tag=="S_May" else "school_full",np.ones(len(weights),dtype=bool))]
        if tag!="S_May":masks.append(("historical_common",z["common"]))
        for split,mask in masks:
            month="202505" if tag=="S_May" else tag
            y=z["y"][mask].astype("i4");w=weights[mask];_,iday=np.unique(z["day"][mask],return_inverse=True); nd=int(iday.max())+1
            rand=np.random.default_rng(20261106+int(month))
            day_w=rand.multinomial(nd,np.ones(nd)/nd,2000).astype(float)
            seed_w=rand.multinomial(5,np.ones(5)/5,2000).T[:,:,None]/5
            point={};boot={}
            for a in (*REFERENCE,*NEW):
                for s in SEEDS:
                    p=store[a,s][mask]
                    cmday=np.bincount(iday*400+y*20+p,weights=w,minlength=nd*400).reshape(nd,400)
                    cm=cmday.sum(0).reshape(20,20)
                    pt=100*scores(cm)
                    assert np.all(cm.sum(1)>0) and np.isclose(cm.sum(),w.sum())
                    uniform_w=w/cm.sum(1)[y]
                    check.append(np.abs(pt-100*np.array([f1_score(y,p,average="macro",sample_weight=w),
                        f1_score(y,p,average="macro",sample_weight=uniform_w),accuracy_score(y,p,sample_weight=w)])).max())
                    point[a,s]=pt
                    boot[a,s]=100*scores((day_w@cmday).reshape(-1,20,20))
                    vals={n+"_pct":float(v) for n,v in zip(NAMES,pt)}
                    rows.append(dict(split=split,month=month,arm=a,seed=s,n=len(y),days=nd,**vals))
                    if a!="M2":
                        params=rec[a,s]["parameters"] if a in NEW else old[a,s]["params"]
                        gap=float(point["M2",s][0]-pt[0]); ratio=695593/params
                        kpis.append(dict(split=split,month=month,arm=a,seed=s,M2_minus_student_f1_pp=gap,
                              params=params,size_ratio=ratio,joint_pass=gap<=2 and ratio>=5))
            for a,b in COMPARISONS:
                mat=np.stack([point[a,s]-point[b,s] for s in SEEDS])
                draw=np.stack([boot[a,s]-boot[b,s] for s in SEEDS])
                lo,hi=np.quantile((draw*seed_w).sum(0),[.025,.975],axis=0)
                for col,n in enumerate(NAMES):
                    d=mat[:,col]
                    comparisons.append(dict(split=split,month=month,term=f"{a} minus {b}",metric=n,
                        mean_pp=float(d.mean()),min_pp=float(d.min()),max_pp=float(d.max()),
                        positive_seeds=int((d>0).sum()),negative_seeds=int((d<0).sum()),
                        crossed_seed_day_95low=float(lo[col]),crossed_seed_day_95high=float(hi[col])))
                    seedpairs.extend(dict(split=split,month=month,term=f"{a} minus {b}",metric=n,seed=s,delta_pp=v)
                        for s,v in zip(SEEDS,d))
    assert len(rows)==5*35 and max(check)<1e-7
    files={"per_seed.csv":rows,"summary.csv":aggregate(rows),"contrasts.csv":comparisons,"paired_seeds.csv":seedpairs,"kpi.csv":kpis}
    for name,data in files.items():write_csv(HERE/name,data)
    write_json(HERE/"evaluation_verified.json",dict(training_lock_sha256=lock_sha,evaluation_plan_sha256=file_sha(HERE/"EVALUATION_DESIGN.md"),
        new_checkpoints=20,baseline_initials=5,predictions=len(list(PRED.glob("*.npy"))),verified_metric_cells=3*len(check),
        max_sklearn_error_pct=float(max(check)),outputs={k:file_sha(HERE/k) for k in files}))
    print("complete",len(rows),max(check),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=("infer","summarize"))
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    parser.add_argument("--batch",type=int,default=96)
    parser.add_argument("--shard",type=int,choices=(0,1))
    opts=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    if opts.job=="infer":infer(opts.seeds,opts.batch,opts.shard)
    else:summarize()
