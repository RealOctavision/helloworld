"""Fixed 4k M2 student controls on previously audited supplementary populations."""
import argparse
import csv
import importlib.util
import json
from itertools import product
import sys
from pathlib import Path

import numpy as np
import torch

from assess import HERE, SEEDS, lock_all, arr_sha, file_sha, write_json, write_csv
from factor_model import load_compact
from readout import SCHOOL, CLASSES
from summarize import scores

REVIEW=HERE.parent/"review"
REPL=REVIEW/"replication"
VINTAGE=REVIEW/"cross_vintage"
OUT=HERE/"replication"
ARMS=("D_CE","D_KD")
SPLITS=("S_May","Tong2018","socket2026","W47")
sys.path[:0]=[str(REVIEW),str(SCHOOL)]
from replicate import row_scores
from data import canonical


def load_input(tag):
    if tag!="W47":
        path=REPL/(tag+".npz")
        manifest=json.loads((REPL/"manifest.json").read_text())
        assert manifest["data_hashes"][tag]==file_sha(path)
        assert manifest["classes"]==CLASSES
        with np.load(path) as data: z={k:data[k] for k in data.files}
        return z,manifest["data_hashes"][tag]
    spec=importlib.util.spec_from_file_location("w47_helper",VINTAGE/"evaluate.py")
    w47=importlib.util.module_from_spec(spec);spec.loader.exec_module(w47)
    path=w47.SOURCE/"cohort_raw.npz"
    assert file_sha(path)==w47.CROSS_HASH
    policy=json.loads((w47.SOURCE/"policy.json").read_text())
    classes=np.array([policy["app_codes"][c] for c in CLASSES])
    with np.load(path) as data:
        code=data["app"]
        ix=np.flatnonzero(np.isin(code,classes))
        x=canonical(data["X"][ix])
        class_ids={c:i for i,c in enumerate(classes)}
        y=np.array([class_ids[k] for k in code[ix]])
        ids=data["source_id"][ix];days=data["date"][ix]
    with np.load(VINTAGE/"overlap.npz") as d:
        assert np.array_equal(ids,d["source_id"])
        clean=~d["dirty"]
    with (VINTAGE/"class_mapping.csv").open() as f: classes_table=list(csv.DictReader(f))
    assert [r["service"] for r in classes_table]==CLASSES
    weekly=np.array([int(r["weekly_saved"]) for r in classes_table])
    assert np.count_nonzero(clean)==100630 and len(ids)==100631
    return dict(X=x,y=y,id=ids,day=days,clean=clean,weekly_saved=weekly),w47.CROSS_HASH


@torch.inference_mode()
def predict(seeds):
    locks=lock_all()
    OUT.mkdir(exist_ok=True)
    for tag in SPLITS:
        z,source_hash=load_input(tag)
        x=z["X"]
        for seed,arm in product(seeds,ARMS):
            rec=locks[arm,seed]
            stub=OUT/f"{tag}__{arm}_s{seed}"
            arrpath=stub.with_suffix(".npy");jsonpath=stub.with_suffix(".json")
            if jsonpath.exists():
                old=json.loads(jsonpath.read_text())
                assert old["data_sha256"]==source_hash and old["prediction_sha256"]==file_sha(arrpath)
                assert old["sha256"]==rec["sha256"]
                continue
            model=load_compact(HERE/rec["checkpoint"])
            labels=[]
            for i in range(0,len(x),96):
                v=model(torch.from_numpy(x[i:i+96]).float())
                assert torch.isfinite(v).all()
                labels.append(v.argmax(1).numpy().astype("u1"))
            pred=np.concatenate(labels)
            with arrpath.open("wb") as f: np.save(f,pred)
            write_json(jsonpath,dict(**rec,tag=tag,seed=seed,arm=arm,n=len(pred),ordered_id_sha256=arr_sha(z["id"]),
                ordered_y_sha256=arr_sha(z["y"]),prediction_sha256=file_sha(arrpath),data_sha256=source_hash))
            print("saved",tag,arm,seed,flush=True)


def summarize():
    from sklearn.metrics import f1_score
    locks=lock_all(); details=[]; deltas=[]; external_classes=[]; supplemental_uncertainty=[]
    for tag in SPLITS:
        z,source_hash=load_input(tag)
        per={}; boot={}
        rng=np.random.default_rng(20261106)
        if tag in ("S_May","W47"):
            dates,ix=np.unique(z["day"],return_inverse=True);nd=len(dates)
            dw=rng.multinomial(nd,np.ones(nd)/nd,2000).astype(float)
            sw=rng.multinomial(5,np.ones(5)/5,2000).T[:,:,None]/5
        for seed in SEEDS:
            if tag=="W47":
                wp=VINTAGE/"predictions.npz"
                assert file_sha(wp)==json.loads((VINTAGE/"model_sources.json").read_text())["output_sha256"]
                with np.load(wp) as d:
                    assert np.array_equal(z["id"],d["source_id"]) and np.array_equal(z["y"],d["y"])
                    baseline=d[f"M2_s{seed}"]
            else:
                parent=REPL/f"M2_s{seed}_pred.npz"
                meta=json.loads((REPL/f"M2_s{seed}.json").read_text())
                assert file_sha(parent)==meta["predictions_sha256"] and meta["inputs"][tag]==source_hash
                with np.load(parent) as d: baseline=d[tag]
            for arm in ("M2",*ARMS):
                if arm=="M2":pred=baseline
                else:
                    stub=OUT/f"{tag}__{arm}_s{seed}"
                    meta=json.loads(stub.with_suffix(".json").read_text());path=stub.with_suffix(".npy")
                    assert source_hash==meta["data_sha256"] and file_sha(path)==meta["prediction_sha256"]
                    assert meta["sha256"]==locks[arm,seed]["sha256"] and meta["ordered_id_sha256"]==arr_sha(z["id"])
                    assert meta["ordered_y_sha256"]==arr_sha(z["y"])
                    pred=np.load(path)
                masks=[(tag,np.ones(len(z["y"]),dtype=bool))]
                if tag=="W47":masks.append(("W47_clean",z["clean"]))
                for name,mask in masks:
                    y=z["y"][mask].astype("i4");p=pred[mask]
                    weight=z["weight"][mask] if "weight" in z else np.ones(len(p))
                    result=row_scores(dict(y=y,weight=weight),p)
                    sampled="" if result["macro"] is None else result["macro"]*100
                    uniform="" if result["uniform"] is None else result["uniform"]*100
                    wk=""
                    if tag=="S_May" or name=="W47_clean":
                        cmday=np.bincount(ix[mask].astype("i4")*400+y*20+p,weights=weight,minlength=len(dates)*400).reshape(len(dates),400)
                        boot[name,arm,seed]=100*scores((dw@cmday).reshape(-1,20,20))
                    if sampled!="":
                        ref=100*f1_score(y,p,average="macro",sample_weight=weight)
                        assert abs(ref-sampled)<1e-8
                    if tag=="W47":
                        saved_prior=z["weekly_saved"]/np.bincount(y,minlength=20)
                        wk=100*f1_score(y,p,average="macro",sample_weight=saved_prior[y])
                    details.append(dict(population=name,arm=arm,seed=seed,n=len(y),n_classes=len(np.unique(y)),
                        correct=int((y==p).sum()),weighted_accuracy_pct=100*result["accuracy"],natural_f1_pct=sampled,uniform_f1_pct=uniform,weekly_saved_prior_f1_pct=wk))
                    if tag in ("socket2026","Tong2018"):
                        for j in np.unique(y):
                            m=y==j
                            external_classes.append(dict(population=name,arm=arm,seed=seed,service=CLASSES[j],
                                matched=int(m.sum()),correct=int((p[m]==j).sum())))
                    per[name,arm,seed]=dict(F1=sampled,uniform=uniform,accuracy=100*result["accuracy"],count=int((y==p).sum()))
        for name in ([tag,"W47_clean"] if tag=="W47" else [tag]):
            for a,b in (("M2","D_KD"),("M2","D_CE"),("D_KD","D_CE")):
                if (name,a,201) in boot:
                    diffs=np.stack([boot[name,a,s]-boot[name,b,s] for s in SEEDS])
                    ci=np.quantile((diffs*sw).sum(0),[.025,.975],axis=0)
                    for j,k in enumerate(("F1","uniform","accuracy")):
                        supplemental_uncertainty.append(dict(population=name,contrast=f"{a} minus {b}",metric=k,
                            n_days=nd,paired_crossed_seed_day_q025=ci[0,j],paired_crossed_seed_day_q975=ci[1,j]))
                for metric in ("F1","uniform","accuracy","count"):
                    if per[name,a,201][metric]=="":continue
                    values=[per[name,a,s][metric]-per[name,b,s][metric] for s in SEEDS]
                    deltas.append(dict(population=name,term=f"{a} minus {b}",metric=metric,mean=np.mean(values),
                        min=np.min(values),max=np.max(values),positive=int(np.count_nonzero(np.array(values)>0))))
    write_csv(OUT/"per_seed.csv",details);write_csv(OUT/"paired_differences.csv",deltas)
    write_csv(OUT/"external_service_counts.csv",external_classes)
    write_csv(OUT/"paired_seed_day.csv",supplemental_uncertainty)
    averages=[]
    for name,arm in product((*SPLITS,"W47_clean"),("M2",*ARMS)):
        group=[g for g in details if (g["population"],g["arm"])==(name,arm)]
        assert len(group)==5
        vals={k:np.mean([g[k] for g in group]) if group[0][k]!="" else "" for k in ("weighted_accuracy_pct","natural_f1_pct","uniform_f1_pct","weekly_saved_prior_f1_pct")}
        averages.append(dict(population=name,arm=arm,n=group[0]["n"],n_classes=group[0]["n_classes"],
            correct_min=min(g["correct"] for g in group),correct_max=max(g["correct"] for g in group),**vals))
    write_csv(OUT/"summary.csv",averages)
    write_json(OUT/"verification.json",dict(locked_checkpoints=len(locks),scored_checkpoints=10,m2_archived=5,
        supplementary_splits=list(SPLITS),cache_count=40,finite_all=True,independent_network_generalization_claim=False))
if __name__=="__main__":
    op=argparse.ArgumentParser()
    op.add_argument("--seeds",type=int,nargs="+",choices=SEEDS);op.add_argument("--summary",action="store_true")
    args=op.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.seeds:predict(args.seeds)
    if args.summary:summarize()
