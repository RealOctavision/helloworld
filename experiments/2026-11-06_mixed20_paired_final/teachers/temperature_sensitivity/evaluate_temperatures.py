"""Open April/May only after all temperature choices have been committed from February."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from train_temperatures import ARMS, TEMPS, SEEDS, OUT, PRIMARY, source, fit, PositionStudent
sys.path.insert(0,str(PRIMARY.parent/"evaluation"))
from readout import full_meta, get_prediction, PREP, MONTHS, arr_sha
from summarize import scores, write_csv

def per_seed_lock():
    selection=json.loads((OUT/"selection_lock.json").read_text())
    assert selection["protocol_sha256"]==fit.sha(OUT/"protocol.json")
    choices={}
    for arm in ARMS:
        choices[arm]={}
        for s in SEEDS:
            def rank(t):
                m=selection["checkpoints"][f"{arm}_T{t}_s{s}"]
                return (m["feb_natural"],-m["feb_ce"],-m["selected_epoch"],-t)
            choices[arm][str(s)]=max(TEMPS,key=rank)
    fit.write_json(OUT/"per_seed_lock.json",dict(shared_lock_sha256=fit.sha(OUT/"selection_lock.json"),
                                               selection_rule_sha256=fit.sha(OUT/"per_seed_amendment.json"),
                                               choices=choices))

def workers(idx):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    sel=json.loads((OUT/"selection_lock.json").read_text())
    assert json.loads((OUT/"per_seed_lock.json").read_text())["shared_lock_sha256"]==fit.sha(OUT/"selection_lock.json")
    tasks=list(product(ARMS,SEEDS,(2,4)))[idx::2]
    for month in MONTHS:
        meta=full_meta(month)
        with np.load(PREP/f"evaluation_{month}.npz") as f:
            raw=f["X"]
        for arm,seed,t in tasks:
            train=source(arm,seed,t)
            ck=train/"best.pt"
            assert fit.sha(ck)==sel["checkpoints"][f"{arm}_T{t}_s{seed}"]["checkpoint_sha256"]
            folder=OUT/"predictions"
            folder.mkdir(exist_ok=True)
            path=folder/f"{arm}_T{t}_s{seed}_{month}.npy"
            record=path.with_suffix(".json")
            if record.exists():
                r=json.loads(record.read_text())
                assert r["prediction_sha256"]==fit.sha(path) and r["checkpoint_sha256"]==fit.sha(ck)
                continue
            state=torch.load(ck,weights_only=True,map_location="cpu")
            assert state["arm"]==arm and state["seed"]==seed
            model=PositionStudent("B").eval()
            model.load_state_dict(state["model"],strict=True)
            pred=np.empty(len(raw),dtype=np.uint8)
            with torch.inference_mode():
                for i in range(0,len(raw),128):
                    logits=model(torch.from_numpy(raw[i:i+128]).float())
                    assert logits.isfinite().all()
                    pred[i:i+len(logits)]=logits.argmax(1).numpy().astype("u1")
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.save(f,pred,allow_pickle=False)
            temp.replace(path)
            fit.write_json(record,dict(arm=arm,seed=seed,temperature=t,month=month,checkpoint_sha256=fit.sha(ck),
                                       prediction_sha256=fit.sha(path),source_ids_sha256=arr_sha(meta["id"]),y_sha256=arr_sha(meta["y"])))
            print("scored",arm,t,seed,month,flush=True)

def get(arm,t,s,month,meta,selection):
    if t==1 or arm=="B_CE" or arm=="M2":
        p,m=get_prediction(arm,s,month,meta)
        if arm in ARMS:
            assert selection["checkpoints"][f"{arm}_T{t}_s{s}"]["checkpoint_sha256"]==m["checkpt_sha256"]
        return p
    path=OUT/"predictions"/f"{arm}_T{t}_s{s}_{month}.npy"
    m=json.loads(path.with_suffix(".json").read_text())
    assert m["prediction_sha256"]==fit.sha(path) and m["source_ids_sha256"]==arr_sha(meta["id"]) and m["y_sha256"]==arr_sha(meta["y"])
    return np.load(path,allow_pickle=False)

def summarize():
    shared=json.loads((OUT/"selection_lock.json").read_text())
    paired=json.loads((OUT/"per_seed_lock.json").read_text())
    cols=["natural_f1","uniform_f1","accuracy"]
    all_rows=[]; summary_rows=[]; paired_rows=[]; effects=[]
    for month in MONTHS:
        meta=full_meta(month)
        outputs={}
        for a in ("B_CE","M2",*ARMS):
            for s in SEEDS:
                for t in TEMPS if a in ARMS else [1]:
                    outputs[a,t,s]=get(a,t,s,month,meta,shared).astype("i4",copy=False)
        for split,mask in [("school_full",np.ones(len(meta["y"]),bool)),("historical_common",meta["common"])]:
            y=meta["y"][mask].astype("i8"); days,di=np.unique(meta["day"][mask],return_inverse=True)
            D=len(days)
            values={}; daily={}
            for k,p in outputs.items():
                cm=np.bincount(di*400+y*20+p[mask],minlength=D*400).reshape(D,20,20)
                assert cm.sum()==len(y)
                daily[k]=cm
                v=scores(cm.sum(axis=0))*100
                assert abs(v[0]-f1_score(y,p[mask],average="macro",labels=np.arange(20))*100)<2e-8
                values[k]=v
            choices={}
            for a in ARMS:
                mapping={f"fixed_T{t}":{s:t for s in SEEDS} for t in TEMPS}
                mapping["feb_shared"]={s:shared["choices"][a]["chosen_temperature"] for s in SEEDS}
                mapping["feb_per_seed"]={s:paired["choices"][a][str(s)] for s in SEEDS}
                for policy,opt in mapping.items():
                    choices[a,policy]=opt
                    vals=np.stack([values[a,opt[s],s] for s in SEEDS])
                    ce=np.stack([values["B_CE",1,s] for s in SEEDS])
                    m2=np.stack([values["M2",1,s] for s in SEEDS])
                    t1=np.stack([values[a,1,s] for s in SEEDS])
                    for j,s in enumerate(SEEDS):
                        all_rows.append(dict(split=split,month=month,source=a,policy=policy,seed=s,selected_T=opt[s],
                            n=len(y),**{c+"_pct":float(vals[j,i]) for i,c in enumerate(cols)},delta_natural_vs_CE_pp=float(vals[j,0]-ce[j,0]),
                            M2_minus_student_natural_pp=float(m2[j,0]-vals[j,0]),delta_natural_vs_T1_pp=float(vals[j,0]-t1[j,0])))
                    summary_rows.append(dict(split=split,month=month,source=a,policy=policy,temperatures="_".join(str(opt[s]) for s in SEEDS),
                        **{c+"_mean_pct":float(vals[:,i].mean()) for i,c in enumerate(cols)},delta_natural_vs_CE_pp=float((vals[:,0]-ce[:,0]).mean()),
                        M2_minus_student_natural_pp=float((m2[:,0]-vals[:,0]).mean()),M2_gap_le_2_seed_count=int((m2[:,0]-vals[:,0]<=2).sum()),
                        size_shrink=695593/49308,teacher_label_budget_eligible=a!="B_newKD",
                        delta_natural_vs_T1_pp=float((vals[:,0]-t1[:,0]).mean())))
            # Date-only paired percentile intervals, fixed five training seeds (exploratory).
            rng=np.random.default_rng(20261106+int(month))
            counts=rng.multinomial(D,np.full(D,1/D),size=2000).astype(float)
            boot={}
            for a,opt in choices.items():
                b=[]
                for s,t in opt.items():
                    day_counts=daily[a[0],t,s].reshape(D,400)
                    # chunk so five teachers/temperatures do not require a large resident bootstrap tensor.
                    each=[]
                    for c in np.array_split(counts,10):
                        each.append(scores((c@day_counts).reshape(len(c),20,20))[:,0]*100)
                    b.append(np.concatenate(each))
                boot[a]=np.mean(b,axis=0)
            for policy in ["fixed_T1","fixed_T2","fixed_T4","feb_shared","feb_per_seed"]:
                for u,v in (("B_strictKD","B_oldKD"),("B_newKD","B_oldKD"),("B_newKD","B_strictKD")):
                    deltas=[]
                    for s in SEEDS:
                        tu,tv=choices[u,policy][s],choices[v,policy][s]
                        delta=values[u,tu,s]-values[v,tv,s]
                        deltas.append(delta)
                        paired_rows.append(dict(split=split,month=month,policy=policy,seed=s,left=u,right=v,left_T=tu,right_T=tv,
                                                **{c+"_delta_pp":float(delta[i]) for i,c in enumerate(cols)}))
                    ds=np.stack(deltas);interval=np.percentile(boot[u,policy]-boot[v,policy],[2.5,97.5])
                    effects.append(dict(split=split,month=month,policy=policy,left=u,right=v,
                                        mean_natural_delta_pp=float(ds[:,0].mean()),positive_seeds=int((ds[:,0]>0).sum()),
                                        mean_uniform_delta_pp=float(ds[:,1].mean()),mean_accuracy_delta_pp=float(ds[:,2].mean()),
                                        day_95low=float(interval[0]),day_95high=float(interval[1])))
    for path,rows in [("per_seed",all_rows),("summary",summary_rows),("paired_seeds",paired_rows),("paired_effects",effects)]:
        write_csv(OUT/f"{path}.csv",rows)
    fit.write_json(OUT/"evaluation.json",dict(shared_lock_sha256=fit.sha(OUT/"selection_lock.json"),
                   seed_lock_sha256=fit.sha(OUT/"per_seed_lock.json"),outputs={p:fit.sha(OUT/p) for p in ["per_seed.csv","summary.csv","paired_seeds.csv","paired_effects.csv"]},
                   bootstrap="2000 matched within-month calendar day resamples, shared across fixed five seeds, unadjusted exploratory intervals"))

def run():
    wait_until=time.monotonic()+45*60
    while not (OUT/"selection_lock.json").exists():
        if time.monotonic()>wait_until:raise TimeoutError("Training selection not locked")
        time.sleep(3)
    per_seed_lock()
    children=[]
    for worker in (0,1):
        log=(OUT/f"score{worker}.log").open("a")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1")
        p=subprocess.Popen([sys.executable,"-u",str(Path(__file__)),"--worker",str(worker)],stdout=log,stderr=subprocess.STDOUT,env=env)
        children.append((p,log))
    status=[]
    for p,log in children:
        status.append(p.wait());log.close()
    if any(status):raise RuntimeError(f"Workers failed {status}. Inspect score0/1.log")
    with threadpool_limits(limits=1):summarize()
    print("Sensitivity evaluation complete",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--worker",type=int,choices=(0,1));ap.add_argument("--summarize",action="store_true")
    a=ap.parse_args()
    if a.worker is not None:workers(a.worker)
    elif a.summarize:
        with threadpool_limits(limits=1):summarize()
    else:run()
