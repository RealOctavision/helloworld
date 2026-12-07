"""Independent natural/uniform metrics and stratified inference spot check for the completed readout."""
import csv
import hashlib
import json
import sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from readout import ARMS, C, EXPERIMENT, HERE, HIST, MONTHS, PREP, SEEDS, full_meta, get_prediction, write_json
sys.path.insert(0, str(EXPERIMENT / "training"))
from model import load_run

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (HERE/"per_seed.csv").open() as f:
        ref={(r["split"],r["month"],r["arm"],int(r["seed"])):r for r in csv.DictReader(f)}
    worst=0.; checked=0; spots=0; near_ties=[]
    with torch.inference_mode():
        for m in MONTHS:
            meta=full_meta(m)
            with np.load(PREP/f"evaluation_{m}.npz") as d:
                x=d["X"]
            rng=np.random.default_rng(20261106+int(m))
            ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(meta["y"]==c),4,replace=False) for c in range(C)]))
            for arm in (*HIST,*ARMS,"strict","expanded"):
                for seed in ((301,) if arm=="expanded" else SEEDS):
                    pred,rec=get_prediction(arm,seed,m,meta)
                    if arm in ARMS:
                        model=load_run(EXPERIMENT/"training/runs"/f"{arm}_s{seed}")
                        assert sum(p.numel() for p in model.parameters())==rec["parameters"]
                        logits=model(torch.from_numpy(x[ix].astype("f4")))
                        top=logits.topk(2,dim=-1)
                        mismatch=np.flatnonzero(logits.argmax(-1).numpy()!=pred[ix])
                        for j in mismatch:
                            margin=float(top.values[j,0]-top.values[j,1])
                            assert margin<1e-4
                            near_ties.append(dict(month=m,arm=arm,seed=seed,id=int(meta["id"][ix[j]]),margin=margin))
                        spots+=len(ix)
                    for label,mask in (("school_full",slice(None)),("historical_common",meta["common"])):
                        y=meta["y"][mask];p=pred[mask];w=1/np.bincount(y,minlength=C)[y]
                        scores=[f1_score(y,p,average="macro"),f1_score(y,p,average="macro",sample_weight=w),accuracy_score(y,p)]
                        record=ref[label,m,arm,seed]
                        for name,score in zip(["natural_f1","uniform_f1","accuracy"],scores):
                            err=abs(float(record[name+"_pct"])-100*score);worst=max(worst,err)
                            assert err<1e-8
                        checked+=1
    write_json(HERE/"verification.json",dict(metric_cells=checked,max_difference_pp=worst,
        checked_prediction_records=spots,argmax_ties=near_ties,independent_metrics="sklearn f1_score & accuracy_score",
        inference_check="4 pseudorandom rows per service per month per fresh student vs verified weight package"))
if __name__=="__main__":
    main()
