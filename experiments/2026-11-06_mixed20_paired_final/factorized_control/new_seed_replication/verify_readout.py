"""Independent sklearn check for every reported source/row mask/model/seed cell."""
import csv
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

from teacher import HERE,write_json
sys.path.insert(0,str(HERE/"readout"))
from read_new import dataset

def verify():
    short=HERE/"readout";long=HERE/"long_control/readout"
    with (long/"per_seed.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==90
    largest=0.
    for src in ("202504","202505","S_May"):
        _,meta,_=dataset(src);y=meta["y"].astype(int);w=meta.get("weight",np.ones(len(y)))
        clean=np.load(short/f"clean_{src}.npy")
        for r in (r for r in rows if r["source"]==src):
            keep=clean if r["split"]=="fit_val_clean" else np.ones(len(y),dtype=bool)
            arm=r["arm"];seed=int(r["seed"])
            p=np.load((long if arm=="I_KD_50" else short)/"predictions"/f"{arm}_s{seed}_{src}.npy")[keep]
            lab=y[keep];weights=w[keep];uniform=weights/np.bincount(lab,weights=weights,minlength=20)[lab]
            got=100*np.array([f1_score(lab,p,average="macro",sample_weight=weights),
                f1_score(lab,p,average="macro",sample_weight=uniform),accuracy_score(lab,p,sample_weight=weights)])
            diff=np.max(abs(got-np.array([float(r[k]) for k in ("natural_f1","uniform_f1","accuracy")])))
            assert diff<1e-8
            largest=max(largest,float(diff))
    write_json(HERE/"readout_verification.json",dict(seeds=5,model_conditions=3,sources=3,masks=2,
        per_seed_cells=len(rows),metric_values_checked=len(rows)*3,sklearn_max_error_pp=largest,
        cohort_integrity="SHA, class and row order verified in original readout and long-score scripts; sklearn independently rebuilt three metrics from raw labels, weights and predictions."))
if __name__=="__main__":verify()
