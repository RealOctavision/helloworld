"""Evaluation is unlocked only once all 15 selected states have been validated."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from factor_model import load_compact

HERE = Path(__file__).resolve().parent
PRED = HERE / "predictions"
sys.path.insert(0, str(HERE.parent / "evaluation"))
from readout import SEEDS, MONTHS, PREP, C, arr_sha, file_sha, write_json, full_meta, get_prediction
from summarize import NAMES, SPLITS, scores, service_f1, write_csv, aggregate

ARMS = ("D0", "D_CE", "D_KD")


def lock_all():
    design = json.loads((HERE / "design_lock.json").read_text())
    for name, expected in design["spec_files_sha256"].items():
        assert file_sha(HERE / name) == expected
    records = {}
    for seed in SEEDS:
        folder = HERE / "runs" / f"s{seed}"
        done = json.loads((folder / "done.json").read_text())
        assert done["seed"] == seed and done["source_sha256"] == design["spec_files_sha256"]
        for arm in ARMS:
            path = folder / f"{arm}.pt"
            ckpt = done["outputs"][arm]
            assert file_sha(path) == ckpt["sha256"]
            state = torch.load(path, map_location="cpu", weights_only=True)
            assert (state["arm"], state["seed"], state["epoch"]) == (arm, seed, ckpt["epoch"])
            model = load_compact(path)
            assert sum(p.numel() for p in model.parameters()) == done["n_params"]
            assert 695593 / done["n_params"] >= 5
            records[arm, seed] = dict(checkpoint=str(path.relative_to(HERE)), sha256=ckpt["sha256"],
                                      epoch=ckpt["epoch"], params=done["n_params"], val_f1=ckpt["score"]["f1"])
    return records


def infer(seeds, batch):
    locked = lock_all()
    PRED.mkdir(exist_ok=True)
    with torch.inference_mode():
        for month in MONTHS:
            meta = full_meta(month)
            with np.load(PREP / f"evaluation_{month}.npz") as d:
                x = d["X"]
            for seed in seeds:
                for arm in ARMS:
                    rec = locked[arm, seed]
                    name = f"{arm}_s{seed}_{month}"
                    path = PRED / (name + ".npy")
                    record = PRED / (name + ".json")
                    if record.exists():
                        prev = json.loads(record.read_text())
                        assert prev["pred_sha256"] == file_sha(path) and prev["sha256"] == rec["sha256"]
                        continue
                    model = load_compact(HERE / rec["checkpoint"])
                    ticks = time.monotonic()
                    p = np.empty(len(x), dtype="u1")
                    for offset in range(0, len(x), batch):
                        z = model(torch.from_numpy(x[offset:offset+batch]).float())
                        if not torch.isfinite(z).all():
                            raise RuntimeError(f"Nonfinite prediction {name}, {offset}")
                        p[offset:offset+len(z)] = z.argmax(1).cpu().numpy()
                    tmp=path.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.save(f, p, allow_pickle=False)
                    tmp.replace(path)
                    write_json(record, dict(**rec, arm=arm, seed=seed, month=month, n=len(x), batch=batch,
                        seconds=time.monotonic()-ticks, ordered_ids_sha256=arr_sha(meta["id"]),
                        ordered_labels_sha256=arr_sha(meta["y"]), pred_sha256=file_sha(path)))
                    print("scored", name, flush=True)


def summarize():
    from sklearn.metrics import f1_score, accuracy_score
    locked = lock_all()
    rows=[]; kpis=[]; contrasts=[]; services=[]; verified=[]; source_runs=[]
    for month in MONTHS:
        meta = full_meta(month)
        days, ix = np.unique(meta["day"], return_inverse=True)
        nd = len(days)
        rng = np.random.default_rng(20261106+int(month))
        weights = rng.multinomial(nd, np.full(nd,1/nd),2000).astype(float)
        seedw = rng.multinomial(5,np.ones(5)/5,2000).T[:,:,None]/5
        predictions = {}
        for seed in SEEDS:
            predictions["M2",seed] = get_prediction("M2", seed, month,meta)[0]
            for arm in ARMS:
                name = f"{arm}_s{seed}_{month}"
                record=json.loads((PRED / (name+".json")).read_text())
                path=PRED / (name+".npy")
                assert file_sha(path)==record["pred_sha256"]
                assert record["sha256"]==locked[arm,seed]["sha256"]
                assert record["ordered_ids_sha256"]==arr_sha(meta["id"])
                assert record["ordered_labels_sha256"]==arr_sha(meta["y"])
                pred=np.load(path)
                assert pred.shape==meta["y"].shape and pred.max()<20
                predictions[arm,seed]=pred
        for split in SPLITS:
            mask=np.ones(len(ix),dtype=bool) if split=="school_full" else meta["common"]
            y=meta["y"][mask].astype("i4"); d=ix[mask].astype("i4")
            points={};boot={}
            for (arm,seed), pred in predictions.items():
                p=pred[mask]
                daily=np.bincount(d*C*C+y*C+p,minlength=nd*C*C).reshape(nd,C,C)
                cm=daily.sum(0);point=100*scores(cm)
                points[arm,seed]=point
                ref=np.array([f1_score(y,p,average="macro"), f1_score(y,p,average="macro",
                    sample_weight=1/np.bincount(y,minlength=C)[y]), accuracy_score(y,p)])*100
                err=np.abs(point-ref).max()
                assert err<1e-8
                verified.append(float(err))
                boot[arm,seed]=100*scores((weights@daily.reshape(nd,-1)).reshape(-1,C,C))
                rows.append(dict(split=split,month=month,arm=arm,seed=seed,n=len(y),
                    **{n+"_pct":float(v) for n,v in zip(NAMES,point)}))
                for i, v in enumerate(service_f1(cm)):
                    from readout import CLASSES
                    services.append(dict(split=split,month=month,seed=seed,arm=arm,service=CLASSES[i],
                        support=int(cm[i].sum()),f1_pct=100*v))
            for arm in ARMS:
                for seed in SEEDS:
                    loss=points["M2",seed][0]-points[arm,seed][0]
                    rec=locked[arm,seed]
                    ratio=695593/rec["params"]
                    kpis.append(dict(split=split,month=month,arm=arm,seed=seed,teacher_natural_f1_pct=points["M2",seed][0],
                        student_natural_f1_pct=points[arm,seed][0],gap_pp=loss,params=rec["params"],size_ratio=ratio,
                        gap_pass=loss<=2,size_pass=ratio>=5,joint_pass=loss<=2 and ratio>=5))
            for a,b in (("M2","D_KD"),("M2","D_CE"),("M2","D0"),("D_KD","D_CE"),("D_KD","D0"),("D_CE","D0")):
                pt=np.stack([points[a,s]-points[b,s] for s in SEEDS])
                diff=np.stack([boot[a,s]-boot[b,s] for s in SEEDS]);cross=(diff*seedw).sum(axis=0)
                ci=np.quantile(cross,[.025,.975],axis=0)
                for i,n in enumerate(NAMES):
                    contrasts.append(dict(split=split,month=month,term=f"{a} minus {b}",metric=n,
                        mean_pp=pt[:,i].mean(),seed_min_pp=pt[:,i].min(),seed_max_pp=pt[:,i].max(),seeds_positive=int((pt[:,i]>0).sum()),
                        crossed_ci95_low_pp=ci[0,i],crossed_ci95_high_pp=ci[1,i]))
    for (arm,seed),rec in locked.items():
        source_runs.append(dict(arm=arm,seed=seed,**rec))
    for name, group in (("per_seed",rows),("summary",aggregate(rows)),("school_kpi",kpis),
            ("paired",contrasts),("services",services),("selected_checkpoints",source_runs)):
        write_csv(HERE/(name+".csv"),group)
    write_json(HERE/"verification.json",dict(checkpoint_locks=len(locked),prediction_files=30,expected_cells=80,
        metrics_checked=3*len(verified),sklearn_max_error_pp=max(verified),
        split_method="all official rows plus secondary historical common intersection with identical IDs in order"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS)
    parser.add_argument("--summary",action="store_true")
    parser.add_argument("--batch",type=int,default=96)
    a=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.seeds: infer(a.seeds,a.batch)
    if a.summary: summarize()
