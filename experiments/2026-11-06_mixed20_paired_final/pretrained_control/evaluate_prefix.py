"""Evaluate all frozen supplementary runs on identical April and May populations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from public_prefix import ARMS, HERE, ROOT, file_sha, load_prefix_run
sys.path.insert(0, str(HERE.parent / "evaluation"))
import readout as shared_readout
from readout import PREP, MONTHS, SEEDS, full_meta, write_json
from summarize import scores, NAMES, write_csv

PRED = HERE / "predictions"


def validate_lock():
    """Keep test outputs separate until all three fits for every seed are locked."""
    protocol_hash = file_sha(HERE / "protocol.json")
    for seed in SEEDS:
        runs = [json.loads((HERE/"runs"/f"{arm}_s{seed}"/"metrics.json").read_text()) for arm in ARMS]
        assert {run["protocol_sha256"] for run in runs} == {protocol_hash}
        for key in ("head_init_sha256", "train_ids_sha256", "val_ids_sha256", "steps"):
            assert len({run[key] for run in runs}) == 1
        assert runs[1]["encoder_init_sha256"] == runs[2]["encoder_init_sha256"]
        assert runs[0]["encoder_init_sha256"] != runs[1]["encoder_init_sha256"]
        assert all(run["parameters"] == 85096 and run["buffer_entries"] == 2665 for run in runs)


@torch.inference_mode()
def predict(seed):
    validate_lock()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    PRED.mkdir(exist_ok=True)
    for month in MONTHS:
        meta=full_meta(month)
        with np.load(PREP / f"evaluation_{month}.npz") as data:
            x=data["X"]
            assert np.array_equal(data["id"],meta["id"]) and np.array_equal(data["y"],meta["y"])
        for arm in ARMS:
            name=f"{arm}_s{seed}_{month}"
            job=HERE/"runs"/f"{arm}_s{seed}"
            checkpoint=file_sha(job/"best.pt")
            out=PRED/f"{name}.npy"
            meta_file=PRED/f"{name}.json"
            if meta_file.exists():
                previous=json.loads(meta_file.read_text())
                assert previous["checkpoint_sha256"]==checkpoint and file_sha(out)==previous["prediction_sha256"]
                continue
            start=time.monotonic()
            model=load_prefix_run(job)
            labels=np.empty(len(x),dtype=np.uint8)
            for i in range(0,len(x),128):
                z=model(torch.from_numpy(x[i:i+128]).float())
                if not z.isfinite().all():
                    raise ValueError(f"Non-finite logits {name}")
                labels[i:i+len(z)]=z.argmax(1).numpy()
            tmp=out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,labels,allow_pickle=False)
            tmp.replace(out)
            write_json(meta_file,{"prediction_sha256":file_sha(out),"checkpoint_sha256":checkpoint,
                        "id_sha256":shared_readout.arr_sha(meta["id"]),
                        "y_sha256":shared_readout.arr_sha(meta["y"]),
                        "rows":len(labels),"seconds":time.monotonic()-start})
            print(name,len(labels),flush=True)


def summarize():
    rows,aggs,contrast_rows=[],[],[]
    contrasts={
        "public_init_minus_random":("P_publicCE","P_randomCE"),
        "public_oldKD_minus_public_CE":("P_publicOldKD","P_publicCE"),
        "M2_minus_random":("M2","P_randomCE"),
        "M2_minus_public":("M2","P_publicCE"),
        "M2_minus_public_oldKD":("M2","P_publicOldKD"),
    }
    for month in MONTHS:
        meta=full_meta(month)
        days, day_idx=np.unique(meta["day"],return_inverse=True)
        rng=np.random.default_rng(20261106+int(month))
        day_weights=rng.multinomial(len(days),np.ones(len(days))/len(days),2000).astype(float)
        for split in ("school_full","historical_common"):
            keep=np.ones(len(meta["id"]),bool) if split=="school_full" else meta["common"]
            y=meta["y"][keep].astype(np.int32)
            idx=day_idx[keep].astype(np.int32)
            points,boots={},{}
            for arm in ("M2",)+ARMS:
                points[arm],boots[arm]=[],[]
                for seed in SEEDS:
                    if arm=="M2":
                        pred,_=shared_readout.get_prediction("M2",seed,month,meta)
                    else:
                        stem=f"{arm}_s{seed}_{month}"
                        source=PRED/f"{stem}.npy"
                        info=json.loads((PRED/f"{stem}.json").read_text())
                        assert info["prediction_sha256"]==file_sha(source)
                        assert info["id_sha256"]==shared_readout.arr_sha(meta["id"])
                        assert info["y_sha256"]==shared_readout.arr_sha(meta["y"])
                        pred=np.load(source)
                    cm=np.bincount(idx*400+y*20+pred[keep],minlength=len(days)*400).reshape(len(days),20,20)
                    value=scores(cm.sum(0))*100
                    resample=(day_weights @ cm.reshape(len(days),-1)).reshape(-1,20,20)
                    points[arm].append(value)
                    boots[arm].append(scores(resample)*100)
                    row={"month":month,"split":split,"seed":seed,"arm":arm,"rows":len(y),
                         **{f"{n}_pct":float(v) for n,v in zip(NAMES,value)}}
                    if arm!="M2":
                        gap=points["M2"][seed-201][0]-value[0]
                        row.update({"M2_gap_pp":gap,"param_ratio":695593/85096,"meets_both":bool(gap<=2)})
                    else:
                        row.update({"M2_gap_pp":0.,"param_ratio":1.,"meets_both":""})
                    rows.append(row)
                points[arm]=np.stack(points[arm])
                boots[arm]=np.mean(boots[arm],axis=0)
                diffs=points["M2"][:,0]-points[arm][:,0]
                aggs.append({"month":month,"split":split,"arm":arm,"student_params":695593 if arm=="M2" else 85096,
                             **{f"{n}_pct":float(v) for n,v in zip(NAMES,points[arm].mean(0))},
                             "M2_gap_pp":float(diffs.mean()),"goal_passing_seeds":int((diffs<=2).sum()) if arm!="M2" else ""})
            for name,(to,from_) in contrasts.items():
                a=points[to]-points[from_]
                ci=np.quantile(boots[to]-boots[from_],[.025,.975],axis=0)
                for j,metric in enumerate(NAMES):
                    contrast_rows.append({"month":month,"split":split,"contrast":name,"metric":metric,
                                    "difference_pp":a[:,j].mean(),"date_bootstrap_low_pp":ci[0,j],
                                    "date_bootstrap_high_pp":ci[1,j],"positive_seeds":int((a[:,j]>0).sum())})
    write_csv(HERE/"per_seed.csv",rows)
    write_csv(HERE/"aggregates.csv",aggs)
    write_csv(HERE/"contrasts.csv",contrast_rows)
    print("Saved",len(rows),"seed cells and",len(contrast_rows),"contrasts.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=SEEDS)
    cli.add_argument("--summarize",action="store_true")
    args=cli.parse_args()
    if args.summarize:
        summarize()
    elif args.seed:
        predict(args.seed)
    else:
        cli.error("Choose --seed or --summarize")
