"""Uniform model-only CPU latency tests and independent compact checkpoint replay."""
import csv
import io
import json
import platform
import sys
import time

import numpy as np
import torch
from assess import HERE, PRED, SEEDS, MONTHS, ARMS, C, PREP, lock_all, arr_sha, file_sha, write_json, write_csv
from factor_model import load_compact
from readout import SCHOOL, TEACHER_FITS
sys.path.insert(0,str(SCHOOL))
from models import make_model


def measure():
    locked=lock_all()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.nnpack.enabled=False
    with np.load(PREP/"validation.npz") as data:
        rng=np.random.default_rng(20261030)
        ix=np.concatenate([rng.permutation(np.flatnonzero(data["y"]==k))[:6+int(k<8)] for k in range(C)])
        ix=rng.permutation(ix)
        x=torch.from_numpy(data["X"][ix].astype("float32")); ids=data["id"][ix]
    assert len(ix)==128
    original=json.loads((HERE.parent/"evaluation/cpu_protocol.json").read_text())
    assert arr_sha(ids)==original["validation_ids_sha256"]
    jobs=[(s,arm) for s in SEEDS for arm in ("M2",*ARMS)]
    np.random.default_rng(20261106).shuffle(jobs)
    cfg=json.loads((SCHOOL/"config.json").read_text())
    rows=[]
    for seed,arm in jobs:
        if arm=="M2":
            cp=TEACHER_FITS/f"M2_s{seed}_n200/best.pt"
            model=make_model("M2",20,seed,cfg,load_pretrained=False)
            model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"]);model.eval()
            state=io.BytesIO();torch.save(dict(architecture=arm,state_dict=model.state_dict()),state)
            deploy_bytes=state.tell()
        else:
            cp=HERE/locked[arm,seed]["checkpoint"]
            model=load_compact(cp)
            deploy_bytes=cp.stat().st_size
        with torch.inference_mode():
            for i in range(128): model(x[i:i+1])
            times=[]
            for i in range(1000):
                v=x[i%128:i%128+1]
                start=time.perf_counter_ns()
                model(v)
                times.append((time.perf_counter_ns()-start)/1e6)
        rows.append(dict(seed=seed,arm=arm,params=sum(p.numel() for p in model.parameters()),
            deployment_checkpoint_bytes=deploy_bytes,weight_buffer_tensor_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),
            cpu_b1_p50_ms=np.median(times),cpu_b1_p95_ms=np.quantile(times,.95),sha256=file_sha(cp)))
    write_csv(HERE/"cost.csv",sorted(rows,key=lambda a:(a["arm"],a["seed"])))
    write_json(HERE/"cost_protocol.json",dict(**{k:original[k] for k in ("validation_ids_sha256","validation_samples","warmup","iterations_per_run","workload","device","precision","batch","threads","interop_threads","nnpack")},
        platform=platform.platform(),torch=str(torch.__version__),size="Each compact checkpoint is directly deployable; M2 package reserializes only the original deployable state and architecture."))


def replay():
    locked=lock_all()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    results=[]
    for month in MONTHS:
        with np.load(PREP/f"evaluation_{month}.npz") as data:
            rng=np.random.default_rng(20261106+int(month)); y=data["y"]
            ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==i),8,replace=False) for i in range(C)]))
            x=torch.from_numpy(data["X"][ix].astype("float32"));ids=data["id"][ix]
        for arm in ARMS:
            for seed in SEEDS:
                rec=locked[arm,seed]
                model=load_compact(HERE/rec["checkpoint"])
                with torch.inference_mode():
                    z=torch.cat([model(v) for v in x.split(13)])
                expected=np.load(PRED/f"{arm}_s{seed}_{month}.npy")[ix]
                mismatch=int(np.count_nonzero(z.argmax(1).numpy()!=expected))
                assert mismatch==0
                results.append(dict(arm=arm,seed=seed,month=month,rows=len(ix),indices_sha256=arr_sha(ix),
                                   ids_sha256=arr_sha(ids),mismatch=mismatch))
    write_csv(HERE/"replay.csv",results)


if __name__=="__main__":
    if sys.argv[1:]==["measure"]: measure()
    elif sys.argv[1:]==["replay"]: replay()
    else: raise SystemExit("Expected measure or replay")
