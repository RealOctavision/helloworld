"""A fresh, single-process CPU model-only batch-1 cost for all five fitted seeds."""
import csv
import io
import json
import platform
import sys
import time

import numpy as np
import torch

from readout import ARMS, C, EXPERIMENT, HERE, PREP, SCHOOL, SEEDS, TEACHER_FITS, arr_sha, file_sha, write_json

sys.path.insert(0, str(SCHOOL))
from models import make_model
sys.path.insert(0, str(EXPERIMENT / "training"))
from model import load_run


def measure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(PREP / "validation.npz") as d:
        rng=np.random.default_rng(20261030)
        ix=np.concatenate([rng.permutation(np.flatnonzero(d["y"]==k))[:6+int(k<8)] for k in range(C)])
        ix=rng.permutation(ix)
        ids=d["id"][ix]
        x=torch.from_numpy(d["X"][ix].astype("float32"))
    assert len(x)==128
    jobs=[(s,arm) for s in SEEDS for arm in ("M2",*ARMS)]
    np.random.default_rng(20261106).shuffle(jobs)
    cfg=json.loads((SCHOOL / "config.json").read_text())
    rows=[]
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        for seed,arm in jobs:
            if arm=="M2":
                cp=TEACHER_FITS / f"M2_s{seed}_n200/best.pt"
                model=make_model("M2",C,seed,cfg,load_pretrained=False).eval()
                model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"])
            else:
                run=EXPERIMENT / "training/runs" / f"{arm}_s{seed}"
                model=load_run(run); cp=run/"best.pt"
            # Save a weight-only deployable state for byte accounting; repo code and framework are external.
            saved=io.BytesIO()
            torch.save({"state_dict":model.state_dict(),"architecture":arm.split("_")[0]},saved)
            deployed_bytes=saved.tell()
            params=sum(p.numel() for p in model.parameters())
            for i in range(128):
                model(x[i:i+1])
            times=np.empty(1000)
            for i in range(len(times)):
                inp=x[i%len(x):i%len(x)+1]
                start=time.perf_counter_ns()
                model(inp)
                times[i]=(time.perf_counter_ns()-start)/1e6
            rows.append(dict(arm=arm,seed=seed,params=params,weight_package_bytes=deployed_bytes,
                weights_buffers_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),
                checkpoint_sha256=file_sha(cp), median_ms=float(np.median(times)),
                p95_ms=float(np.quantile(times,.95)), mean_ms=float(np.mean(times))))
    rows.sort(key=lambda r:(r["arm"],r["seed"]))
    with (HERE/"cpu_cost.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(HERE/"cpu_protocol.json",dict(torch=str(torch.__version__),platform=platform.platform(),
        cpu=platform.machine(),threads=1,interop_threads=1,nnpack=False,device="cpu",precision="float32",batch=1,
        workload="resident torch.Tensor; includes model input transform + network forward; excludes disk, packet arrival and process startup. Concurrent host activity may affect wall times.",
        validation_ids_sha256=arr_sha(ids),validation_samples=len(x),warmup=128,iterations_per_run=1000,
        job_order="seeded permutation", reported_size="torch.save state_dict + architecture, excludes shared code and torch",
        latency_description="per-run median and p95 of batch-1 forward; summary uses mean of the five per-run statistics"))
if __name__=="__main__":
    measure()
