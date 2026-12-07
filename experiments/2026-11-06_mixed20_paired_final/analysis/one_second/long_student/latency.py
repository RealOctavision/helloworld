"""Paired model-only benchmark of the selected 50-epoch compact student and its original teacher."""
import json
import platform
import time
from pathlib import Path
import sys
import io

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from replay import EXP, PREP, SEEDS, arr_sha, file_sha, load_compact, model_for, weights, write_csv,write_json


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.enabled=False
    rng=np.random.default_rng(20261030)
    with np.load(PREP/"validation.npz") as f:
        y=f["y"]
        indices=np.concatenate([rng.permutation(np.flatnonzero(y==k))[:6+int(k<8)] for k in range(20)])
        indices=rng.permutation(indices)
        x=torch.from_numpy(f["X"][indices]).float()
        ids=f["id"][indices]
    assert arr_sha(ids)==json.loads((EXP/"evaluation/cpu_protocol.json").read_text())["validation_ids_sha256"]
    pairs={}
    meta={}
    for seed in SEEDS:
        for arm in ("M2","I_KD_50"):
            if arm=="M2":
                path=weights("M2",seed)
                model=model_for("M2",seed)
                buf=io.BytesIO()
                torch.save(dict(architecture="M2",state_dict=model.state_dict()),buf)
                bytes_on_disk=buf.tell()
            else:
                path=EXP/"factorized_control/init_control/runs"/f"s{seed}/I_KD_50.pt"
                model=load_compact(path)
                bytes_on_disk=path.stat().st_size
            pairs[seed,arm]=model
            meta[seed,arm]=dict(arm=arm,seed=seed,params=sum(p.numel() for p in model.parameters()),
                       deployment_bytes=bytes_on_disk,checkpoint_sha256=file_sha(path))
    keys=list(pairs)
    times={key:[] for key in keys}
    for key in keys:
        for sample in x:
            pairs[key](sample[None])
    # Complete each timing block on one loaded model; rotate models between blocks.
    for block in range(10):
        for index in rng.permutation(len(keys)):
            key=keys[index]
            for i in range(100):
                sample=x[(block*100+i)%len(x)][None]
                start=time.perf_counter_ns()
                pairs[key](sample)
                times[key].append((time.perf_counter_ns()-start)/1e6)
    rows=[]
    for key in keys:
        rows.append(dict(**meta[key],p50_ms=float(np.median(times[key])),
                         p95_ms=float(np.quantile(times[key],.95)),n=len(times[key])))
    write_csv(HERE/"long_cpu.csv",rows)
    summary={a:{k:float(np.mean([r[k] for r in rows if r["arm"]==a])) for k in ("p50_ms","p95_ms","deployment_bytes")} for a in ("M2","I_KD_50")}
    write_json(HERE/"long_cpu.json",dict(platform=platform.platform(),processor=platform.machine(),
              torch_version=str(torch.__version__),dtype="fp32",batch=1,threads=1,interop=1,nnpack=False,
              validation_ids_sha=arr_sha(ids),warmup_per_model=128,n_per_model=1000,inputs="Prepared resident 30-packet February tensors. Randomized interleaving of 100-forward blocks across both models and all five seeds. Excludes observation, feature extraction, scheduling and UI. Concurrent workstation load possible.",
              summary=summary))
    print(summary)


if __name__=="__main__":
    main()
