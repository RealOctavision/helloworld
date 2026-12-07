"""Model-only latency on resident deadline-cropped validation tensors, measured separately."""
import platform
import time

import numpy as np
import torch

from replay import ARMS, HERE, PREP, SEEDS, arr_sha, file_sha, locked, model_for, prefix, weights, write_csv, write_json


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    protocol=locked()
    with np.load(PREP/"validation.npz") as d:
        rng=np.random.default_rng(100020261106)
        ix=np.concatenate([rng.permutation(np.flatnonzero(d["y"]==i))[:32] for i in range(20)])
        ix=rng.permutation(ix)
        clipped,_,_=prefix(d["X"][ix])
        ids=d["id"][ix]
    samples=[x.unsqueeze(0) for x in torch.from_numpy(clipped).float()]
    entries=[(arm,seed) for arm in ARMS for seed in SEEDS]
    rng.shuffle(entries)
    models=[model_for(a,s) for a,s in entries]
    for m in models:
        for x in samples[:64]: m(x)
    times=np.empty((len(entries),len(samples)))
    # Interleave all four architectures and all five seeds with identical samples.
    for j,x in enumerate(samples):
        for k in rng.permutation(len(entries)):
            start=time.perf_counter_ns()
            models[k](x)
            times[k,j]=(time.perf_counter_ns()-start)/1e6
    rows=[]
    for k,(a,s) in enumerate(entries):
        cp=file_sha(weights(a,s))
        assert cp==protocol["checkpoints_sha256"][f"{a}_s{s}"]
        rows.append(dict(arm=a,seed=s,iterations=len(samples),p50_ms=np.median(times[k]),
            p95_ms=np.quantile(times[k],.95),mean_ms=times[k].mean(),checkpoint_sha256=cp))
    write_csv(HERE/"cpu_latency.csv",sorted(rows,key=lambda r:(r["arm"],r["seed"])))
    write_json(HERE/"cpu_latency_protocol.json",dict(machine=platform.platform(),torch=str(torch.__version__),
        intraop=1,interop=1,nnpack=False,dtype="float32",batch=1,warmup_per_model=64,
        timed_per_model=len(samples),validation_ids_sha256=arr_sha(ids),
        population="32 stratified February canonical school flows per class, fixed seed, truncated with this one-second rule, then preallocated. Each model sees every sample once with a random interleaved order of 20 models per sample. Forward only. Same host can have concurrent workload. Excludes data capture, packing, scheduling and output delivery."))


if __name__=="__main__": main()
