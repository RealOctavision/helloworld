"""Measure QUIC whole-flow input-to-decision latency in one process, two CPU threads."""
import json,time,sys
from pathlib import Path
import numpy as np
import lightgbm as lgb
import torch
from threadpoolctl import threadpool_limits
from check import OLD,OUT,load,names,make,inputs,core,design
from benchmark import forward

def main():
    p="quic";data=load(p,"val");classes=names(p);core.setup(2);models={}
    for k in ("joint","v2_warm","tree"):
        d=OLD/p/("lgb_stable_all" if k=="tree" else f"{k}_811")
        r=json.loads((d/"metrics.json").read_text())
        bias=r["alpha"]*np.array(r["prior"],dtype="f4")
        if k=="tree":m=lgb.Booster(model_file=str(d/"weights.txt"))
        else:
            m=make(k,len(classes),811,classes);m.load_state_dict(torch.load(d/"weights.pt",map_location="cpu",weights_only=True));m.eval()
        models[k]=(m,bias)
    result={}
    with threadpool_limits(limits=2),torch.inference_mode():
        for batch,n in [(1,120),(64,50)]:
            durations={k:[] for k in models}
            rng=np.random.default_rng(423)
            for i in range(12+n):
                ix=rng.choice(len(data["y"]),batch,replace=False)
                dx={k:data[k][ix] for k in ("x","s","extra","flags")}
                for k in rng.permutation(list(models)):
                    m,bias=models[k]
                    start=time.perf_counter_ns()
                    if k=="tree":z=m.predict(design(dx,"all"),num_threads=2,raw_score=True)
                    else:z=forward(m,k,*inputs(dx,k)).numpy()
                    pred=(z+bias).argmax(1)
                    dt=(time.perf_counter_ns()-start)/1e6
                    if i==0:
                        d=OLD/p/("lgb_stable_all" if k=="tree" else f"{k}_811")
                        ref=(np.load(d/"val_logits.npy",mmap_mode="r")[ix]+bias).argmax(1)
                        assert np.array_equal(ref,pred),k
                    if i>=12:durations[k].append(dt)
            result[str(batch)]={k:dict(n=n,p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),flows_per_second=float(1000*batch/np.mean(v))) for k,v in durations.items()}
    (OUT/"latency.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
