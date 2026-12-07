"""Restore full precision validation/test logits of selected models for paired comparisons."""
import os,time,json
from pathlib import Path
import numpy as np
import torch
from benchmark import HERE,core,inputs,load,make,names,infer,macro
core.setup(2);device="mps" if torch.backends.mps.is_available() else "cpu"
for p in ("quic","tls"):
    lab=names(p);d={s:load(p,s) for s in ("val","test")}
    kinds=["joint","joint_notime","position","position_notime","author_ft","pooled","v2","v2_warm"]+(["v1","v1_warm"] if p=="tls" else [])
    long=(["v2","v2_warm","joint","author_ft"] if p=="quic" else ["v1_warm","v2_warm","joint","author_ft"])
    # Complete short runs first. Re-running after long jobs only fills pending results.
    for k in kinds:
        for seed,budget in [(i,768) for i in (811,812,813)]+([(811,3072)] if k in long else []):
            folder=HERE/p/(f"{k}_{seed}"+(f"_{budget}" if budget!=768 else ""))
            if not (folder/"metrics.json").exists():continue
            if (folder/"float32.json").exists():continue
            m=make(k,len(lab),seed,lab).to(device)
            m.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True));r=json.loads((folder/"metrics.json").read_text())
            for split in ("val","test"):
                z=infer(m,k,inputs(d[split],k),device)
                assert z.dtype==np.float32 and np.isfinite(z).all()
                tmp=folder/"rescored.npy";np.save(tmp,z);os.replace(tmp,folder/f"{split}_logits.npy")
            pred=(z+r["alpha"]*np.array(r["prior"])).argmax(1)
            score=macro(d["test"]["y"],pred,len(lab)); assert abs(score-r["F1"])<.0001,(p,k,r["F1"],score)
            (folder/"float32.json").write_text(json.dumps(dict(recheck=float(score))))
            print(p,k,seed,budget,flush=True)
