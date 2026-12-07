"""Verify locked bounded predictions independently against selected-day confusion and ID order."""
import csv
import json
from api import FrozenDecision
from assets import CACHE,CLASSES,HERE,MODELS,SEEDS,setup,sha,dump,input_path
from models import confusion,metric,np
from pathlib import Path


def run():
    setup()
    b=HERE/"bounded"
    p=b/"selection.lock.json";lock=json.loads(p.read_text())
    with (b/"march_dec_all.csv").open() as f:
        read={(r["model"],int(r["seed"]),r["split"],r["setting"]):r for r in csv.DictReader(f)}
    with np.load(input_path("202503")) as z,np.load(CACHE/"dev_splits.npz") as ds:
        idx=np.isin(z["id"],ds["id"][ds["select"]]);datasets={"select":(z["X"][idx],z["y"][idx],idx,CACHE/"202503")}
    with np.load(b/"dec_dev.npz") as z:
        idx=z["day"]%100>=29;datasets["dec_select"]=(z["X"][idx],z["y"][idx],idx,b/"dec_dev")
    receipt=[]
    for model in MODELS:
        for seed in SEEDS:
            for split,(x,y,idx,src) in datasets.items():
                with np.load(str(src)+f"_{seed}.npz") as z:q=z[model][idx]
                seen={}
                for policy in ("macro","dual","protected","both","strict"):
                    d=FrozenDecision(model,seed,"bounded",policy)
                    name=json.dumps(d.spec,sort_keys=True,separators=(",",":"))
                    if name not in seen:
                        p=np.concatenate([d.from_scores(q[a:a+2048],x[a:a+2048]) for a in range(0,len(x),2048)])
                        seen[name]=metric(confusion(y,p))
                    target=read[model,seed,split,name]
                    max_err=max(abs(seen[name][k]-float(target[k])) for k in seen[name])
                    assert max_err<1e-12,(model,seed,split,max_err)
                    receipt.append(dict(model=model,seed=seed,split=split,policy=policy,rows=len(x),
                                        max_error=max_err))
    dump(b/"serving_verified.json",{"selection_sha":sha(b/"selection.lock.json"),"checks":receipt})

if __name__=="__main__":run()
