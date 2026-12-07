"""Retain only inference state used by each locked option; verify exact replay."""
import json
from pathlib import Path
from datetime import datetime, timezone
from api import FrozenDecision
from assets import MODELS,SEEDS,TARGETS,CACHE,HERE,input_path,setup,dump,sha,table
from fit import rule_pred
import numpy as np
import joblib


def main():
    setup();lock=json.loads((HERE/"selection.lock.json").read_text())
    dest=HERE/"deploy";dest.mkdir(exist_ok=True)
    files={};out=[]
    for model in MODELS:
        for seed in SEEDS:
            bundle=joblib.load(HERE/f"{model}_{seed}.joblib")
            for tag,name in lock["models"][model]["recipes"].items():
                if name=="raw":continue
                cfg=bundle["rules"].get(name);base=cfg["base"] if cfg else name;parts=base.split("/")
                g=bundle["general"];keep={"cal":{},"cost":{}}
                count=0
                if parts[0] in ("dir","prior"):
                    keep["pi"]=g["pi"];count+=len(keep["pi"])
                if parts[0] in ("dir","macro"):
                    key=parts[1];keep["cal"][key]={k:g["cal"][key][k] for k in ("mu","sd","w","b")}
                    count+=sum(a.size for a in keep["cal"][key].values())
                    if parts[0]=="macro":
                        keep["cost"][key]=g["cost"][key];count+=sum(a.size for a in keep["cost"][key])
                trees={k:bundle["bins"][(k,cfg["arm"])] for k in TARGETS} if cfg else {}
                path=dest/f"{model}_{seed}_{tag}.joblib"
                joblib.dump({"base":base,"general":keep,"bins":trees,"cfg":cfg,"count_scalars":count},path,compress=3)
                files[path.name]=sha(path)
                nodes=sum(len(t.nodes) for tree in trees.values() for stage in tree._predictors for t in stage)
                out.append(dict(model=model,seed=seed,tag=tag,name=name,stored_bytes=path.stat().st_size,
                                numeric_constants_excluding_tree_and_threshold=count,trees=110*len(trees),tree_nodes=nodes))
    dump(dest/"receipt.json",{"lock":sha(HERE/"selection.lock.json"),"files":files})
    with np.load(input_path("202503")) as z:
        ix=np.arange(0,len(z["id"]),103);x=z["X"][ix]
    with np.load(CACHE/"202503.npz") as z:features=z["features"][ix]
    verified={}
    for model in MODELS:
        for seed in SEEDS:
            with np.load(CACHE/f"202503_{seed}.npz") as z:q=z[model][ix]
            bundle=joblib.load(HERE/f"{model}_{seed}.joblib")
            for tag,name in lock["models"][model]["recipes"].items():
                a=FrozenDecision(model,seed,"primary",tag).from_scores(q,x)
                b=rule_pred(q,features,bundle,name)
                np.testing.assert_array_equal(a,b)
                verified[f"{model}_{seed}_{tag}"]=len(a)
    table(dest/"size.csv",out);dump(dest/"verified.json",verified)


if __name__=="__main__":main()
