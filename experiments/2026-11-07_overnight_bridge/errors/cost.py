"""Measured serving latency and active numeric state on the same hardware/inputs."""
import gc
from pathlib import Path
from time import perf_counter_ns
import platform
import os
import json
from api import FrozenDecision,load_frozen_base
from assets import HERE,SEEDS,MODELS,setup,sha,table,dump,input_path
import numpy as np
import torch


def live(base,model):
    # Numeric state that participates in execution, counted once per shared array.
    if model=="prefix3":
        nets=[base.model];others=[];arrays=[]
    else:
        b=base.old.base
        nets=[b.extractor.pub.backbone,b.deep,b.head,base.head]
        others=[b.state["mean"],b.state["std"],base.mean,base.std,*b.extractor.proj.values()]
        arrays=base.old.tree.forest.arrays if base.old.tree else []
    params,bufs={},{}
    for n in nets:
        params.update({p.data_ptr():p for p in n.parameters()})
        bufs.update({p.data_ptr():p for p in n.buffers()})
    bufs.update({p.data_ptr():p for p in others})
    named={"active_parameters":sum(p.numel() for p in params.values()),
           "active_parameter_bytes":sum(p.numel()*p.element_size() for p in params.values()),
           "buffer_bytes":sum(p.numel()*p.element_size() for p in bufs.values()),
           "forest_numeric_bytes":sum(a.nbytes for a in arrays)}
    named["base_active_bytes"]=sum(named[k] for k in ("active_parameter_bytes","buffer_bytes","forest_numeric_bytes"))
    return named


def extra(dec,base,stage,name,model,seed):
    if dec.raw:return 0,0,0
    if stage=="bounded":
        p=HERE/f"bounded/checkpoints/{model}_{seed}_{dec.spec['scope']}_{dec.spec['features']}.pt"
        amount=sum(x.numel()*x.element_size() for x in dec.net.state_dict().values())
        amount+=sum(a.numel()*a.element_size() for a in (dec.mu,dec.sd))+dec.lp.nbytes
        return p.stat().st_size,amount,0
    p=HERE/f"deploy/{model}_{seed}_{name}.joblib"
    rules=dec.pack["cfg"]
    amount=dec.extra_params*4
    nodes=0
    if rules:
        amount+=sum(a.nbytes for a in rules["fixed"].values())
        for tree in dec.pack["bins"].values():
            amount+=np.array(tree._baseline_prediction).nbytes
            for layer in tree._predictors:
                for tr in layer:
                    amount+=tr.nodes.nbytes+tr.binned_left_cat_bitsets.nbytes+tr.raw_left_cat_bitsets.nbytes
                    nodes+=len(tr.nodes)
    return p.stat().st_size,amount,nodes


def go():
    setup()
    if not(HERE/"bounded/selection.lock.json").exists(): raise RuntimeError("lock bounded")
    with np.load(input_path("202503")) as z:
        ids=np.random.default_rng(1245).choice(len(z["X"]),256,replace=False)
        x=z["X"][ids]
    bench=[];sizes=[]
    for model in MODELS:
        for seed in SEEDS:
            base=load_frozen_base(model,seed)
            b=live(base,model)
            methods={}
            for stage,names in (("primary",("raw","macro","hard")),
                                ("bounded",("macro","dual","protected","both","strict"))):
                for name in names:
                    decision=FrozenDecision(model,seed,stage,name,base)
                    filebytes,add,nodes=extra(decision,base,stage,name,model,seed)
                    key=(stage,name);methods[key]=decision
                    sizes.append(dict(model=model,seed=seed,phase=stage,policy=name,**b,add_numeric_bytes=add,
                                      total_active_numeric_bytes=b["base_active_bytes"]+add,add_file_bytes=filebytes,
                                      add_tree_nodes=nodes))
            def unique_name(d):
                return ("same-raw",) if d.raw else (d.phase,json.dumps(d.spec,sort_keys=True))
            canonical={}
            for key,d in methods.items():canonical.setdefault(unique_name(d),key)
            for batch,total in ((1,120),(64,20)):
                for k in canonical.values():
                    methods[k].predict(x[:batch])
                grouped={k:[] for k in canonical.values()}
                rng=np.random.default_rng(839+batch+seed)
                for i in range(total):
                    ix=(np.arange(batch)+i*3)%len(x);sample=x[ix]
                    keys=list(canonical.values())
                    for at in rng.permutation(len(keys)):
                        k=keys[at];tick=perf_counter_ns();p=methods[k].predict(sample);elapsed=perf_counter_ns()-tick
                        assert p.shape==(len(ix),)
                        grouped[k].append(elapsed/1e6)
                for key,d in methods.items():
                    times=grouped[canonical[unique_name(d)]]
                    bench.append(dict(model=model,seed=seed,phase=key[0],policy=key[1],batch=batch,
                                      trials=len(times),median_batch_ms=float(np.median(times)),
                                      p95_batch_ms=float(np.quantile(times,.95)),
                                      median_us_flow=1000*np.median(times)/batch,
                                      throughput_at_median=batch*1000/np.median(times)))
            del base,methods
            gc.collect()
    table(HERE/"serving_cost.csv",sizes);table(HERE/"serving_latency.csv",bench)
    dump(HERE/"serving_environment.json",{"machine":platform.machine(),"platform":platform.platform(),
         "torch":torch.__version__,"threads":1,"sources":"256 March rows; interleaved policies; concurrent other research jobs possible",
         "loadavg":os.getloadavg(),"size_definition":"active numeric array bytes, not Python heap, loaded libraries, decoder or process RSS. Numeric forest bytes count fitted nodes, inference arrays; no training-only estimators."})

if __name__=="__main__":go()
