"""Matched CE and teacher-probability replay for compact single-network students."""
import argparse
import copy
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from shared import (HERE, TARGETS, SEEDS, array_hash, blend_state, data_for_fit, dev_sets,
                    metrics, model_path, n_params, replay, save_json, save_model, setup)


def initial_model(family, seed, train=None):
    if family == "prefix2":
        return replay.student("mixed20", seed, "prefix2")
    from lowrank import load_initial
    return load_initial(family, seed, train)


def measure_dev(model, dev):
    return {month:metrics(ds["y"], replay.infer(model,ds["X"]).argmax(1))
            for month, ds in dev.items()}


def run(family, seed, mode):
    receipt = HERE / "training" / f"{family}_s{seed}_{mode}.json"
    if receipt.exists():
        record=json.loads(receipt.read_text())
        if all(replay.sha(HERE/r["path"])==r["sha256"] for r in record["candidates"]):
            return
        raise ValueError(f"Modified checkpoint for {family}/{seed}/{mode}")
    start = time.perf_counter()
    train, target = data_for_fit(seed)
    dev = dev_sets()
    old = initial_model(family, seed, train).eval()
    parent = copy.deepcopy(old.state_dict())
    model = copy.deepcopy(old).requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    rates = [.00006, .0002] if family=="prefix2" else [.00018, .00035]
    # Both branches from one parent receive the exact same RNG stream.
    torch.manual_seed(seed + 20261105)
    g = torch.Generator().manual_seed(seed + 20261105)
    readout = list(model.readout.parameters())
    readout_ids = {id(p) for p in readout}
    encoder = [p for p in model.parameters() if id(p) not in readout_ids]
    opt = torch.optim.AdamW([{"params":encoder,"lr":rates[0]}, {"params":readout,"lr":rates[1]}],
                            weight_decay=.0005)
    x, y = torch.from_numpy(train["X"]), torch.from_numpy(train["y"]).long()
    weights = replay.sample_weights(train)
    stream = hashlib.sha256()
    candidates = []
    init_score = measure_dev(old,dev)
    for step in range(1,3001):
        for group, rate in zip(opt.param_groups,rates):
            group["lr"] = rate*(.25+.75*.5*(1+math.cos(math.pi*(step-1)/3000)))
        ix = torch.multinomial(weights, 128, replacement=True, generator=g)
        stream.update(ix.numpy().tobytes())
        batch=x[ix].clone()
        if step%2:
            noise=torch.randint(-8,9,batch[:,2].shape,generator=g)
            batch[:,2]=torch.where(batch[:,1]!=0,(batch[:,2]+noise).clamp(1,1500),0)
            stream.update(noise.numpy().tobytes())
        model.train()
        logits = model(batch)
        hard = F.cross_entropy(logits,y[ix],label_smoothing=.015)
        loss = hard if mode=="ce" else .65*hard+.35*(-target[ix]*logits.log_softmax(1)).sum(1).mean()
        if not torch.isfinite(loss): raise FloatingPointError(f"{seed}/{step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,.02)
            for a,b in zip(ema.buffers(),model.buffers()): a.copy_(b)
        if step in (1,500,1000,1500,3000):
            print("fit",family,seed,mode,step,round(time.perf_counter()-start,1),flush=True)
        if step not in (1500, 3000): continue
        trial=copy.deepcopy(ema)
        for fraction in (.75,1.):
            trial.load_state_dict(blend_state(parent,ema.state_dict(),fraction))
            mpath = model_path(family,seed,mode,step,fraction)
            save_model(mpath,trial)
            scores = measure_dev(trial,dev)
            candidates.append(dict(step=step,fraction=fraction,path=str(mpath.relative_to(HERE)),
                                   sha256=replay.sha(mpath),scores=scores,stream=stream.hexdigest()))
            print(family,seed,mode,step,fraction,{m:round(v['natural'],3) for m,v in scores.items()},flush=True)
        del trial
    save_json(receipt,dict(protocol_sha256=replay.sha(HERE/"PROTOCOL.md"), family=family,seed=seed,mode=mode,
                           nparams=n_params(model),train_n=len(y),train_id_sha256=array_hash(train["id"]),
                           train_targets_sha256=replay.sha(TARGETS/f"targets_s{seed}.npz"),mini_batch_hash=stream.hexdigest(),
                           start_scores=init_score,candidates=candidates,wall_seconds=time.perf_counter()-start))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("family", choices=("prefix2","rank227","rank139"))
    ap.add_argument("--seed",nargs="+",type=int,default=list(SEEDS))
    ap.add_argument("--mode",nargs="+",choices=("ce","kd"),default=["ce","kd"])
    args=ap.parse_args()
    setup()
    for s in args.seed:
        for md in args.mode: run(args.family,s,md)
