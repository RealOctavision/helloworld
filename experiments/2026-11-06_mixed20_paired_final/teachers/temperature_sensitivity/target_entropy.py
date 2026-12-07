"""Describe changes in the three sources of supervised probabilities as T increases."""
import csv
import json
import numpy as np
import torch
from train_temperatures import ARMS, OUT, SEEDS, TEMPS, fit, softened_target

rows=[]
for seed in SEEDS:
    src=fit.INPUTS/f"google_included20_s{seed}.npz"
    tr=fit.read_input(src)
    for arm in ARMS:
        p, provenance=fit.load_target(arm,seed,src,tr)
        assert torch.all(p>0) and torch.isfinite(p).all()
        for t in TEMPS:
            q=softened_target(p,t)
            assert torch.equal(q.argmax(1),p.argmax(1))
            rows.append(dict(source=arm,seed=seed,temperature=t,n=len(q),
                             mean_entropy_nats=float((-q*q.log()).sum(1).mean()),
                             mean_top_probability=float(q.max(1).values.mean()),
                             mean_true_probability=float(q[torch.arange(len(q)),tr["y"]].mean()),
                             argmax_accuracy=float((q.argmax(1).numpy()==tr["y"]).mean()),
                             source_probability_sha256=provenance["probabilities_sha256"]))
with (OUT/"target_profiles.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
