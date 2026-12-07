"""Freeze a post-primary, pre-control design and verify the partition independently."""
from datetime import datetime, timezone
import json

import numpy as np
import torch

from fit import HERE, INPUTS, ROOT, sha, write_json
from model import PERMUTATIONS, PositionStudent, partition_features

if (HERE / "protocol.json").exists():
    raise FileExistsError("The control protocol is already locked.")

primary = HERE.parent / "training"
base = json.loads((primary / "protocol.json").read_text())
p = {}
for key in ("batch_size", "epochs", "warmup", "inputs"):
    p[key] = base[key]
p.update(utc=datetime.now(timezone.utc).isoformat(), arm="D_CE", comparator="B_CE",
    seeds=[201,202,203,204,205], primary_protocol_sha256=sha(primary / "protocol.json"),
    selection="Same February general Macro-F1/CE/earliest tie-break as B_CE",
    design="Post hoc after B-A and C results; frozen before any D validation or test result. No input chronology changes in the CNN. Only readout changes: fixed NumPy PCG64 default_rng(20261106+n).permutation(n) of occupied ranks per length at final pooling. Destination indices, regional counts, global mean, empty bins, nonlinearity and param budget match B. This controls multiple summaries; it does not equalize task-relevant information.",
    endpoints="Ordinary Macro-F1 for B-D on school_full April, May (primary descriptive), same common split and separately S May (weighted). Report every seed and date-conditional 2000-resample uncertainty; no new independent month.",
    code_sha256={k:sha(HERE/k) for k in ("fit.py","model.py")})
assert all(sha(INPUTS / k)==v for k,v in p["inputs"].items())
rng = np.random.default_rng(201)
lengths = np.arange(31)
x = torch.tensor(rng.normal(size=(len(lengths),30,5)), dtype=torch.float32)
mask = np.arange(30)[None,:] < lengths[:,None]
mask[12] = np.isin(np.arange(30), [1,2,4,6,7,8,11,12,16,20,21,27])  # internal hole check
mt = torch.from_numpy(mask[...,None])
x = x * mt
received = partition_features(x,mt)
truth = torch.zeros_like(x)
for i, n in enumerate(lengths):
    occupied = np.flatnonzero(mask[i])
    order = np.random.default_rng(20261106 + n).permutation(n)
    truth[i,occupied] = x[i,occupied[order]]
assert torch.equal(received, truth)
bins_before = mt.reshape(31,3,10).sum(2)
bins_after = (received.abs().sum(2)>0).reshape(31,3,10).sum(2)
assert torch.equal(bins_before,bins_after)
ppi = torch.zeros(10,3,30)
for n in range(1,11):
    ppi[n-1,0,:n] = torch.from_numpy(rng.integers(0,25,n)).float()
    ppi[n-1,1,:n] = torch.from_numpy(rng.choice([-1,1],n)).float()
    ppi[n-1,2,:n] = torch.from_numpy(rng.integers(1,1501,n)).float()
torch.manual_seed(10201)
model_b=PositionStudent("B").eval()
model_d=PositionStudent("D").eval()
model_d.load_state_dict(model_b.state_dict())
with torch.inference_mode():
    err=(model_b(ppi)-model_d(ppi)).abs().max().item()
assert err < 1e-6
p["implementation_checks"] = dict(reference_permuted_features_max_error=0, bin_counts_match=True,
    same_weights_length_le10_logit_max_error=err, trainable_parameters=sum(v.numel() for v in model_d.parameters()),
    deterministic_table_shape=list(PERMUTATIONS.shape))
write_json(HERE/"protocol.json",p)
print("Frozen",sha(HERE/"protocol.json"),p["implementation_checks"])
