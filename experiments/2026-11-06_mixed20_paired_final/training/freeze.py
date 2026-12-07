"""Verify the canonical split and convolution before fixing the protocol."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from fit import ARMS, HERE, INPUTS, ROOT, raw_hash, sha, write_json
from model import PositionStudent, readout


def main():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    out = HERE / "protocol.json"
    if out.exists():
        raise FileExistsError("Protocol already frozen")
    sys.path.insert(0, str(ROOT / "experiments/2026-10-30_midterm_restart"))
    from data import read_split
    classes = json.loads((INPUTS.parent / "protocol.json").read_text())["cohorts"]["google_included20"]["classes"]
    checks, inputs = {}, {}
    for seed in [201,202,203,204,205,None]:
        name = f"s{seed}" if seed else "validation"
        path = INPUTS / f"google_included20_{name}.npz"
        original = (read_split("google_included20", f"main_seed{seed}", 200) if seed
                    else read_split("google_included20", "validation"))
        with np.load(path) as frozen:
            for k in ("X", "id", "y"):
                if not np.array_equal(original[k], frozen[k]):
                    raise ValueError(f"{path.name}:{k} differs from original school inputs")
            checks[name] = {"rows":len(frozen["y"]), "ids_sha256":raw_hash(frozen["id"])}
        inputs[path.name] = sha(path)
    torch.manual_seed(201)
    model = PositionStudent("B")
    with np.load(INPUTS / "google_included20_s201.npz") as data:
        ppi = torch.tensor(data["X"][:32]).float()
    mask = (ppi[:,1] != 0).unsqueeze(-1)
    interval = torch.log1p(ppi[:,0]) / np.log1p(65000)
    features = torch.cat((interval.unsqueeze(-1),ppi[:,1].unsqueeze(-1),
                          model.size_embedding(torch.where(mask[:,:,0],ppi[:,2],0).long())),dim=2)
    ref = features.transpose(1,2)
    for block in model.blocks:
        ref = F.relu(block(ref)) * mask.transpose(1,2)
    output = model.head(readout(ref.transpose(1,2),mask,"B"))
    actual = model(ppi)
    torch.testing.assert_close(actual, output, atol=2e-6, rtol=1e-5)
    ref_grad = torch.autograd.grad(output.sum(), model.blocks[0].weight)[0]
    actual_grad = torch.autograd.grad(actual.sum(), model.blocks[0].weight)[0]
    torch.testing.assert_close(actual_grad, ref_grad, atol=3e-6, rtol=5e-5)
    # Uniform segment occupancy A/C equality, absent segment B/C zero.
    const = torch.ones((2,30,64))
    bins = torch.zeros((2,30,1),dtype=torch.bool)
    bins[0,:5] = True
    bins[1,:] = True
    a,b,c = [readout(const*bins,bins,mode) for mode in "ABC"]
    assert torch.equal(b,c) and torch.equal(a[1],c[1]) and b[0,128:].count_nonzero()==0
    cfg={"frozen_utc":datetime.now(timezone.utc).isoformat(), "arms":list(ARMS),
         "classes":classes, "seeds":list(range(201,206)), "epochs":50, "batch_size":128,"warmup":5,
         "updates":1600, "optimizer":"AdamW lr=.003 wd=.0001; 5-epoch linear warmup then cosine to zero; FP32",
         "kd":"0.5 ground-truth CE + 0.5 KL(teacher||student), T=1, no augmentation/no unlabeled flows",
         "initialization":"torch manual_seed(10000 + seed); identical per seed across all arms",
         "order":"randperm with generator seed*100000+zero-based epoch; last partial batch 32",
         "selection":"February natural Macro-F1, lower GT CE, then earlier epoch. Exactly 50 completed epochs per fit.",
         "parameters":sum(p.numel() for p in model.parameters()),
         "model":"8D size embeddings + log IPT + direction, shared 3x masked 3-wide ReLU CNN 32/64/64; readout 256→64→20",
         "pool":"A=4 copies of global mean; B=global + three masked absolute 10-position segment means (empty=zero); C=global + 3 global×segment occupied",
         "roles":{"A_CE":"baseline", "A_oldKD":"old M2 KD of baseline", "B_CE":"position only",
                  "B_oldKD":"primary original-budget student with position/old M2 KD",
                  "B_newKD":"position + expanded replay teacher fixed seed 301; extra teacher label access",
                  "B_strictKD":"position + independently defined strict-budget teacher per seed",
                  "C_lenCE":"supplemental occupancy-only control for B vs A, prespecified"},
         "checks":checks, "inputs":inputs, "code_sha256":{n:sha(HERE/n) for n in ["model.py","fit.py"]},
         "test":"Retrospective April/May known months. No test access in training code or model selection.",
         "numeric_checks":{"equivalent_conv_max_abs":(output-actual).abs().max().item(),
                           "equivalent_conv_grad_max_abs":(ref_grad-actual_grad).abs().max().item()}}
    write_json(out,cfg)
    print("frozen",sha(out),cfg["parameters"],cfg["numeric_checks"])


if __name__=="__main__":
    main()
