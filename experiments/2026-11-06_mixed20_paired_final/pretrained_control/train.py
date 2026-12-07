"""Predeclared public vs random initial encoder comparison, no test-month data."""
from datetime import datetime, timezone
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from public_prefix import ARMS, HERE, PUBLIC_HASH, ROOT, STUDENT_CODE, build, file_sha, tensor_sha
sys.path.insert(0, str(HERE.parent / "training"))
from fit import INPUTS, evaluate, load_target, raw_hash, read_input, write_json


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.use_deterministic_algorithms(True)


def freeze():
    path = HERE / "protocol.json"
    if path.exists():
        raise FileExistsError(path)
    a, b = build(201, ARMS[0]), build(201, ARMS[1])
    params = sum(p.numel() for p in a.parameters())
    buffer = sum(p.numel() for p in a.buffers())
    assert params + buffer <= 695593 // 5
    assert tensor_sha(a.readout.state_dict()) == tensor_sha(b.readout.state_dict())
    assert tensor_sha(a.encoder.state_dict()) != tensor_sha(b.encoder.state_dict())
    paired = HERE.parent / "training/protocol.json"
    source = json.loads(paired.read_text())
    cfg={"utc":datetime.now(timezone.utc).isoformat(),"arms":list(ARMS),
         "primary_supplement":"P_publicCE; publicOldKD is secondary",
         "scope":"Separate review-driven supplementary study. Prior April/May months are familiar. This architecture/recipe was chosen without reading primary A/B experiment test results.",
         "pairing":"Starts from same 20-way 1-block architecture/head initialization/dropout stream/optimizer. CE control uses official no-checkpoint initializer. Public includes both encoder learned weights and original BN running statistics. Both arms subsequently update BN on the identical January batches.",
         "params":params,"buffer_entries":buffer,"stored_tensor_entries":params+buffer,
         "data":"same January fitting IDs and February validation as main experiment, 4,000 each; no extra downstream records",
         "architecture":"Earlier single-block 53-way pilot adapted to 20 outputs. Front packet embeddings and first 192-channel residual block; 32-channel projection/depthwise time convolution; 4 pooled means and max; 64-d LayerNorm/GELU MLP head with .12 dropout. Original readout pools all 30 canonical positions, including padded positions. This is separate from A/B masked readout.",
         "public_source_sha256":PUBLIC_HASH,"train":"50 epochs×32=1,600 steps, batch 128, 5 epoch warmup and cosine. AdamW encoder LR 0.0003 and new head 0.0015 for all arms, weight decay 0.0001. Train both groups. Fixed validation selection (Feb general Macro-F1; CE, earliest epoch tiebreak).",
         "kd":"T=1, 0.5 CE + 0.5 KL, original matching seed M2",
         "endpoint":"Same-seed M2-student ordinary Macro-F1 <=2 percentage points AND M2/student parameters >=5; report April school_full, May school_full, and common_nonoverlap separately.",
         "no_test_selection":"Report all 15 fits, no changes from April/May. P_publicCE is the primary supplemental KPI comparison.",
         "paired_protocol_sha256":file_sha(paired),"inputs":source["inputs"],"classes":source["classes"],
         "source_sha256":{str(p.relative_to(ROOT)):file_sha(p) for p in
            [HERE/"train.py",HERE/"public_prefix.py",STUDENT_CODE/"student_middle.py",
             ROOT/"experiments/2026-11-05_autonomous_research/e9/models.py"]}}
    write_json(path,cfg)
    print(f"Frozen {params} parameters + {buffer} buffer entries; digest {file_sha(path)}")


def train(seed, arm):
    protocol_path=HERE/"protocol.json"
    config=json.loads(protocol_path.read_text())
    for name,expected in config["source_sha256"].items():
        assert file_sha(ROOT/name)==expected
    out=HERE/"runs"/f"{arm}_s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():
        raise FileExistsError(out)
    path=INPUTS/f"google_included20_s{seed}.npz"
    vp=INPUTS/"google_included20_validation.npz"
    assert file_sha(path)==config["inputs"][path.name] and file_sha(vp)==config["inputs"][vp.name]
    data, val=read_input(path),read_input(vp)
    x,y=torch.from_numpy(data["X"]).float(),torch.from_numpy(data["y"])
    vx,vy=torch.from_numpy(val["X"]).float(),torch.from_numpy(val["y"])
    probs,teacher=load_target("B_oldKD" if arm=="P_publicOldKD" else "A_CE",seed,path,data)
    model=build(seed,arm)
    head_start=tensor_sha(model.readout.state_dict())
    encoder_start=tensor_sha(model.encoder.state_dict())
    opt=torch.optim.AdamW([{"params":model.encoder.parameters(),"lr":.0003},
                           {"params":model.readout.parameters(),"lr":.0015}],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/160 if i<160 else .5*(1+math.cos(math.pi*(i-160)/1440)))
    torch.manual_seed(seed+30000)
    history=[]
    top=None
    start=time.monotonic()
    for epoch in range(50):
        model.train()
        model.encoder.train()  # Override historical fixed running stats in all three arms.
        perm=torch.randperm(4000,generator=torch.Generator().manual_seed(seed*100000+epoch))
        for ii in perm.split(128):
            opt.zero_grad(set_to_none=True)
            logits=model(x[ii])
            loss=F.cross_entropy(logits,y[ii])
            if probs is not None:
                loss=.5*loss+.5*F.kl_div(logits.log_softmax(1),probs[ii],reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            opt.step()
            sched.step()
        metrics=evaluate(model,vx,vy)
        assert all(math.isfinite(v) for v in metrics.values())
        row={"epoch":epoch+1,**metrics}
        history.append(row)
        rank=(metrics["macro_f1"],-metrics["ce"],-epoch)
        if top is None or rank>top:
            top,selection=rank,row
            tmp=out/"best.tmp"
            torch.save({"seed":seed,"arm":arm,"epoch":epoch+1,"model":model.state_dict()},tmp)
            tmp.replace(out/"best.pt")
    write_json(out/"history.json",history)
    write_json(out/"metrics.json",{"seed":seed,"arm":arm,"selected_epoch":selection["epoch"],
        "selection":selection,"steps":1600,"parameters":config["params"],"buffer_entries":config["buffer_entries"],
        "head_init_sha256":head_start,"encoder_init_sha256":encoder_start,"target":teacher,
        "train_ids_sha256":raw_hash(data["id"]),"val_ids_sha256":raw_hash(val["id"]),
        "seconds":time.monotonic()-start,"best_sha256":file_sha(out/"best.pt"),
        "protocol_sha256":file_sha(protocol_path)})
    print(seed,arm,selection["epoch"],round(selection["macro_f1"],5),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--freeze",action="store_true")
    cli.add_argument("--seed",type=int,choices=range(201,206))
    cli.add_argument("--arm",choices=ARMS)
    args=cli.parse_args()
    setup()
    if args.freeze:
        freeze()
    elif args.seed and args.arm:
        train(args.seed,args.arm)
    else:
        cli.error("Specify --freeze or both --seed and --arm")
