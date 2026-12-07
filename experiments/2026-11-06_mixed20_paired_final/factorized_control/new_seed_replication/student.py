"""Frozen original KD loop, adapting only matched new-seed IO and omitting the CE branch."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fit import calibrate,val,kd_loss,make_model,read_split,load_config,save,write,sha,arrsha
from factor_model import load_compact

def run(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32);torch.manual_seed(20261106+seed)
    out=HERE/"students"/f"s{seed}";out.mkdir(exist_ok=True,parents=True)
    if (out/"done.json").exists(): raise FileExistsError(out)
    cfg=load_config()
    path=HERE/"inputs"/f"s{seed}.npz"
    data_manifest=json.loads((HERE/"inputs/manifest.json").read_text())
    assert sha(path)==data_manifest["files"][str(seed)]
    with np.load(path) as z:train=dict(z)
    valid=read_split("google_included20","validation")
    x=torch.from_numpy(train["X"]).float();y=torch.from_numpy(train["y"]).long()
    vx=torch.from_numpy(valid["X"]).float();vy=torch.from_numpy(valid["y"]).long()
    cp=HERE/"teachers"/f"s{seed}"/"best.pt"
    selected=json.loads((cp.parent/"locked.json").read_text())
    assert sha(cp)==selected["best_sha256"] and selected["train_ids_sha256"]==arrsha(train["id"])
    teacher=make_model("M2",20,seed,cfg,load_pretrained=False)
    teacher.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"]);teacher.eval()
    with torch.no_grad():
        logits=torch.cat([teacher(chunk) for chunk in x.split(96)])
        assert logits.shape==(len(x),20) and torch.isfinite(logits).all()
        np.savez_compressed(out/"matched_train_logits.npz",logits=logits.numpy(),id=train["id"])
        trial=torch.arange(0,len(x),100)
        check=teacher(x[trial]); maxerr=(check-logits[trial]).abs().max().item()
        assert maxerr<.01
    start=time.time()
    model,info=calibrate(teacher,x,y,seed);del teacher
    initial=val(model,vx,vy); save(out/"D0.pt",model,seed,0,"D0")
    write(out/"calibration.json",dict(**info,initial_val=initial,train_ids_sha256=arrsha(train["id"]),
          validation_ids_sha256=arrsha(valid["id"]),source_teacher_sha256=sha(cp),teacher_train_replay_max_logit_error=maxerr))
    print(seed,"D0",info["n_params"],initial,flush=True); del model
    locks={"D0":dict(epoch=0,score=initial,sha256=sha(out/"D0.pt"))}
    for arm in ("D_KD",):
        model=load_compact(out/"D0.pt")
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
        steps=32
        def lr_scale(i):
            if i<2*steps: return (i+1)/(2*steps)
            return .5*(1+math.cos(math.pi*(i-2*steps)/(18*steps)))
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
        history=[dict(epoch=0,**initial)];best=(initial["f1"],-initial["ce"],0)
        path=out/f"{arm}.pt";save(path,model,seed,0,arm)
        for epoch in range(1,21):
            g=torch.Generator().manual_seed(seed*100000+epoch-1)
            chunks=torch.randperm(len(x),generator=g).split(128)
            assert len(chunks)==32
            model.train()
            for ix in chunks:
                z=model(x[ix])
                loss=kd_loss(z,y[ix],logits[ix],.5,2) if arm=="D_KD" else F.cross_entropy(z,y[ix])
                if not torch.isfinite(loss): raise RuntimeError("non-finite train loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                optimizer.step();scheduler.step()
            vr=val(model,vx,vy);history.append(dict(epoch=epoch,**vr))
            key=(vr["f1"],-vr["ce"],-epoch)
            if key>best:
                best=key;save(path,model,seed,epoch,arm)
            if epoch%5==0: print(seed,arm,epoch,round(vr["f1"],4),flush=True)
        record=torch.load(path,map_location="cpu",weights_only=True)
        locks[arm]=dict(epoch=record["epoch"],score=history[record["epoch"]],sha256=sha(path))
        write(out/f"{arm}_val.json",history)
    write(out/"done.json",dict(seed=seed,n_params=info["n_params"],teacher_sha256=sha(cp),outputs=locks,
        seconds=time.time()-start,source_sha256={n:sha(HERE.parent/n) for n in ["fit.py","factor_model.py","PROTOCOL.md"]}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int,choices=range(206,211));run(p.parse_args().seed)
