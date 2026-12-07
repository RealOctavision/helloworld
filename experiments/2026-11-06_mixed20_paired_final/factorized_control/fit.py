"""Fixed January-only teacher compression with February checkpoint selection."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from factor_model import CompactTC, layers, window, load_compact

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SCHOOL=ROOT/"experiments/2026-10-30_midterm_restart"
INPUTS=ROOT/"experiments/2026-11-01_student_improvements/inputs"
CPROOT,=(SCHOOL/"main_recovered").glob("training_*/extracted/main_training/fits")
sys.path.insert(0,str(SCHOOL))
from models import make_model, kd_loss
from data import load_config, read_split

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(path,x):
    t=path.with_suffix(".tmp");t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n");t.replace(path)
def save(path,model,seed,epoch,arm):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(ranks=model.ranks,model=model.state_dict(),arm=arm,seed=seed,epoch=epoch),tmp);tmp.replace(path)

def teacher_outputs(teacher,x):
    collected={name:[] for name,_,_,_ in layers()}
    hooks=[]
    def save_output(name):
        def hook(layer,args,out):
            collected[name].append(out.transpose(1,2).contiguous().clone())
        return hook
    for i,b in enumerate(teacher.backbone.cnn_ppi):
        for name,mod in [("skip",b.downsample[2]),("one",b.norm1),("wide",b.norm2),("out",b.norm3)]:
            hooks.append(mod.register_forward_hook(save_output(f"b{i}_{name}")))
    with torch.no_grad():
        ref=torch.cat([teacher(v) for v in x.split(32)])
    for hook in hooks: hook.remove()
    return {n:torch.cat(z) for n,z in collected.items()},ref


def basis_and_budget(outputs,ipt_n):
    basis={}; spectra={}; ranks={n:4 for n,_,_,_ in layers()}
    found=CompactTC(ranks,ipt_n)
    count=sum(p.numel() for p in found.parameters())
    for n,cin,cout,k in layers():
        y=outputs[n].flatten(0,1).double()
        y-=y.mean(0)
        ev,q=torch.linalg.eigh(y.T @ y)
        ev=ev.flip(0).clamp_min(0)
        spectra[n]=(ev/ev.sum().clamp_min(1e-20)).tolist()
        basis[n]=q.flip(1)
    specs=list(layers())
    while True:
        candidates=[]
        for n,cin,cout,k in specs:
            cost=cin*k+cout
            if count+cost>139118 or ranks[n]>=min(cin*k,cout): continue
            candidates.append((spectra[n][ranks[n]]/cost,n,cost))
        if not candidates: break
        _,n,cost=max(candidates);ranks[n]+=1;count+=cost
    return ranks,basis,count,{n:sum(spectra[n][:r]) for n,r in ranks.items()}


@torch.no_grad()
def calibrate(teacher,x,y,seed):
    rng=np.random.default_rng(20261106+seed)
    ix=np.concatenate([rng.choice(np.flatnonzero(y.numpy()==c),32,replace=False) for c in range(20)])
    raw=x[ix]
    targets,ref=teacher_outputs(teacher,raw)
    bk=teacher.backbone
    ranks,basis,count,retention=basis_and_budget(targets,len(bk.ipt_bins))
    compact=CompactTC(ranks,len(bk.ipt_bins))
    n=sum(p.numel() for p in compact.parameters()); assert n==count and n<=139118
    compact.ipt_bins.copy_(bk.ipt_bins)
    compact.packet_ipt.weight.copy_(bk.packet_ipt_nn_embedding.weight)
    compact.p.copy_(bk.cnn_ppi_global_pool[0].p.squeeze())
    compact.head.load_state_dict(teacher.head.state_dict())
    emb=bk.packet_size_nn_embedding.weight.double()
    freq=torch.bincount(x[:,2].long().flatten(),minlength=1501).double()+1
    _,_,vt=torch.linalg.svd(emb*freq.sqrt()[:,None],full_matrices=False)
    direction=vt[:10,:].T
    compact.packet_size.weight.copy_((emb @ direction).float())
    compact.size_up.weight.copy_(direction.float())
    h=compact.embed(raw)
    def fit_layer(name,z):
        pair=compact.parts[name]
        # Centering permits each factorized transform's intercept to absorb frozen BN offsets.
        a=window(z,pair.k).flatten(0,1).double()
        original=targets.pop(name).flatten(0,1).double()
        am=a.mean(0);ym=original.mean(0)
        a-=am
        directions=basis[name][:,:ranks[name]]
        projected=(original-ym)@directions
        cov=a.T@a
        cov.diagonal().add_(.001*cov.diagonal().mean().clamp_min(1e-12))
        beta=torch.linalg.solve(cov,a.T@projected)
        bias=ym-(am@beta)@directions.T
        pair.first.weight.copy_(beta.T.float())
        pair.last.weight.copy_(directions.float())
        pair.last.bias.copy_(bias.float())
        return pair(z)
    for i in range(4):
        skip=fit_layer(f"b{i}_skip",h)
        v=F.relu(fit_layer(f"b{i}_one",h))
        v=F.relu(fit_layer(f"b{i}_wide",v))
        h=F.relu(skip+fit_layer(f"b{i}_out",v))
    out=compact(raw); assert torch.isfinite(out).all()
    info=dict(n_params=n,ranks=ranks,calibration_output_energy_retained=retention,
        calibration_logit_rmse=float((ref-out).square().mean().sqrt()),
        calibration_teacher_agreement=float((ref.argmax(1)==out.argmax(1)).float().mean()),
        calibration_index_sha256=arrsha(ix),calibration_count=len(ix))
    return compact,info


@torch.no_grad()
def val(model,x,y):
    model.eval()
    logits=torch.cat([model(v) for v in x.split(96)])
    if not torch.isfinite(logits).all(): raise RuntimeError("Non-finite February outputs")
    p=logits.argmax(1)
    cm=torch.bincount(20*y+p,minlength=400).reshape(20,20)
    f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).double().mean().item()
    return dict(f1=f1,ce=F.cross_entropy(logits,y).item(),acc=(p==y).float().mean().item())

def run(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32);torch.manual_seed(20261106+seed)
    out=HERE/"runs"/f"s{seed}";out.mkdir(exist_ok=True,parents=True)
    if (out/"done.json").exists(): raise FileExistsError(out)
    cfg=load_config()
    train=read_split("google_included20",f"main_seed{seed}",200)
    valid=read_split("google_included20","validation")
    with np.load(INPUTS/f"google_included20_s{seed}.npz") as z:
        for k in ("X","id","y"): assert np.array_equal(train[k],z[k])
        logits=torch.from_numpy(z["teacher_logits"]).float()
    x=torch.from_numpy(train["X"]).float();y=torch.from_numpy(train["y"]).long()
    vx=torch.from_numpy(valid["X"]).float();vy=torch.from_numpy(valid["y"]).long()
    cp=CPROOT/f"M2_s{seed}_n200/best.pt"
    teacher=make_model("M2",20,seed,cfg,load_pretrained=False)
    teacher.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"]);teacher.eval()
    with torch.no_grad():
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
    for arm in ("D_CE","D_KD"):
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
        seconds=time.time()-start,source_sha256={n:sha(HERE/n) for n in ["fit.py","factor_model.py","PROTOCOL.md"]}))
if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("seed",type=int,choices=range(201,206));run(q.parse_args().seed)
