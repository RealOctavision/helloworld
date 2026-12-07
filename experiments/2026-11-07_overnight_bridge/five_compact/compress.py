"""Matched CE/KD of a 2-block and a rank-72 residual 3-block with fixed SVD-only control."""
import copy,hashlib,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[v]="1"
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PAIR=HERE.parent/"paired_five";sys.path.insert(0,str(PAIR))
import fit as paired
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
q,m=paired.q,paired.m
KEY="q116000";SEEDS=paired.SEEDS
STRUCTURES={"prefix2":227592,"rank72":391304}
TEACHER_COMPONENTS={"adapted_neural":695593,"public_backbone":686613,"global_raw_temporal":582804}
ARMS=("prefix2_CE","prefix2_KD","rank72_CE","rank72_KD","rank72_direct")


def factored(model,from_weights):
    target=model.encoder.cnn_ppi[2].downsample
    old=target[1];assert old.weight.shape==(384,256,1) and old.bias is None and old.stride==(1,) and old.padding==(0,)
    a=nn.Conv1d(256,72,1,bias=False);b=nn.Conv1d(72,384,1,bias=False)
    meta={}
    if from_weights:
        with torch.no_grad():
            W=old.weight[:,:,0].detach().double()
            u,s,v=torch.linalg.svd(W,full_matrices=False)
            sq=s[:72].sqrt();a.weight[:,:,0].copy_(sq[:,None]*v[:72]);b.weight[:,:,0].copy_(u[:,:72]*sq[None])
            ref=u[:,:72]@(s[:72,None]*v[:72])
            recon=b.weight[:,:,0].double()@a.weight[:,:,0].double()
            assert torch.max(abs(recon-ref))<1e-6
            rel=float((W-recon).norm()/W.norm())
            theo=float(s[72:].norm()/s.norm())
            assert abs(rel-theo)<1e-8
            meta=dict(rank=72,retained_frobenius_energy=float(1-theo**2),relative_frobenius_error=rel,
                      source_weight_sha=m.rowhash(W.numpy()),factorized_weight_sha=m.rowhash(recon.numpy()))
    target[1]=nn.Sequential(a,b)
    return meta


def build(arch,transfer=None,full_state=None,svd=False):
    d=2 if arch=="prefix2" else 3
    model=q.Prefix(20,d,transfer)
    if full_state is not None:model.load_state_dict(full_state)
    meta=factored(model,svd) if arch=="rank72" else {}
    assert sum(p.numel() for p in model.parameters())==STRUCTURES[arch]
    return model,meta

def release(seed,arm):
    rec=q.read(HERE/f"s{seed}/{arm}.json");path=HERE/f"s{seed}/{arm}.pt"
    assert q.sha(path)==rec["sha256"]
    arch=arm.split("_")[0];model,_=build(arch,svd=False)
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));return model.eval()

def prep(seed,folder):
    cell=paired.cell_path(KEY,seed)
    x,y,ids=paired.data(KEY,seed)
    source={"head":q.sha(cell/"global_raw_temporal.pt"),"encoder":q.sha(cell/"single.pt"),"ids":m.rowhash(ids)}
    path=folder/"targets.npz";rec=path.with_suffix(".json")
    if rec.exists():
        receipt=q.read(rec);assert receipt["source"]==source and receipt["sha256"]==q.sha(path)
        with np.load(path) as z:both=z["dual"];single=z["single"]
        state=torch.load(cell/"single.pt",map_location="cpu",weights_only=True)
    else:
        state,teacher=paired.teacher_parts(KEY,seed)
        single,both=teacher(x)
        for vec in (single,both):
            assert np.isfinite(vec).all()
            np.testing.assert_allclose(vec.sum(1),1,atol=1e-5)
        m.to_npz(path,dual=both,single=single)
        q.dump(rec,{"source":source,"sha256":q.sha(path),"target_dual":m.rowhash(both),"target_single":m.rowhash(single)})
    return torch.from_numpy(x),torch.from_numpy(y),source,state,torch.from_numpy(both)


def store_model(folder,arm,model,meta):
    p=folder/f"{arm}.pt";tmp=p.with_suffix(".tmp")
    torch.save(model.state_dict(),tmp);tmp.replace(p)
    q.dump(folder/f"{arm}.json",meta|{"sha256":q.sha(p),"parameters":sum(p.numel() for p in model.parameters())})


def train(seed):
    folder=HERE/f"s{seed}";folder.mkdir(exist_ok=True)
    tx,ty,source,weights,dual=prep(seed,folder)
    meta=q.read(folder/"targets.json")
    for arch in STRUCTURES:
        torch.manual_seed(seed+50197)
        init,svd=build(arch,weights,svd=True)
        ini=paired.tensors_digest(init.state_dict())
        readout=paired.tensors_digest({k:v for k,v in init.state_dict().items() if k.startswith("readout.")})
        for lossname in ("CE","KD"):
            arm=f"{arch}_{lossname}";file=folder/f"{arm}.json"
            if file.exists():assert q.read(file)["sha256"]==q.sha(folder/f"{arm}.pt");continue
            model=copy.deepcopy(init)
            gen=torch.Generator().manual_seed(seed+90187)
            torch.manual_seed(seed+37517)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.00015)
            sampling=hashlib.sha256();start=time.monotonic()
            for step in range(1,paired.STEPS+1):
                model.train()
                ix=torch.randint(len(ty),(112,),generator=gen);sampling.update(ix.numpy().tobytes())
                batch=tx[ix]
                if step%2:
                    use=batch[:,1]!=0;noise=torch.randint(-8,9,batch[:,2].shape,generator=gen);sampling.update(noise.numpy().tobytes())
                    batch[:,2]=torch.where(use,(batch[:,2]+noise).clamp(1,1500),0)
                logits=model(batch)
                loss=F.cross_entropy(logits,ty[ix],label_smoothing=.015)
                if lossname=="KD":loss=.6*loss+.4*F.kl_div(logits.log_softmax(1),dual[ix],reduction="batchmean")
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True);optimizer.step()
            store_model(folder,arm,model,dict(seed=seed,arm=arm,source=source,ids=source["ids"],
                steps=paired.STEPS,rows=len(ty),initial=ini,readout_init=readout,sampling=sampling.hexdigest(),
                final_rng=m.rowhash(torch.get_rng_state().numpy()),target_single=meta["target_single"],
                target_dual=meta["target_dual"],svd=svd,last_loss=float(loss.detach()),seconds=round(time.monotonic()-start,3)))
            print("trained",seed,arm,flush=True)


def direct(seed):
    folder=HERE/f"s{seed}";folder.mkdir(exist_ok=True)
    parent=PAIR/f"{KEY}_s{seed}/adapted_KD.pt"
    rec=q.read(parent.with_suffix(".json"));assert q.sha(parent)==rec["sha256"]
    model,svd=build("rank72",full_state=torch.load(parent,map_location="cpu",weights_only=True),svd=True)
    store_model(folder,"rank72_direct",model,dict(seed=seed,arm="rank72_direct",source_KD_sha=rec["sha256"],
                steps=0,svd=svd,ids=rec["ids"],target_dual=rec["target_dual"]))
    print("direct SVD",seed,flush=True)

def check(seed):
    folder=HERE/f"s{seed}"
    reports={k:q.read(folder/f"{k}.json") for k in ARMS}
    parent=PAIR/f"{KEY}_s{seed}";refs={k:q.read(parent/f"adapted_{k}.json") for k in ("KD","CE")}
    for arm in ARMS:
        rec=reports[arm];assert q.sha(folder/f"{arm}.pt")==rec["sha256"]
        if arm=="rank72_direct":
            assert rec["source_KD_sha"]==refs["KD"]["sha256"];continue
        arch,obj=arm.split("_")
        ref=refs[obj]
        for field in ("sampling","ids","steps","rows","target_single","target_dual","final_rng"):
            assert ref[field]==rec[field],(seed,arm,field)
        if arch=="rank72":assert rec["readout_init"]==ref["readout_init"],(seed,arm,"readout")
        pair=reports[arch+("_KD" if obj=="CE" else "_CE")]
        for field in ("initial","readout_init","sampling","source","final_rng"):assert pair[field]==rec[field],(seed,arm,field)
    return {k:{"model_sha":r["sha256"],"receipt_sha":q.sha(folder/f"{k}.json"),"parameters":r["parameters"]} for k,r in reports.items()}


def main():
    m.setup()
    initial_files=[HERE/"PROTOCOL.md",Path(__file__),PAIR/"fit.py",PAIR/"design.json",paired.TD/"design_lock.json",paired.rep.REPS/"design_lock.json"]
    spec={"files":{str(k.relative_to(ROOT)):q.sha(k) for k in initial_files},"primary":"rank72_KD","seeds":list(SEEDS),
          "arms":list(ARMS),"steps":1700,"teacher_active":TEACHER_COMPONENTS,"student":STRUCTURES,"test_selects":False}
    m.jsonlocked(HERE/"design_lock.json",spec)
    while True:
        ready=True;progress=False
        for seed in SEEDS:
            folder=HERE/f"s{seed}"
            teacher=paired.cell_path(KEY,seed)
            if not (folder/"rank72_KD.json").exists() and (teacher/"global_raw_temporal.json").exists():
                train(seed);progress=True
            if not (folder/"rank72_direct.json").exists() and (PAIR/f"{KEY}_s{seed}/adapted_KD.json").exists():
                direct(seed);progress=True
            if not all((folder/f"{k}.json").exists() for k in ARMS):ready=False
        if ready:break
        if not progress:time.sleep(30)
    runs={str(s):check(s) for s in SEEDS}
    lock=HERE/"weights_lock.json"
    if not lock.exists():
        q.dump(lock,dict(utc=datetime.now(timezone.utc).isoformat(),design=q.sha(HERE/"design_lock.json"),primary="rank72_KD",
                         runs=runs,teacher_active=TEACHER_COMPONENTS,structure_selects_from_test=False))
    print("ALL 20 fits + 5 direct SVD frozen",q.sha(lock),flush=True)

if __name__=="__main__":main()
