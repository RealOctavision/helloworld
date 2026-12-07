"""Fit the inherited final teacher control using the frozen original optimization body."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NEW=HERE.parent;FACTOR=NEW.parent
OLDER=FACTOR/"init_control/full_teacher_continuation"
sys.path.insert(0,str(OLDER))
from train_full import ARM, make, load_full, save, buffer_hash, original
SEEDS=tuple(range(206,211))
def read(path):return json.loads(path.read_text())

def freeze():
    assert (NEW/"long_control/readout/RESULTS.md").exists() and (NEW/"readout_verification.json").exists()
    legacy=read(OLDER/"design_lock.json");assert original.sha(OLDER/"train_full.py")==legacy["source_sha256"][str((OLDER/"train_full.py").relative_to(original.ROOT))]
    assert all(original.sha(original.ROOT/k)==v for k,v in legacy["source_sha256"].items())
    local=(HERE/"fit_final.py").read_text()
    older=(OLDER/"train_full.py").read_text()
    marker="    m=make(seed);"+" original_state="
    tail="\n\ndef seal():"
    assert local.split(marker,1)[1].split(tail,1)[0]==older.split(marker,1)[1].split(tail,1)[0]
    records={}
    for seed in SEEDS:
        teach=NEW/"teachers"/f"s{seed}";short=NEW/"students"/f"s{seed}";long=NEW/"long_control/runs"/f"s{seed}"
        t=read(teach/"locked.json");c=read(long/"done.json")
        assert original.sha(teach/"best.pt")==t["best_sha256"]==c["teacher_sha256"]
        assert original.sha(short/"matched_train_logits.npz")==c["teacher_logits_sha256"]
        assert original.sha(NEW/"inputs"/f"s{seed}.npz")==c["inputs_sha256"]
        assert original.sha(long/"I_KD_50.pt")==c["result"]["sha256"]
        records[str(seed)]=dict(M2=t["best_sha256"],logits=c["teacher_logits_sha256"],input=c["inputs_sha256"],
            compact_sha256=c["result"]["sha256"],order_sha256=c["result"]["batch_indices_sha256"],
            validation_ids_sha256=read(short/"calibration.json")["validation_ids_sha256"])
    paths=[OLDER/"design_lock.json",OLDER/"train_full.py",OLDER/"PROTOCOL.md",HERE/"PROTOCOL.md",HERE/"fit_final.py",
        NEW/"lock.json",NEW/"long_control/lock.json",NEW/"series_design_lock.json"]
    lock=HERE/"design_lock.json"
    if lock.exists():raise FileExistsError(lock)
    original.write(lock,dict(utc=datetime.now(timezone.utc).isoformat(),arm=ARM,seeds=SEEDS,parents=records,
        source_sha256={str(k.relative_to(original.ROOT)):original.sha(k) for k in paths},
        optimizer_fit_body_textually_identical=True,prior_new_seed_results_known=True))

def fit(seed):
    design=read(HERE/"design_lock.json")
    assert all(original.sha(original.ROOT/k)==v for k,v in design["source_sha256"].items())
    parent=design["parents"][str(seed)]
    compact=read(NEW/"long_control/runs"/f"s{seed}"/"done.json")["result"]
    assert compact["sha256"]==parent["compact_sha256"] and compact["batch_indices_sha256"]==parent["order_sha256"]
    path=NEW/"inputs"/f"s{seed}.npz"; assert original.sha(path)==parent["input"]
    with np.load(path) as z:train=dict(z)
    val=original.read_split("google_included20","validation")
    assert original.arrsha(val["id"])==parent["validation_ids_sha256"]
    source=NEW/"students"/f"s{seed}"/"matched_train_logits.npz";assert original.sha(source)==parent["logits"]
    with np.load(source) as z:
        assert np.array_equal(z["id"],train["id"]);logits=torch.from_numpy(z["logits"]).float()
    x=torch.from_numpy(train["X"]).float();y=torch.from_numpy(train["y"]).long()
    vx=torch.from_numpy(val["X"]).float();vy=torch.from_numpy(val["y"]).long()
    p=NEW/"teachers"/f"s{seed}"/"best.pt";assert original.sha(p)==parent["M2"]
    m=make(seed); original_state=torch.load(p,map_location='cpu',weights_only=True)['model'];m.load_state_dict(original_state,strict=True)
    assert all(torch.equal(t,original_state[n]) for n,t in m.state_dict().items()); del original_state
    params=sum(t.numel() for t in m.parameters()); assert params==695593 and all(t.requires_grad for t in m.parameters())
    m.eval(); initial_buffers=buffer_hash(m); assert not any(m0.training for m0 in m.modules())
    with torch.no_grad(): ck=m(x[::100]); err=(ck-logits[::100]).abs().max().item(); assert err<.01
    rec=original.val(m,vx,vy); dest=HERE/'runs'/f's{seed}';dest.mkdir(exist_ok=True,parents=True)
    if (dest/'done.json').exists():raise FileExistsError(dest)
    path=dest/f'{ARM}.pt';save(path,m,seed,0); hist=[dict(epoch=0,**rec)]; best=(rec['f1'],-rec['ce'],0)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    def lr_fun(i):
        if i<160:return (i+1)/160
        return .5*(1+math.cos(math.pi*(i-160)/1440))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_fun)
    idxdigest=hashlib.sha256(); steps=0; start=time.monotonic()
    print('seed',seed,'initial',rec,'starting',flush=True)
    for epoch in range(1,51):
        g=torch.Generator().manual_seed(seed*100000+epoch-1); order=torch.randperm(len(x),generator=g); idxdigest.update(order.numpy().tobytes())
        for idx in order.split(128):
            z=m(x[idx]); loss=original.kd_loss(z,y[idx],logits[idx],.5,2); assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();scheduler.step();steps+=1
        vr=original.val(m,vx,vy); hist.append(dict(epoch=epoch,**vr)); key=(vr['f1'],-vr['ce'],-epoch)
        if key>best:best=key;save(path,m,seed,epoch)
        if epoch%5==0: print(seed,epoch,round(vr['f1'],4),round(time.monotonic()-start,1),flush=True)
    assert steps==compact['steps'] and idxdigest.hexdigest()==compact['batch_indices_sha256'] and buffer_hash(m)==initial_buffers
    selected=-best[-1]; replay=original.val(load_full(path),vx,vy);assert hist[selected]==dict(epoch=selected,**replay)
    original.write(dest/'val_history.json',hist)
    original.write(dest/'done.json',dict(seed=seed,arm=ARM,params=params,steps=steps,batch_indices_sha256=idxdigest.hexdigest(),epoch=selected,score=hist[selected],initial_score=hist[0],sha256=original.sha(path),raw_input_sha256=original.sha(source),source_M2_sha256=original.sha(p),cached_logit_spot_max_abs=err,buffer_sha256=initial_buffers,comparison_state_sha256=compact['sha256'],design_sha256=original.sha(HERE/'design_lock.json'),seconds=time.monotonic()-start))


def seal():
    outputs={}
    for seed in SEEDS:
        cp=HERE/"runs"/f"s{seed}"/(ARM+".pt")
        result=read(cp.parent/"done.json")
        assert original.sha(cp)==result["sha256"] and result["design_sha256"]==original.sha(HERE/"design_lock.json")
        outputs[str(seed)]=result
    original.write(HERE/"training_lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=original.sha(HERE/"design_lock.json"),outputs=outputs))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["freeze","fit","series","seal"]);parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32);torch.backends.nnpack.set_flags(False)
    if args.stage=="freeze":freeze()
    elif args.stage=="fit":fit(args.seed)
    elif args.stage=="seal":seal()
    else:
        for s in SEEDS:
            if not (HERE/"runs"/f"s{s}"/"done.json").exists():
                with (HERE/f"fit_s{s}.log").open("a") as log:
                    subprocess.run([sys.executable,str(HERE/"fit_final.py"),"fit","--seed",str(s)],stdout=log,stderr=subprocess.STDOUT,check=True)
            print("locked",s,flush=True)
        seal()
