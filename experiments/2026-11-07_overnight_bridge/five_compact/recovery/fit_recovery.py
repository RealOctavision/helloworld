"""Fixed 800-update recovery, identical next minibatches, augmentation and dropout."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;COMPACT=HERE.parent
sys.path.insert(0,str(COMPACT))
import compress as c
from compress import torch,nn,np,F,m,q,paired,hashlib,time
import math
from datetime import datetime,timezone
STEPS=800
ARMS={"direct_recovery":"rank72_direct","trained_recovery":"rank72_KD"}


def next_rng(seed,source):
    gen=torch.Generator().manual_seed(seed+90187);torch.manual_seed(seed+37517)
    placebo=torch.ones(112,96);sampler=hashlib.sha256()
    for i in range(1,1701):
        ix=torch.randint(16000,(112,),generator=gen);sampler.update(ix.numpy().tobytes())
        if i%2:
            noise=torch.randint(-8,9,(112,30),generator=gen);sampler.update(noise.numpy().tobytes())
        F.dropout(placebo,p=.12,training=True)
    assert sampler.hexdigest()==source["sampling"]
    assert m.rowhash(torch.get_rng_state().numpy())==source["final_rng"]
    return gen


def train(seed):
    path=HERE/f"s{seed}";path.mkdir(exist_ok=True)
    folder=COMPACT/f"s{seed}"
    x,y,ids=paired.data(c.KEY,seed)
    pa=q.read(folder/"targets.json")
    assert pa["source"]["ids"]==m.rowhash(ids) and pa["sha256"]==q.sha(folder/"targets.npz")
    with np.load(folder/"targets.npz") as z:tar=z["dual"]
    assert pa["target_dual"]==m.rowhash(tar)
    tx=torch.from_numpy(x);ty=torch.from_numpy(y);tq=torch.from_numpy(tar)
    parent=q.read(folder/"rank72_KD.json")
    assert parent["rows"]==len(ty)==16000
    records={}
    for arm,origin in ARMS.items():
        out=path/f"{arm}.json";original=q.read(folder/f"{origin}.json")
        if out.exists():
            records[arm]=q.read(out);assert records[arm]["sha256"]==q.sha(out.with_suffix(".pt"));continue
        model=c.release(seed,origin);initial=c.paired.tensors_digest(model.state_dict())
        bn={k:v.clone() for k,v in model.state_dict().items() if k.endswith(("running_mean","running_var","num_batches_tracked"))}
        rng=next_rng(seed,parent);opt=torch.optim.AdamW(model.parameters(),lr=.00006,weight_decay=.00015)
        sampler=hashlib.sha256();time0=time.monotonic()
        for step in range(1,STEPS+1):
            model.train()
            rows=torch.randint(16000,(112,),generator=rng);sampler.update(rows.numpy().tobytes())
            batch=tx[rows]
            if step%2:
                noise=torch.randint(-8,9,batch[:,2].shape,generator=rng);sampler.update(noise.numpy().tobytes())
                batch[:,2]=torch.where(batch[:,1]!=0,(batch[:,2]+noise).clamp(1,1500),0)
            lr=.000015+(.00006-.000015)*.5*(1+math.cos(math.pi*(step-1)/(STEPS-1)))
            for group in opt.param_groups:group["lr"]=lr
            logits=model(batch);ce=F.cross_entropy(logits,ty[rows],label_smoothing=.015)
            loss=.6*ce+.4*F.kl_div(logits.log_softmax(1),tq[rows],reduction="batchmean")
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True);opt.step()
        assert all(torch.equal(u,model.state_dict()[k]) for k,u in bn.items())
        meta=dict(seed=seed,arm=arm,source_model=original["sha256"],source_state=initial,
                  teacher_head=pa["source"]["head"],teacher_encoder=pa["source"]["encoder"],
                  target_hash=m.rowhash(tar),id_hash=m.rowhash(ids),initial_sampling=parent["sampling"],
                  sampling=sampler.hexdigest(),initial_rng=parent["final_rng"],final_rng=m.rowhash(torch.get_rng_state().numpy()),
                  steps=STEPS,previous_steps=1700,rows=len(ty),exposures=112*STEPS,new_unique_labels=0,
                  bn_state_tensors=len(bn),changed_bn=0,optimizer_reset=True,lr_first=.00006,lr_last=lr,
                  last_loss=float(loss.detach()),seconds=time.monotonic()-time0)
        c.store_model(path,arm,model,meta);records[arm]=q.read(out)
        print("fit",seed,arm,round(meta["seconds"],1),flush=True)
    a,b=records.values()
    for key in ("teacher_head","teacher_encoder","target_hash","id_hash","initial_sampling","sampling","initial_rng","final_rng","steps","rows","parameters"):
        assert a[key]==b[key],(seed,key)
    assert a["source_model"]!=b["source_model"] and a["parameters"]==391304
    return {k:{"sha256":r["sha256"],"receipt":q.sha(path/f"{k}.json"),"source":r["source_model"]} for k,r in records.items()}


def release(seed,arm):
    path=HERE/f"s{seed}/{arm}.pt";r=q.read(path.with_suffix(".json"));assert r["sha256"]==q.sha(path)
    model,_=c.build("rank72")
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));return model.eval()


def main():
    m.setup()
    if (HERE/"lock.json").exists():raise RuntimeError("already locked")
    srcs=[HERE/"PROTOCOL.md",Path(__file__),COMPACT/"compress.py",COMPACT/"weights_lock.json",
          COMPACT/"S_May_verification.json",c.PAIR/"fit.py"]
    design={"files":{str(f.relative_to(c.ROOT)):q.sha(f) for f in srcs},"seeds":list(c.SEEDS),"arms":ARMS,
            "post_hoc_from_S_May":True,"primary_followup":"direct_recovery","original_primary_unchanged":"rank72_KD",
            "steps":STEPS,"no_new_label_rows":True}
    m.jsonlocked(HERE/"design_lock.json",design)
    fits={str(seed):train(seed) for seed in c.SEEDS}
    # Wait for the stand-alone evaluator to be finalized and sealed before any scores.
    until=time.monotonic()+7200
    while not (HERE/"eval_specs.json").exists():
        if time.monotonic()>until:raise RuntimeError("evaluation specs not prepared")
        time.sleep(10)
    plans=q.read(HERE/"eval_specs.json")
    for f,expected in plans["files"].items():assert q.sha(HERE/f)==expected
    q.dump(HERE/"lock.json",dict(utc=datetime.now(timezone.utc).isoformat(),doc=q.sha(HERE/"PROTOCOL.md"),
           design=q.sha(HERE/"design_lock.json"),evaluation=q.sha(HERE/"eval_specs.json"),models=fits,
           original=q.sha(COMPACT/"weights_lock.json"),main_followup="direct_recovery"))
    print("LOCK",q.sha(HERE/"lock.json"),flush=True)
if __name__=="__main__":main()
