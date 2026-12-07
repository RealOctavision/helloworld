"""Fit eight paired residual readouts per source, then select on development populations."""
import copy
import hashlib
import math
import time
from repr_model import (ALPHAS, AREA, LOSSES, OUT, SEEDS, STEPS, VIEWS, Deployment, Extractor,
                        ResidualHead, checkpoint, features, load_model, np, rc, torch)
from setup_kd import BANK, BASE, HIST, blocks, setup, timestamp, weights_hash
from torch.nn import functional as F


def key(view,loss,step,alpha):
    return f"{view}_{loss}_{step}_{alpha:.2f}"


def dump_tensor(path,data):
    tmp=path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def metrics(y,hard):
    result=rc.metric(y,hard,20)
    return {k:result[k] for k in ("natural","uniform","accuracy")}


def prepare(source):
    cache=rc.read(BANK/f"receipt_s{source}.json")
    model=Extractor(source,"RM").eval()
    with np.load(BANK/f"hint_s{source}.npz") as z:
        torch.testing.assert_close(model.student.encoder.cnn_ppi.v,torch.from_numpy(z["projector"]),rtol=0,atol=0)
    parts=[]
    for i,(_,path) in enumerate(blocks(source)):
        assert cache["blocks"][i]["dataset_sha256"]==rc.sha(path)
        with np.load(path) as z:
            parts.append({k:z[k] for k in ("X","y","id","month")})
    train={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    with np.load(BANK/f"targets_s{source}.npz") as z:
        for k in ("id","y","month"):
            np.testing.assert_array_equal(z[k],train[k])
        targets=torch.from_numpy(z["probs"])
    x=train.pop("X")
    raw=features(model,x)
    original=load_model("KD",source).eval()
    sample=np.linspace(0,len(x)-1,192,dtype=int)
    with torch.inference_mode():
        torch.testing.assert_close(raw[sample,:20],original(torch.from_numpy(x[sample])),atol=2e-5,rtol=1e-5)
    del x
    mean=raw.mean(0)
    std=raw.std(0,unbiased=False).clamp_min(.025)
    dump_tensor(AREA/f"checkpoints/norm_s{source}.pt",dict(mean=mean,std=std))
    data=dict(base=raw[:,:20].clone(),standard=(raw-mean)/std,labels=torch.from_numpy(train["y"]),
              q=targets,weights=rc.sample_weights(train))
    del raw
    manifest=rc.read(HIST/"data_manifest.json")["files"]
    validation={}
    for month in ("202407","202411","202503"):
        path=BASE/f"val_{month}.npz"
        assert rc.sha(path)==manifest[f"mixed20/{path.name}"]
        with np.load(path) as z:
            raw=features(model,z["X"])
            y=z["y"]
        validation[month]=((raw-mean)/std,raw[:,:20].clone(),y)
    return data,validation


def train(source,view,loss_name,data,validation):
    torch.manual_seed(source+2026110701)
    model=ResidualHead(view)
    initial=weights_hash(model)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    generator=torch.Generator().manual_seed(source+2026110702)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
    stream=hashlib.sha256()
    scores={}
    start=time.perf_counter()
    for step in range(1,3001):
        idx=torch.multinomial(data["weights"],384,replacement=True,generator=generator)
        stream.update(idx.numpy().tobytes())
        optimizer.param_groups[0]["lr"]=.001*(.25+.75*.5*(1+math.cos(math.pi*(step-1)/3000)))
        z=data["base"][idx]+model(data["standard"][idx])
        cef=F.cross_entropy(z,data["labels"][idx],label_smoothing=.015)
        loss=cef
        if loss_name=="KD":
            kd=(-data["q"][idx]*z.log_softmax(1)).sum(1).mean()
            loss=.65*cef+.35*kd
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),model.parameters()):
                a.lerp_(b,.02)
        if step not in STEPS:
            continue
        path=checkpoint(source,view,loss_name,step)
        dump_tensor(path,ema.state_dict())
        with torch.inference_mode():
            for month,(valid,logits,labels) in validation.items():
                delta=torch.cat([ema(batch) for batch in valid.split(1024)])
                for alpha in ALPHAS:
                    hard=(logits+alpha*delta).argmax(1).numpy()
                    scores.setdefault(key(view,loss_name,step,alpha),{})[month]=metrics(labels,hard)
    print(source,view,loss_name,"secs",round(time.perf_counter()-start,1),flush=True)
    return scores,initial,stream.hexdigest()


def fit_source(source):
    data,val=prepare(source)
    baselines={month:metrics(y,logits.argmax(1).numpy()) for month,(_,logits,y) in val.items()}
    base_lock=rc.read(OUT/"lock.json")
    for m in baselines:
        np.testing.assert_allclose(baselines[m]["natural"],base_lock["dev"][str(source)]["KD"][m]["natural"],atol=.0001)
    scores={};hashes={};inits=set();streams=set()
    for view in VIEWS:
        for loss in LOSSES:
            scores1,initial,stream=train(source,view,loss,data,val)
            scores.update(scores1)
            inits.add(initial);streams.add(stream)
            for step in STEPS:
                path=checkpoint(source,view,loss,step)
                hashes[f"{view}_{loss}_{step}"]=rc.sha(path)
    assert len(inits)==len(streams)==1
    info=dict(parent_checkpoint_sha256=rc.sha(OUT/f"ckpt/KD_s{source}.pt"),
              normalizer_sha256=rc.sha(AREA/f"checkpoints/norm_s{source}.pt"),checkpoints=hashes,
              initialization_sha256=inits.pop(),sampler_stream_sha256=streams.pop(),
              targets_sha256=rc.sha(BANK/f"targets_s{source}.npz"),training_rows=len(data["labels"]))
    rc.dump(AREA/f"development_s{source}.json",dict(info=info,scores=scores,baseline=baselines))
    return info,scores,baselines


def main():
    if (AREA/"lock.json").exists():
        raise RuntimeError("The residual study has already frozen")
    assert rc.sha(AREA/"PROTOCOL.md")=="616b9ad4620547e2b2efa4bcead8a8056830b131f3a0aa5ebfd9cf237f381f1f"
    assert rc.read(OUT/"crossed/lock.json")["base_lock_sha256"]==rc.sha(OUT/"lock.json")
    (AREA/"checkpoints").mkdir(exist_ok=True)
    info={};development={};baseline={}
    for source in SEEDS:
        info[source],development[source],baseline[source]=fit_source(source)
    options={};qualifications={}
    for view in VIEWS:
        for loss in LOSSES:
            for step in STEPS:
                for alpha in ALPHAS:
                    k=key(view,loss,step,alpha)
                    options[k]=dict(view=view,loss=loss,step=step,alpha=alpha)
                    diff=[development[s][k]["202503"]["natural"]-baseline[s]["202503"]["natural"] for s in SEEDS]
                    floor=min(development[s][k][m]["uniform"]-baseline[s][m]["uniform"] for s in SEEDS for m in baseline[s])
                    qualifications[k]=dict(passes=bool(min(diff)>0 and floor>=-.003),march_gain=diff,min_uniform_change=floor,
                        rank=[float(min(diff)),float(np.mean(diff)),float(floor)])
    viable=[k for k,q in qualifications.items() if q["passes"]]
    selected=max(viable,key=lambda k:qualifications[k]["rank"]) if viable else "B"
    fixed=[key(v,l,1500,.5) for v in VIEWS for l in LOSSES]
    # One standalone deployed file per source if a new candidate passes selection.
    deploy={}
    path_dir=AREA/"deployed";path_dir.mkdir(exist_ok=True)
    for source in SEEDS:
        mdl=load_model("KD",source) if selected=="B" else Deployment(source,**options[selected])
        output=path_dir/f"student_s{source}.pt"
        dump_tensor(output,mdl.state_dict())
        p=sum(t.numel() for t in mdl.parameters())
        b=sum(t.numel() for t in mdl.buffers())
        sizes=sum(t.numel()*t.element_size() for t in (*mdl.parameters(),*mdl.buffers()))
        assert p+b<=509562
        deploy[source]=dict(path=str(output.relative_to(OUT)),file_sha256=rc.sha(output),nn_parameters=p,
                buffer_scalars=b,all_state_scalars=p+b,tensor_bytes=sizes,file_bytes=output.stat().st_size)
    output=dict(locked_utc=timestamp(),protocol_sha256=rc.sha(AREA/"PROTOCOL.md"),
                code={n:rc.sha(AREA/n) for n in ("fit.py","repr_model.py")},base_lock_sha256=rc.sha(OUT/"lock.json"),
                crossed_lock_sha256=rc.sha(OUT/"crossed/lock.json"),samples=SEEDS,sources=info,
                methods=options,selection_diagnostics=qualifications,selected=selected,eligible=len(viable),
                fixed_contrasts=fixed,deployed=deploy,
                dev_files={str(s):rc.sha(AREA/f"development_s{s}.json") for s in SEEDS})
    rc.dump(AREA/"lock.json",output)
    print("LOCKED",selected,"eligible",len(viable),"state",deploy,flush=True)


if __name__=="__main__":
    setup()
    main()
