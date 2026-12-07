"""Fine-tune the official MM-CESNET-v2 with the two capstone sampling schedules."""
from pathlib import Path
import hashlib, json, math, sys, time
import numpy as np
import torch
from torch import nn
from cesnet_models.models import MM_CESNET_V2_Weights, mm_cesnet_v2

H = Path(__file__).resolve().parent
WEAK = H.parent/"2026-11-15_weak8_colab"
TARGET = H.parent/"2026-11-15_target90_colab"
PUB = H.parent/"2026-11-18_quic_tls_comparison/public_data"
OUT = H/"v2"
W = MM_CESNET_V2_Weights.DEFAULT

def transform(x,s,e):
    t=W.value.transforms
    x=t["ppi_transform"](np.array(x,dtype="f4",copy=True))
    a=t["flowstats_transform"](np.column_stack([s[:,:4],s[:,20],e[:,:3]]))
    h=t["flowstats_phist_transform"](np.column_stack([s[:,4:20],s[:,21:]]))
    f=np.column_stack([a,e[:,3:],h])
    return np.ascontiguousarray(x,dtype="f4"),np.ascontiguousarray(f,dtype="f4")

def model():
    meta=W.value.meta
    m=mm_cesnet_v2(num_classes=meta["num_classes"],flowstats_input_size=meta["flowstats_input_size"],ppi_input_channels=3)
    m.load_state_dict(torch.load(PUB/W.value.file_name,weights_only=True,map_location="cpu"))
    labels=json.loads((WEAK/"model_bundle/manifest.json").read_text())["classes"]
    source=list(meta["classes"]);old=m.classifier
    m.classifier=nn.Linear(old.in_features,len(labels))
    with torch.no_grad():
        for j,k in enumerate(labels):
            if k in source:
                i=source.index(k)
                m.classifier.weight[j].copy_(old.weight[i]);m.classifier.bias[j].copy_(old.bias[i])
    return m

def array(folder,k):
    return np.load(folder/(k+".npy"),mmap_mode="r")

def transformed(folder):
    x,s,e=(array(folder,k) for k in ["X","s","extra"])
    cache=folder/"v2_ready.json"
    if not cache.exists():
        xx=np.lib.format.open_memmap(folder/"v2_x.npy",mode="w+",dtype="f4",shape=x.shape)
        ff=np.lib.format.open_memmap(folder/"v2_f.npy",mode="w+",dtype="f4",shape=(len(x),43))
        for lo in range(0,len(x),16384):
            p=slice(lo,lo+16384);xx[p],ff[p]=transform(x[p],s[p],e[p])
        xx.flush();ff.flush();cache.write_text(json.dumps(dict(rows=len(x))))
    return array(folder,"v2_x"),array(folder,"v2_f")

def run(stage):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3);torch.backends.nnpack.set_flags(False)
    dev="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    first=stage=="base"
    orig=TARGET/"runs/fresh_position_100000_with_ipt_s815" if first else WEAK/"runs/context_stats_with_ipt"
    spec=json.loads((orig/"protocol.json").read_text())
    expected=json.loads((orig/"complete.json").read_text())["batch_order_sha256"]
    folder=H/stage
    assert (folder/"ready.json").exists()
    x,f=transformed(folder);y=array(folder,"y")
    ns=spec["steps"];seed=spec["seed"];n=spec["batch"];q=np.array(spec["sample_prior"])
    buckets=[np.flatnonzero(y==c) for c in range(53)]
    torch.manual_seed(seed);m=model()
    if not first:m.load_state_dict(torch.load(OUT/"base.pt",map_location="cpu",weights_only=True))
    m.to(dev).train()
    lr=spec["lr"]; opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    rng=np.random.default_rng(seed);order=hashlib.sha256()
    saved=OUT/(stage+"_resume.pt");resume=0
    if saved.exists():
        ck=torch.load(saved,weights_only=True,map_location="cpu");resume=ck["step"]
        m.load_state_dict(ck["state"]);opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_cpu"])
        if dev=="mps":torch.mps.set_rng_state(ck["rng_dev"])
        if dev=="cuda":torch.cuda.set_rng_state(ck["rng_dev"])
    start=time.monotonic()
    print("start",stage,dev,len(y),ns,resume,flush=True)
    for step in range(1,ns+1):
        labels=rng.choice(53,n,p=q) if first else np.minimum(np.searchsorted(np.cumsum(q),rng.random(n)),52)
        uniforms=rng.random(n)
        ix=np.array([buckets[c][min(int(u*len(buckets[c])),len(buckets[c])-1)] for c,u in zip(labels,uniforms)])
        order.update(ix.astype("<i8",copy=False).tobytes())
        if step<=resume:continue
        opt.param_groups[0]["lr"]=lr*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/ns))/2)
        z=m(torch.from_numpy(x[ix]).to(dev),torch.from_numpy(f[ix]).to(dev))
        loss=nn.functional.cross_entropy(z,torch.from_numpy(y[ix].astype("i8")).to(dev))
        opt.zero_grad(set_to_none=True);loss.backward();grad=nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if step%1000==0:
            assert math.isfinite(float(loss.detach().cpu())) and math.isfinite(float(grad.cpu()))
            print(stage,step,round(float(loss.detach().cpu()),4),round(time.monotonic()-start),flush=True)
        if step%4000==0 and step<ns:
            gpu_rng=torch.mps.get_rng_state() if dev=="mps" else torch.cuda.get_rng_state() if dev=="cuda" else torch.get_rng_state()
            tmp=saved.with_suffix(".tmp");torch.save(dict(step=step,state=m.state_dict(),optimizer=opt.state_dict(),
                rng_cpu=torch.get_rng_state(),rng_dev=gpu_rng),tmp);tmp.replace(saved)
    assert order.hexdigest()==expected,(order.hexdigest(),expected)
    torch.save(m.cpu().state_dict(),OUT/(stage+".pt"))
    (OUT/(stage+".json")).write_text(json.dumps(dict(seed=seed,steps=ns,rows=len(y),device=dev,
        batch=n,batch_order_sha256=order.hexdigest(),official_pretraining=W.value.file_name),indent=2))
    print("finished",stage,flush=True)

if __name__=="__main__":run(sys.argv[1])
