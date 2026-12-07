"""Reference checkpoints without target fine-tuning and a target-trained linear probe."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from benchmark import HERE,names,load,inputs,MM,macro,tuning,core

@torch.inference_mode()
def run(p):
    torch.set_num_threads(3)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    ds=[load(p,k) for k in ("train","val","test")]
    ys=[d["y"] for d in ds];target=names(p);c=len(target)
    for kind in (["v1","v2"] if p=="tls" else ["v2"]):
        if (HERE/p/f"untouched_{kind}.json").exists():continue
        w,fn=MM[kind];meta=w.value.meta
        m=fn(num_classes=meta["num_classes"],flowstats_input_size=meta["flowstats_input_size"],ppi_input_channels=3)
        m.load_state_dict(torch.load(HERE/"public_data"/w.value.file_name,weights_only=True,map_location="cpu"));m.eval()
        x,f=inputs(ds[-1],kind)
        z=np.concatenate([m(x[i:i+512],f[i:i+512]).numpy() for i in range(0,len(x),512)])
        src=meta["classes"]; common=sorted(set(src)&set(target)); si=[src.index(n) for n in common]
        mask=np.isin(ys[-1],[target.index(n) for n in common]); y=np.searchsorted(common,np.array(target)[ys[-1][mask]])
        unrestricted=np.array(src)[z[mask].argmax(1)]
        # False outputs outside the intersection count as misses. FP from non-common rows excluded.
        pidx=np.array([common.index(n) if n in common else len(common) for n in unrestricted])
        cm=np.bincount(y*(len(common)+1)+pidx,minlength=(len(common)+1)**2).reshape(len(common)+1,-1)
        unc=float((2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1)))[:-1].mean())
        r=dict(rows=int(mask.sum()),classes=common,unrestricted_F1=unc,forced_common_F1=float(macro(y,z[mask][:,si].argmax(1),len(common))))
        (HERE/p/f"untouched_{kind}.json").write_text(json.dumps(r,indent=2))
    out=HERE/p/"linear_probe";out.mkdir(exist_ok=True)
    w=core.model_30pktTCNET_256(weights=None)
    state=torch.load(core.PUBLIC,weights_only=True,map_location="cpu");state.pop("arcface_module.W",None);w.load_state_dict(state);w.eval();w.backbone_model.save_psizes_hist=False;w.to(device)
    emb=[]
    for d in ds:
        x=torch.from_numpy(d["x"].astype("f4"))
        emb.append(np.concatenate([w(x[i:i+512].to(device)).cpu().numpy() for i in range(0,len(x),512)]))
    print(p,"public embeddings ready",flush=True)
    sc=StandardScaler().fit(emb[0]);tr,va,te=map(sc.transform,emb)
    best=-1
    with threadpool_limits(limits=2):
        for reg in (.1,1):
            clf=LogisticRegression(C=reg,class_weight="balanced",max_iter=400,tol=1e-3,solver="lbfgs").fit(tr,ys[0])
            z=clf.decision_function(va)
            score,a,prior=tuning(z,ys[1],c)
            if score>best:best=score;alpha=a;chosen=reg;model=clf;vz=z
        z=model.decision_function(te)
    np.save(out/"test_logits.npy",z.astype("f2"));np.save(out/"val_logits.npy",vz.astype("f2"))
    r=dict(kind="linear_probe",protocol=p,alpha=alpha,prior=prior.tolist(),regularization_C=chosen,F1=float(macro(ys[2],(z+alpha*prior).argmax(1),c)),iterations=model.n_iter_.tolist())
    (out/"metrics.json").write_text(json.dumps(r,indent=2));print(p,r["F1"],flush=True)
if __name__=="__main__":
    for p in sys.argv[1:] or ("quic","tls"):
        if (HERE/p/"linear_probe/metrics.json").exists():continue
        while not (HERE/p/"split.json").exists():time.sleep(5)
        run(p)
