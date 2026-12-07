"""Fit thresholds on XS calibration, choose on M selection, then score held-out rows."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
H=Path(__file__).resolve().parent
C=53
BOUNDS=[8,16,29]
SHAPE=(C,C)

def read(folder,k):
    return np.load(folder/(k+".npy"),mmap_mode="r")
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def cm(y,p):
    return np.bincount(y.astype("i8")*C+p,minlength=C*C).reshape(SHAPE)
def f1(mat):
    return float(np.mean(2*np.diag(mat)/np.maximum(mat.sum(0)+mat.sum(1),1)))
def length_group(folder):
    x=read(folder,"X");g=np.empty(len(x),"u1")
    for i in range(0,len(x),32768):g[i:i+32768]=np.searchsorted(BOUNDS,(x[i:i+32768,1]!=0).sum(1))
    return g

def fit(z,y,start,fixed=None):
    """Same frequent-first grid and tie-breaking as the team's fit_bias.fit."""
    b=start.astype("f4").copy();scores=z+b
    for grid in [(-1.,-.5,0.,.5,1.),(-.5,-.25,0.,.25,.5),(-.25,0.,.25)]:
        for k in np.argsort(-np.bincount(y,minlength=C)):
            values=scores[:,k].copy();scores[:,k]=-np.inf
            other=scores.argmax(1);top=scores[np.arange(len(y)),other];scores[:,k]=values
            options=[]
            for delta in grid:
                mat=cm(y,np.where(values+delta>top,k,other))
                options.append((f1(mat if fixed is None else mat+fixed),-abs(delta),delta))
            delta=max(options,key=lambda item:item[:2])[-1]
            b[k]+=delta;scores[:,k]+=delta
    return b

def probabilities(method):
    if method=="lgb":
        from tree import lgb,design
        model_path=H/"lgb/round240.txt"
        m=lgb.Booster(model_file=str(model_path))
        engine=None
        if (H/"gpu_engine.txt").exists():
            try:
                import treelite
                from cuml.fil import ForestInference
                engine=ForestInference.load_from_treelite_model(treelite.frontend.from_lightgbm(m),
                         is_classifier=True,output_type="numpy",precision="double")
                cal=H/"calibration";rows=np.random.default_rng(1864).choice(len(read(cal,"y")),2048,replace=False)
                probe=design(read(cal,"X")[rows],read(cal,"s")[rows])
                a=m.predict(probe,raw_score=True,num_threads=6);b=np.log(engine.predict_proba(probe).astype("f8"))
                err=float(np.max(np.abs((a-a.max(1,keepdims=True))-(b-b.max(1,keepdims=True)))))
                valid=np.isfinite(err) and err<.002 and np.array_equal(a.argmax(1),b.argmax(1))
                print("GPU prediction parity",err,valid,flush=True)
                if not valid:engine=None
            except Exception as exc:
                print("Using native LightGBM inference",type(exc).__name__,flush=True);engine=None
        def batch(x,s,e):
            f=design(x,s)
            if engine is None:return m.predict(f,raw_score=True,num_threads=6).astype("f4")
            return np.log(engine.predict_proba(f).astype("f8")).astype("f4")
    else:
        from v2 import model,transform,torch
        model_path=H/"v2/train.pt"
        dev="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(3);m=model();m.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True));m.to(dev).eval()
        @torch.inference_mode()
        def batch(x,s,e):
            vx,vf=transform(x,s,e)
            return np.concatenate([m(torch.from_numpy(vx[i:i+1024]).to(dev),torch.from_numpy(vf[i:i+1024]).to(dev)).cpu().numpy()
                                   for i in range(0,len(vx),1024)])
    return batch,model_path

def logits(method,folder,batch):
    out=H/method;path=out/(folder.name+"_logits.npy")
    if path.exists():return np.load(path,mmap_mode="r")
    x,s,e=[read(folder,k) for k in ["X","s","extra"]]
    tmp=path.with_suffix(".partial.npy");z=np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",shape=(len(x),C))
    for i in range(0,len(x),8192):
        p=slice(i,i+8192);b=batch(x[p],s[p],e[p]);assert np.isfinite(b).all();z[p]=b
        if i%524288==0:print(method,folder.name,i,len(x),flush=True)
    z.flush();del z;tmp.replace(path)
    return np.load(path,mmap_mode="r")

def predict(z,y,g,bias,save=None):
    mat=np.zeros(SHAPE,"i8")
    pred=np.empty(len(y),"u1") if save else None
    for i in range(0,len(y),32768):
        p=slice(i,i+32768);q=(z[p]+bias[g[p]]).argmax(1)
        mat+=cm(y[p],q)
        if save:pred[p]=q
    if save:np.save(save,pred)
    return f1(mat)

def main(method):
    batch,model_path=probabilities(method);out=H/method;freeze=out/"frozen.json"
    if not freeze.exists():
        cal=H/"calibration";sel=H/"selection";y=read(cal,"y");v=read(sel,"y")
        z=logits(method,cal,batch);cg=length_group(cal)
        val=logits(method,sel,batch);vg=length_group(sel)
        mfile=H/"augmentation_manifest.json"
        if not mfile.exists():mfile=H.parent/"2026-11-15_weak8_colab/augmentation_manifest.json"
        prior=np.array(json.loads(mfile.read_text())["train_population"],dtype="f8");prior/=prior.sum()
        q=np.full(C,1/C) if method=="lgb" else np.sqrt(prior)/np.sqrt(prior).sum()
        direction=np.log(prior/q)
        options=[(f1(cm(y,(z+a*direction).argmax(1))),-a) for a in [0,.25,.5,.75,1,1.5,2]]
        alpha=-max(options)[1]
        b=fit(z,y,(alpha*direction).astype("f4"));bb=np.tile(b,(4,1))
        cp=(z+b).argmax(1)
        for k in range(4):
            use=cg==k
            bb[k]=fit(z[use],y[use],b,cm(y[~use],cp[~use]))
            cp[use]=(z[use]+bb[k]).argmax(1)
        choices=[]
        for strength in [0,.5,1]:
            bias=b[None]+strength*(bb-b[None])
            choices.append(dict(strength=strength,score=predict(val,v,vg,bias),bias=bias.tolist()))
        best=max(choices,key=lambda d:(d["score"],-d["strength"]))
        freeze.write_text(json.dumps(dict(calibration_rows=len(y),selection_rows=len(v),alpha=alpha,
                       weights_sha256=digest(model_path),bounds=BOUNDS,best=best,
                       options=[(c["strength"],c["score"]) for c in choices]),indent=2))
    rec=json.loads(freeze.read_text());assert rec["weights_sha256"]==digest(model_path)
    test=H/"test";z=logits(method,test,batch);g=length_group(test);y=read(test,"y")
    score=predict(z,y,g,np.array(rec["best"]["bias"]),out/"test_predictions.npy")
    raw=predict(z,y,g,np.zeros((4,C),"f4"))
    (out/"result.json").write_text(json.dumps(dict(rows=len(y),raw_macro_f1=raw,macro_f1=score,
        predictions_sha256=digest(out/"test_predictions.npy"),freeze_sha256=digest(freeze)),indent=2))
    print("TEST_RESULT",method,score,flush=True)
if __name__=="__main__":main(sys.argv[1])
