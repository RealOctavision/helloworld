"""Fixed-source QUIC encoders on UC Davis. No validation labels or target search.

Use the two archived 400-per-class training draws. For each draw, use nested
10/50/200/400 examples per class, the same for all encoders. Fix C=1, source
checkpoint seed=811. Report both human and script sets; drop script packet
patterns shared with either training draw or human so every comparison is paired.
"""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/"2026-11-18_quic_tls_comparison"
U=OUT.parent/"2026-11-15_external_datasets/ucd"
sys.path.insert(0,str(OLD))
from benchmark import core,make,macro

def get(path):
    with np.load(path) as z:return dict(z)
def key(x):
    return np.ascontiguousarray(x[:,1]*x[:,2],dtype="<i2").view("V60").ravel()

def extract(kind,x):
    if kind=="public256":
        m=core.model_30pktTCNET_256(weights=None)
        weights=torch.load(core.PUBLIC,weights_only=True,map_location="cpu")
        weights.pop("arcface_module.W",None);m.load_state_dict(weights)
        m.backbone_model.save_psizes_hist=False;fn=m
    else:
        m=make("position",53,811)
        if kind=="team1792":m.load_state_dict(torch.load(OLD/"quic/position_811/weights.pt",weights_only=True,map_location="cpu"))
        fn=m.features
    m.eval();core.setup(2)
    with torch.inference_mode():
        return np.concatenate([fn(xx).numpy() for xx in torch.from_numpy(x.astype("f4")).split(256)])
def main():
    ds={s:get(U/"bundle"/f"train_s{s}.npz") for s in (701,702)};human=get(U/"test_human.npz");a=get(U/"all.npz")
    occupied=np.unique(np.concatenate([key(ds[s]["X"]) for s in ds]))
    assert not np.isin(key(human["X"]),occupied).any()
    script=(a["source"]=="script")&~np.isin(key(a["X"]),np.union1d(occupied,key(human["X"])))
    labels=sorted(set(a["app"]));script_y=np.searchsorted(labels,a["app"][script])
    sets=[ds[701]["X"],ds[702]["X"],human["X"],a["X"][script]]
    offsets=np.cumsum([len(x) for x in sets])[:-1]
    rows=[]
    for method in ("public256","public1792","team1792"):
        xs=np.split(extract(method,np.concatenate(sets)),offsets)
        for j,seed in enumerate(ds):
            rng=np.random.default_rng(seed+6000);y=ds[seed]["y"];orders=[rng.permutation(np.flatnonzero(y==c)) for c in range(5)]
            for n in (10,50,200,400):
                ids=np.concatenate([o[:n] for o in orders]);sc=StandardScaler().fit(xs[j][ids])
                with threadpool_limits(limits=2):
                    model=LogisticRegression(C=1,max_iter=1000,tol=1e-4,solver="lbfgs").fit(sc.transform(xs[j][ids]),y[ids])
                assert model.n_iter_.max()<1000
                for subset,xx,yy in [("human",xs[2],human["y"]),("script",xs[3],script_y)]:
                    pred=model.predict(sc.transform(xx));rows.append(dict(model=method,examples_per_service=n,seed=seed,subset=subset,rows=len(yy),f1=macro(yy,pred,5),correct=int(sum(pred==yy))))
    with (OUT/"few_labels.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    print("UC Davis",len(human["y"]),int(script.sum()),int((a["source"]=="script").sum()),flush=True)
if __name__=="__main__":main()
