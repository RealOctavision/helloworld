"""An individual uncertainty × bytes comparator for models with archived probabilities."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier

HERE=Path(__file__).resolve().parent


def score(name,b,y,p,day,probability):
    assert len(b)==len(probability)==len(y)==len(p)
    assert np.all(np.isfinite(probability)&(probability>=0)&(probability<=1))
    result={}
    for m in np.unique(day//100):
        month=np.flatnonzero(day//100==m)
        if len(month)<500:
            continue
        indices=np.random.default_rng(87001+int(m)).permutation(month)
        ix=indices[np.argsort(-b[indices]*(1-probability[indices]),kind="stable")[:500]]
        assert len(set(ix))==500
        corrected=p.copy()
        corrected[ix]=y[ix]
        c=max(int(p.max()),int(y.max()))+1
        resid=np.bincount(corrected[month],weights=b[month],minlength=c)-np.bincount(y[month],weights=b[month],minlength=c)
        result[str(m)]=float(50*np.abs(resid).sum()/b[month].sum())
    (HERE/f"confidence_{name}.json").write_text(json.dumps(result,indent=2)+"\n")


def ucd():
    with np.load(HERE.parent/"2026-11-15_external_datasets/ucd/all.npz") as z:
        x=z["X"][:,1]*z["X"][:,2]
        _,y=np.unique(z["app"],return_inverse=True)
        train=z["source"]=="human"
        hold=np.flatnonzero((z["source"]=="pretrain")&~np.isin(z["sd_hash"],z["sd_hash"][train]))
        _,keep=np.unique(z["id"][hold],return_index=True)
        hold=hold[np.sort(keep)]
    model=RandomForestClassifier(n_estimators=160,min_samples_leaf=3,class_weight="balanced_subsample",random_state=811,n_jobs=2)
    probs=model.fit(x[train],y[train]).predict_proba(x[hold])
    with np.load(HERE/"ucd.npz") as z:
        assert np.array_equal(z["y"],y[hold]) and np.array_equal(z["pred"],model.classes_[probs.argmax(1)])
        score("ucd",z["b"],z["y"],z["pred"],z["day"],probs.max(1))


def tls():
    directory=HERE.parent/"2026-11-18_quic_tls_comparison/tls"
    model=directory/"joint_811"
    meta=json.loads((model/"metrics.json").read_text())
    logits=np.load(model/"test_logits.npy")+meta["alpha"]*np.array(meta["prior"])
    pred=np.load(model/"test_pred.npy")
    assert np.array_equal(pred,logits.argmax(1))
    probs=1/np.exp(logits-logits.max(1,keepdims=True)).sum(1)
    with np.load(directory/"test.npz") as z:
        score("tls",z["b"],z["y"],pred,z["day"],probs)


if __name__=="__main__":
    ucd()
    tls()
