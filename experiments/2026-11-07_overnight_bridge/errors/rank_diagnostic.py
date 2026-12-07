"""Retrospective binary ranking at observed original recall; never a deployment rule."""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from assets import CACHE,HERE,MODELS,SEEDS,TEST,TARGETS,CLASSES,setup,table
from cohort import load,score
from models import general,logq
import sys
sys.path.insert(0,str(HERE/"bounded"))
from residual import correction
import torch


def target_margin(z,j):
    rest=z.copy();rest[:,j]=-np.inf
    return z[:,j]-rest.max(1)


def stats(values,y,w,target,base):
    truth=y==target;correct=truth&(base==target);required=int(correct.sum())
    cutoff=np.sort(values[truth])[-required] if required else np.inf
    sel=values>=cutoff
    tp=float(w[truth&sel].sum());fp=float(w[(~truth)&sel].sum());r=float(w[truth].sum());neg=float(w[~truth].sum())
    return dict(support=int(truth.sum()),base_true_detected=required,realized_true_detected=int((truth&sel).sum()),
                true_weight=tp,fp_weight=fp,precision=tp/max(tp+fp,1e-15),recall=tp/max(r,1e-15),
                fpr=fp/max(neg,1e-15),prevalence=r/(neg+r),auc=roc_auc_score(truth,values,sample_weight=w),
                ap=average_precision_score(truth,values,sample_weight=w))


def run():
    setup()
    primary=json.loads((HERE/"selection.lock.json").read_text())["models"]
    b=HERE/"bounded";bnd=json.loads((b/"selection.lock.json").read_text())
    result=[]
    for tag in TEST:
        rows=load(tag);y=rows["y"];w=rows["weight"]
        for model in MODELS:
            for seed in SEEDS:
                q=score(tag,seed,model,rows["id"]);base=q.argmax(1)
                bundle=joblib.load(HERE/f"{model}_{seed}.joblib")
                r=bnd["models"][model]["macro"]
                state=torch.load(b/f"checkpoints/{model}_{seed}_{r['scope']}_{r['features']}.pt",map_location="cpu",weights_only=True)
                z=logq(q)+r["alpha"]*correction(q,rows["features"],r["features"],state)+r["g"]*np.asarray(bnd["log_prior"],dtype="f4")
                original=logq(q);cal=general(q,bundle["general"],primary[model]["recipes"]["macro"])
                for t in TARGETS:
                    variants={"raw_multiclass_margin":target_margin(original,t),
                              "primary_macro_margin":target_margin(cal,t),
                              "bounded_macro_margin":target_margin(z,t)}
                    for arm in ("random","hard"):
                        learner=bundle["bins"][t,arm]
                        vals=[]
                        for j in range(0,len(q),8192):
                            sl=slice(j,j+8192)
                            vals.append(learner.decision_function(np.column_stack([logq(q[sl]),rows["features"][sl]])))
                        variants[f"{arm}_binary_specialist"]=np.concatenate(vals)
                    for k,values in variants.items():
                        result.append(dict(month=tag,model=model,seed=seed,target=CLASSES[t],score=k,
                                           **stats(values,y,w,t,base)))
    table(HERE/"retrospective_rank.csv",result)

if __name__=="__main__":run()
