"""Train LightGBM with balanced class weights. Score calibration on validation only."""
from pathlib import Path
import sys,json,time
import numpy as np
import lightgbm as lgb
from benchmark import HERE, names,load,tuning,macro
from features import stats69,packet_features

def run(p,scope,tr,va,te):
    stable=scope.startswith("stable_")
    out=HERE/p/("lgb_"+scope); out.mkdir(exist_ok=True)
    if (out/"metrics.json").exists():return
    name="lgb_"+scope;scope=scope.removeprefix("stable_")
    c=len(names(p));y=tr["y"]; counts=np.bincount(y,minlength=c)
    def prep(d):
        st=stats69(d["s"],"with_ipt")
        if scope=="stats":return st
        px=packet_features(d["x"],"with_ipt")
        return px if scope=="packet" else np.column_stack([px,st])
    start=time.monotonic()
    ds=lgb.Dataset(prep(tr),label=y,weight=len(y)/(c*counts[y]))
    m=lgb.train(dict(objective="multiclass",num_class=c,verbosity=-1,num_threads=3,
                     max_delta_step=3 if stable else 0,learning_rate=.12,num_leaves=15,min_data_in_leaf=12,max_bin=63,force_col_wise=True,deterministic=True),ds,num_boost_round=60)
    xv=prep(va);best=-1
    for n in (25,60):
        z=m.predict(xv,num_iteration=n,raw_score=True,num_threads=3)
        score,a,prior=tuning(z,va["y"],c)
        if score>best:
            best,alpha,selected=score,a,n
            np.save(out/"val_logits.npy",z.astype("f4"))
    m.save_model(str(out/"weights.txt"),num_iteration=selected)
    z=m.predict(prep(te),num_iteration=selected,raw_score=True,num_threads=3)
    np.save(out/"test_logits.npy",z.astype("f4"))
    r=dict(kind=name,protocol=p,step=selected,alpha=alpha,prior=prior.tolist(),F1=macro(te["y"],(z+alpha*prior).argmax(1),c),seconds=round(time.monotonic()-start,1))
    (out/"metrics.json").write_text(json.dumps(r,indent=2))
    print(p,scope,r["F1"],r["seconds"],flush=True)
if __name__=="__main__":
    import fcntl
    p=sys.argv[1];lock=(HERE/p/".tree.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    data=[load(p,k) for k in ("train","val","test")]
    for scope in sys.argv[2:] or ("stats","packet","all"):run(p,scope,*data)
