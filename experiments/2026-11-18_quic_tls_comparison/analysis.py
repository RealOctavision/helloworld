"""Aggregate seed-wise scores and paired day-resampling intervals; never tune on test."""
import csv,json,sys
from pathlib import Path
import numpy as np
from benchmark import HERE,names,load

def summarize(y,p,b,day,c):
    dates=np.unique(day);i=np.searchsorted(dates,day)
    def bins(j,w=None):return np.bincount(i*c+j,weights=w,minlength=len(dates)*c).reshape(-1,c)
    return np.stack([bins(y),bins(p),bins(y,(y==p).astype(float)),bins(y,b),bins(p,b)])
def stats(t,rare):
    actual,pred,tp,b1,b2=t
    f=2*tp/np.maximum(1,actual+pred)
    return dict(f1=f.mean(-1),observed_f1=f.sum(-1)/np.maximum(1,(actual>0).sum(-1)),accuracy=tp.sum(-1)/actual.sum(-1),
       byte_tv=.5*np.abs((b1-b2)/b1.sum(-1,keepdims=True)).sum(-1),rare_f1=f[...,rare].mean(-1))
def save_csv(file,rows):
    with file.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def select_fusion(zn,zt,vy,c,prior):
    # Apply the same right to add the same statistics tree to all whole-flow reference methods.
    from benchmark import macro
    # Deterministic validation sample for mixing, full test kept separate.
    rng=np.random.default_rng(19);idx=np.sort(rng.choice(len(vy),min(12000,len(vy)),replace=False))
    a=zn[idx].astype("f4");b=zt[idx].astype("f4"); y=vy[idx]
    best=-1
    for weight in (0,.25,.5,.75,1):
        mix=(1-weight)*a+weight*b
        for alpha in (0,.25,.5,.75,1):
            v=macro(y,(mix+alpha*prior).argmax(1),c)
            if v>best:best,w,h=v,weight,alpha
    return w,h
def run(p):
    folder=HERE/p; labels=names(p);c=len(labels)
    y,b,day=(lambda d:(d["y"],d["b"],d["day"]))(load(p,"test")); va=load(p,"val")["y"]
    rare=np.argsort(np.bincount(va,minlength=c),kind="stable")[:c//4]
    tree=folder/"lgb_stable_stats"; tv=np.load(tree/"val_logits.npy",mmap_mode="r");tt=np.load(tree/"test_logits.npy",mmap_mode="r")
    fulltree=folder/"lgb_stable_all"
    fv=np.load(fulltree/"val_logits.npy",mmap_mode="r");ft=np.load(fulltree/"test_logits.npy",mmap_mode="r")
    items={};profiles=[];settings=[]
    for file in sorted(folder.glob("*/metrics.json")):
        r=json.loads(file.read_text()); nm=r["kind"]; seed=r.get("seed",0);budget=r.get("budget",768)
        if budget!=768:nm+=f"_{budget}"
        z=np.load(file.parent/"test_logits.npy",mmap_mode="r");prior=np.asarray(r["prior"],dtype="f4")
        # Avoid unnecessary float64 matrices. Raw and calibrated metrics use identical rows.
        zc=z.astype("f4")+r["alpha"]*prior
        preds={nm:zc.argmax(1)}
        if r["kind"] in ("joint","v1","v2","v1_warm","v2_warm","author_ft","position","position_notime","joint_notime"):
            preds[nm+"-raw"]=z.argmax(1)
        if r["kind"] in ("joint","v1","v2","v1_warm","v2_warm","author_ft","position","pooled"):
            zn=np.load(file.parent/"val_logits.npy",mmap_mode="r")
            w,h=select_fusion(zn,tv,va,c,prior)
            preds[nm+"+tree"]=((1-w)*z.astype("f4")+w*tt.astype("f4")+h*prior).argmax(1)
            settings.append(dict(method=nm,seed=seed,tree="stats",tree_weight=w,alpha=h))
            if r["kind"] in ("joint","position","v1_warm","v2_warm","author_ft"):
                w,h=select_fusion(zn,fv,va,c,prior)
                preds[nm+"+alltree"]=((1-w)*z.astype("f4")+w*ft.astype("f4")+h*prior).argmax(1)
                settings.append(dict(method=nm,seed=seed,tree="packet_and_stats",tree_weight=w,alpha=h))
        for name,pp in preds.items():
            table=summarize(y,pp,b,day,c)
            items.setdefault(name,{})[seed]=table
        if nm=="joint":
            pred=preds[nm];np.save(folder/f"joint_{seed}/test_pred.npy",pred)
    rows=[];perclass=[];permonth=[]
    for name,g in items.items():
        per=[stats(t.sum(1),rare) for t in g.values()]
        row=dict(method=name,seeds=len(g))
        for k in per[0]:row[k]=float(np.mean([v[k] for v in per]))
        row["seed_f1"]="/".join(f"{v['f1']*100:.3f}" for v in per)
        rows.append(row)
        for j,label in enumerate(labels):
            a=np.array([t.sum(1)[:,j] for t in g.values()]); ty,py,tp=a[:,0],a[:,1],a[:,2]
            perclass.append(dict(method=name,service=label,n=int(ty[0]),f1=float(np.mean(2*tp/np.maximum(ty+py,1))),precision=float(np.mean(tp/np.maximum(py,1))),recall=float(np.mean(tp/np.maximum(ty,1))),rare=int(j in rare)))
        for month in np.unique(day//100):
            good=np.unique(day)//100==month;m=[stats(t[:,good].sum(1),rare) for t in g.values()]
            permonth.append(dict(method=name,month=int(month),f1=float(np.mean([v["f1"] for v in m])),byte_tv=float(np.mean([v["byte_tv"] for v in m]))))
    save_csv(folder/"summary.csv",rows);save_csv(folder/"services.csv",perclass);save_csv(folder/"months.csv",permonth);save_csv(folder/"fusion.csv",settings)
    pairs=[]
    for a in ("joint","joint+tree","joint+alltree","joint_3072","joint_3072+tree","joint_3072+alltree","position"):
        choices= ["author_ft","pooled","position_notime"] if a=="position" else (["v1_warm_3072","v2_warm_3072","v2_3072","author_ft_3072"] if "3072" in a else ["v1","v1_warm","v2","v2_warm","author_ft","position","pooled","joint_notime","lgb_all","lgb_stable_all"])
        for bb in choices:
            bname=bb+("+tree" if "+tree" in a and bb.startswith(("v1","v2","position","author_ft","pooled")) else "")
            if "+alltree" in a and bb.startswith(("v1","v2","author_ft","position","pooled")):bname=bb+"+alltree"
            if bname not in items or a not in items:continue
            ai=items[a];bi=items[bname];seeds=sorted(set(ai)&set(bi)) or sorted(ai)
            days=len(np.unique(day)); draws=np.random.default_rng(20261118).multinomial(days,np.full(days,1/days),2000)
            ds=[]; observed=[]
            for s in seeds:
                aa=ai[s];bbt=bi.get(s,bi.get(0))
                A=stats(np.einsum("nd,kdc->knc",draws,aa,optimize=True),rare);B=stats(np.einsum("nd,kdc->knc",draws,bbt,optimize=True),rare)
                ds.append(A["f1"]-B["f1"]);observed.append(stats(aa.sum(1),rare)["f1"]-stats(bbt.sum(1),rare)["f1"])
            ci=np.quantile(np.mean(ds,axis=0),[.025,.975])
            pairs.append(dict(team=a,reference=bname,seeds=len(seeds),diff=float(np.mean(observed)),lo=float(ci[0]),hi=float(ci[1]),seed_differences=observed))
    (folder/"paired.json").write_text(json.dumps(pairs,indent=2))
if __name__=="__main__":
    for p in sys.argv[1:] or ["quic","tls"]:run(p)
