"""Aggregate paired comparisons. A fixed class denominator is used in all months."""
import csv,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
OLD=H.parent/"2026-11-18_quic_tls_comparison"

def counts(y,pp,di,c,d):
    truth=np.bincount(di*c+y,minlength=d*c).reshape(d,c)
    pred=np.bincount(di*c+pp,minlength=d*c).reshape(d,c)
    tp=np.bincount(di*c+y,weights=pp==y,minlength=d*c).reshape(d,c)
    return np.stack([truth,pred,tp])
def f1(table):
    y,p,t=table
    return 2*t/np.maximum(1,y+p)
def run(p):
    with np.load(H/f"{p}_predictions.npz") as z:data=dict(z)
    y=data.pop("y");dates,di=np.unique(data.pop("day"),return_inverse=True);classes=json.loads((OLD/p/"classes.json").read_text());c=len(classes);d=len(dates)
    co=json.loads((H/f"{p}_cohort.json").read_text())
    assert np.bincount(y,minlength=c).tolist()==co["support"] and dates.tolist()==co["days"]
    rng=np.random.default_rng(37627);weights=rng.multinomial(d,np.full(d,1/d),size=2000)
    monthly={};metrics={};dist={};service={}
    for k,pred in data.items():
        tables=[counts(y,pp,di,c,d) for pp in pred]
        per=np.array([f1(t.sum(1)) for t in tables]);service[k]=per.mean(0)
        dist[k]=np.mean([f1(np.einsum("nd,kdc->knc",weights,t,optimize=True)).mean(-1) for t in tables],axis=0)
        monthly[k]={str(m):float(np.mean([f1(t[:,dates//100==m].sum(1)).mean() for t in tables])) for m in np.unique(dates//100)}
        metrics[k]=dict(f1=float(per.mean()),acc=float(np.mean(pred==y[None,:])),runs=tuple(per.mean(-1)))
    ref="v2_warm" if p=="quic" else "v1_warm"
    pairs=[("joint",ref),("joint","tree_all"),("joint_mix",f"{ref}_mix"),("joint_mix","position_mix"),("position","author_ft"),("position","tree_packet")]
    if p=="quic":pairs.append(("joint","tree_extended"))
    deltas=[]
    for a,b in pairs:
        dif=service[a]-service[b]
        lo,hi=np.quantile(dist[a]-dist[b],[.025,.975]);support=np.array(co["support"])>0
        delta=metrics[a]["f1"]-metrics[b]["f1"]
        assert abs(dif.mean()-delta)<1e-9
        deltas.append(dict(a=a,b=b,diff=float(delta),lo=float(lo),hi=float(hi),wins=int(sum((dif>1e-12)&support)),losses=int(sum((dif< -1e-12)&support)),ties=int(sum((abs(dif)<=1e-12)&support)),absent=int(sum(~support)),months_won=sum(monthly[a][m]>monthly[b][m] for m in monthly[a])))
    with (H/f"{p}_services.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["service","n",*service.keys()]);w.writerows([[s,n,*[v[i] for v in service.values()]] for i,(s,n) in enumerate(zip(classes,co["support"]))])
    (H/f"{p}_scores.json").write_text(json.dumps(dict(metrics=metrics,paired=deltas,months=monthly),indent=2))
if __name__=="__main__":
    for p in ("quic","tls"):run(p)
