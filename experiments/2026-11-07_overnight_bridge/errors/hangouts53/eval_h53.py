"""Same-flow/weighted metrics, operational and raw-base guard ablations."""
from expert import *
from choose import metrics,sumcm
from collections import defaultdict

def st(cm):
    row=cm.sum(-1);col=cm.sum(-2);diag=np.diagonal(cm,axis1=-2,axis2=-1);norm=cm/np.maximum(row[...,None],1e-15)
    return {"f1":(2*diag/np.maximum(row+col,1e-15)).mean(-1),
            "uniform":(2*np.diagonal(norm,axis1=-2,axis2=-1)/(1+norm.sum(-2))).mean(-1),
            "p":diag[...,H]/np.maximum(col[...,H],1e-15),"r":diag[...,H]/np.maximum(row[...,H],1e-15)}

def run():
    p.core.setup(1);lock=p.core.read(HERE/"selection.lock.json")
    for f,expect in lock["files"].items():assert sha(HERE/f)==expect
    dst=HERE/"confirmed";dst.mkdir(exist_ok=True)
    summary,origin,swaps,ci,services,verified=[],[],[],[],[],{}
    for pop in POPS:
        d=load(HERE/f"data/{pop}.npz");y=d["y"].astype("i8");w=d["weight"];days,di=np.unique(d["day"],return_inverse=True)
        boot=np.random.default_rng(48824+POPS.index(pop)).multinomial(len(days),np.repeat(1/len(days),len(days)),size=1500).astype("f8")
        for seed in SEEDS:
            shared=load(HERE/f"data/{pop}_{seed}.npz");np.testing.assert_array_equal(shared["id"],d["id"])
            for model in MODELS:
                q=shared[model];raw=q.argmax(1);choices=lock["models"][model]
                estimators={k:joblib.load(HERE/f"{k}_{seed}.joblib") for k in KINDS}
                feat={k:make_features(q,d["X"],estimators[k],k) for k in KINDS}
                actual={}
                for label,r in choices.items():
                    key=spec_key(r);kind=r["kind"]
                    if key not in actual:actual[key]=raw==H if kind=="raw" else alert(feat[kind],estimators[kind],r)
                orig=actual[spec_key({"kind":"raw"})]
                for strict in (True,False):
                    other=outside(q,model,strict);context="frequency_strict" if strict else "raw_argmax"
                    stored={};daily={}
                    for idx,(key,hflag) in enumerate(actual.items()):
                        pred=np.where(hflag,H,other)
                        packed=(di*53+y)*53+pred
                        C=np.bincount(packed,weights=w,minlength=len(days)*53**2).reshape(-1,53,53)
                        N=np.bincount(packed,minlength=len(days)*53**2).reshape(-1,53,53)
                        stored[key]=(pred.astype("u1"),C.sum(0),N.sum(0))
                        # Multiplying in chunks bounds memory when resampling 53x53 matrices.
                        bmet=defaultdict(list)
                        for b in np.array_split(boot,10):
                            bc=(b@C.reshape(len(days),-1)).reshape(-1,53,53)
                            for k,v in st(bc).items():bmet[k].append(v)
                        daily[key]=({k:np.concatenate(v) for k,v in bmet.items()},st(C.sum(0)))
                    rawkey=spec_key({"kind":"raw"})
                    bp,bc,bn=stored[rawkey];bday,bst=daily[rawkey]
                    for label,r in choices.items():
                        key=spec_key(r);pred,C,N=stored[key];bms,ms=daily[key]
                        met=metrics(C,N,True)
                        ctx=dict(population=pop,model=model,seed=seed,context=context,policy=label)
                        summary.append(dict(**ctx,**met))
                        for k in ms:
                            lo,hi=np.quantile(bms[k]-bday[k],[.025,.975])
                            ci.append(dict(**ctx,metric=k,value=ms[k],delta=ms[k]-bst[k],lo=lo,hi=hi))
                        h=pred==H
                        for source in range(53):
                            nn=N[source].sum();ss=C[source].sum();tn=C[source,source];predpos=C[:,source].sum()
                            origin.append(dict(**ctx,source=p.core.CLASSES[source],source_rows=int(nn),source_weight=ss,
                                               to_H_rows=int(N[source,H]),to_H_mass=C[source,H],
                                               rate_in_source=C[source,H]/max(ss,1e-15)))
                            services.append(dict(**ctx,service=p.core.CLASSES[source],n=int(nn),tp=int(N[source,source]),
                                fp=int(N[:,source].sum()-N[source,source]),mass=ss,precision=tn/max(predpos,1e-15),
                                recall=tn/max(ss,1e-15),f1=2*tn/max(predpos+ss,1e-15)))
                        for step,changed in (("kept",h&orig),("removed",~h&orig),("recovered",h&~orig)):
                            good=changed&(y==H);bad=changed&(y!=H)
                            swaps.append(dict(**ctx,step=step,raw_TP=int(good.sum()),raw_FP=int(bad.sum()),
                                              weighted_TP=w[good].sum(),weighted_FP=w[bad].sum()))
                    # Preserve predictions in original row order; report raw archive parity separately.
                    path=dst/f"{pop}_{model}_{seed}_{context}.npz"
                    save(path,id=d["id"],rules=np.array(list(stored)),**{f"p{i}":v[0] for i,v in enumerate(stored.values())})
                    verified[path.name]=sha(path)
                    with np.load(ALL/f"predictions/{pop}_{seed}.npz") as past:
                        name=model+("__strict" if strict else "")
                        np.testing.assert_array_equal(stored[rawkey][0],past[name])
                print("complete",pop,model,seed,flush=True)
    for name,rows in (("metrics",summary),("origins",origin),("changes",swaps),("intervals",ci),("services",services)):
        table(HERE/f"{name}.csv",rows)
    dump(HERE/"verification.json",{"selection":sha(HERE/"selection.lock.json"),"pred_sha":verified,
                                   "baseline_argmax_mismatch_vs_existing_all_months":0})
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
