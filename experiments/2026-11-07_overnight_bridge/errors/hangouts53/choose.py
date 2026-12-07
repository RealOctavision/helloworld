"""Freeze independent September/November choices before repeated XS and S evaluation."""
from expert import *
from datetime import datetime,timezone
from collections import defaultdict


def sumcm(y,pred,weight=None):
    return np.bincount(y.astype("i8")*53+pred,weights=weight,minlength=53**2).reshape(53,53)


def metrics(cm,ncm,full):
    mass=cm.sum(1);diag=cm.diagonal();pp=cm.sum(0)
    tp=diag[H];fp=pp[H]-tp;n=mass[H];nt=ncm[H,H];nf=ncm[:,H].sum()-nt
    m=dict(p=tp/max(tp+fp,1e-12),r=tp/max(n,1e-12),fp=float(fp),tp=float(tp),
           raw_fp=int(nf),raw_tp=int(nt),raw_true=int(ncm[H].sum()),mass=float(mass.sum()),n=int(ncm.sum()))
    for c in RIVALS:
        m[f"neg{c}"]=float(cm[c,H]);m[f"nneg{c}"]=int(ncm[c,H])
    if full:
        norm=cm/np.maximum(mass[:,None],1e-15)
        m.update(f1=float(np.mean(2*diag/np.maximum(mass+pp,1e-15))),
                 uniform=float(np.mean(2*norm.diagonal()/(norm.sum(0)+1))),
                 accuracy=float(diag.sum()/mass.sum()))
    return m


def baseline(d,q,model,strict):
    raw=q.argmax(1);r=outside(q,model,strict)
    pred=np.where(raw==H,H,r)
    return r,pred,sumcm(d["y"],pred,d["weight"]),sumcm(d["y"],pred)


def metric_edit(d,base,alerts,full):
    out,old,cm,ncm=base;swap=alerts!=(old==H);a=np.where(alerts[swap],H,out[swap]);y=d["y"][swap];w=d["weight"][swap]
    forder=cm+sumcm(y,a,w)-sumcm(y,old[swap],w)
    nmat=ncm+sumcm(y,a)-sumcm(y,old[swap])
    return metrics(forder,nmat,full)


def pick(result,keys,strong):
    passing=[]
    for key in keys:
        rows=result[key]
        deficits=[d for tag,s,d in rows if tag.startswith("val")]
        chall=[d for tag,s,d in rows if tag.startswith("extra")]
        if any(d["raw_tp"]<0 or d["r"]< -1e-10 for _,_,d in rows):continue
        if any(d["p"]< -1e-10 or d["fp"]>1e-8 or d["raw_fp"]>0 for d in deficits):continue
        if any(sum(d[f"neg{c}"] for c in RIVALS)>1e-8 for d in chall):continue
        tolerance=1e-9 if strong else .000500001
        if any(min(d["f1"],d["uniform"])< -tolerance for d in deficits):continue
        if strong and any(d[f"neg{c}"]>1e-8 or d[f"nneg{c}"]>0 for _,_,d in rows for c in RIVALS):continue
        diffs=[sum(d["p"] for tag,seed,d in rows if tag.startswith("val") and seed==s)/2 for s in SEEDS]
        fps=[sum(d["fp"] for tag,seed,d in rows if tag.startswith("val") and seed==s)/2 for s in SEEDS]
        if min(diffs)<=1e-10 or max(fps)>=-1e-8:continue
        passing.append((min(d["p"] for d in deficits),min(diffs),-np.mean(fps),-len(passing),key))
    return max(passing)[-1] if passing else spec_key({"kind":"raw"})


def choose():
    p.core.setup(1)
    if (HERE/"selection.lock.json").exists():raise RuntimeError("already locked")
    training=p.core.read(HERE/"training_lock.json")
    for f,h in training["files"].items():assert sha(HERE/f)==h
    lock={"design":sha(HERE/"training_lock.json"),"created":None,"files":{},"models":{}}
    for s in SEEDS:
        for kind in KINDS:
            path=HERE/f"{kind}_{s}.joblib";lock["files"][path.name]=sha(path)
    for f in ("choose.py","PROTOCOL.md","expert.py","hcore.py","prepare.py"):
        lock["files"][f]=sha(HERE/f)
    rows=[]
    rlist=list(rules())
    for m in MODELS:
        changes=defaultdict(list)
        for seed in SEEDS:
            learners={k:joblib.load(HERE/f"{k}_{seed}.joblib") for k in KINDS}
            for tag in ("val202409","val202411","extra202409","extra202411"):
                d=load(HERE/f"data/{tag}.npz")
                pth=HERE/f"data/{tag}_{seed}.npz";lock["files"][str(pth.relative_to(HERE))]=sha(pth)
                sig=load(pth);np.testing.assert_array_equal(sig["id"],d["id"]);q=sig[m]
                full=tag.startswith("val");b=baseline(d,q,m,True);baseval=metrics(b[2],b[3],full)
                rawkey=spec_key({"kind":"raw"})
                # Output consistent metric columns for challenge groups without full 53 service support.
                rowfields=dict(f1="",uniform="",accuracy="")
                rows.append(dict(model=m,seed=seed,tag=tag,name=rawkey,**(baseval|rowfields if not full else baseval)))
                feat={k:make_features(q,d["X"],learners[k],k) for k in KINDS}
                for r in rlist:
                    kind=r["kind"];flags=alert(feat[kind],learners[kind],r);current=metric_edit(d,b,flags,full)
                    deltas={k:current[k]-baseval[k] for k in baseval}
                    key=spec_key(r);changes[key].append((tag,seed,deltas))
                    rows.append(dict(model=m,seed=seed,tag=tag,name=key,**(current|rowfields if not full else current)))
                print("validation evaluated",m,seed,tag,flush=True)
        choices={"raw":dict(kind="raw")}
        for k,strong in (("guard",False),("strict",True)):
            choices[k]=json.loads(pick(changes,list(changes),strong))
        for kind in KINDS:
            choices[kind+"_guard"]=json.loads(pick(changes,[n for n in changes if json.loads(n)["kind"]==kind],False))
            choices[kind+"_fixed"]=dict(kind=kind,veto=.03,rescue=.85,gap=1.2,protect=1.5,rivals_only=True)
        lock["models"][m]=choices
    table(HERE/"dev_trials.csv",rows);lock["files"]["dev_trials.csv"]=sha(HERE/"dev_trials.csv")
    lock["created"]=datetime.now(timezone.utc).isoformat()
    dump(HERE/"selection.lock.json",lock);print("LOCK",lock["models"],flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):choose()
