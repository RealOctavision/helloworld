"""Two-stage temporal gate settings for 2×2 capacity/data controls; no April/May IO."""
import json
from pathlib import Path
from datetime import datetime,timezone
from itertools import product
from fresh import BASE
from assets import (CACHE, CLASSES, DEV, HERE, MODELS, SEEDS, TARGETS, archive,
                    dump, setup, sha, table)
from cohort import load, score
from models import confusion, logq, metric, np
from residual import (FEATURES,GAMMA,GATE_PRIOR,MIX,SCOPES,TRADES,correction,fit,
                      full,gate_parts,gated)
import torch


def signature(r):
    return json.dumps(r,sort_keys=True,separators=(",",":"))


def harvest(model,seed):
    pieces=[load(t) for t in DEV]
    q=np.concatenate([score(t,seed,model,z["id"]) for t,z in zip(DEV,pieces)])
    data={k:np.concatenate([z[k] for z in pieces]) for k in ("id","features","y","day")}
    data["month"]=np.concatenate([np.full(len(z["id"]),int(t)) for t,z in zip(DEV,pieces)])
    data["q"]=q
    with np.load(CACHE/"dev_splits.npz") as s:
        np.testing.assert_array_equal(s["id"],data["id"])
        splits={t:{k:v[s[t]] for k,v in data.items()} for t in ("fit","threshold","select")}
    fitpieces=[splits["fit"]]
    for t,month in (("sept_fit",202409),("dec_fit",202412),("dec_dev",202412)):
        with np.load(BASE/f"{t}.npz") as z,np.load(BASE/f"{t}_{seed}.npz") as p:
            np.testing.assert_array_equal(z["id"],p["id"])
            cols={k:z[k] for k in ("id","features","y","day")}
            cols["q"]=p[model]
            cols["month"]=np.full(len(cols["y"]),month)
        if t!="dec_dev":
            fitpieces.append(cols)
        else:
            for name,mask in (("dec_guard",cols["day"]%100<=28),("dec_select",cols["day"]%100>=29)):
                splits[name]={k:v[mask] for k,v in cols.items()}
    splits["expanded"]={k:np.concatenate([p[k] for p in fitpieces]) for k in fitpieces[0]}
    # No April/May prior. This matches the primary prior estimate exactly.
    with np.load(CACHE/"202503.npz") as z:
        idx=np.isin(z["id"],splits["fit"]["id"])
        counts=np.bincount(z["y"][idx],minlength=20)
    pi=(counts+.5)/(counts+.5).sum()
    return splits,np.log(pi).astype("f4")


def eligible(rows,criterion):
    gain=[d["f1"] for d in rows]
    if min(gain)<-1e-10 or max(gain)<=1e-10:return False
    if criterion in ("dual","both","strict") and min(d["balanced"] for d in rows)<-1e-10:return False
    if criterion in ("protected","both","strict"):
        if min(d[f"{k}{j}"] for d in rows for k in ("p","r") for j in TARGETS)<-1e-10:return False
        if not any(min(d[f"p{j}"] for d in rows)>1e-10 for j in TARGETS):return False
    if criterion=="strict" and max(d[f"fp{j}"] for d in rows for j in TARGETS)>=0:return False
    return True


def selected(trials,keys,criterion):
    options=[]
    for n in keys:
        rows=trials[n]
        if eligible(rows,criterion):
            gains=[d["f1"] for d in rows]
            options.append((min(gains),np.mean(gains),-len(options),n))
    return max(options)[-1] if options else signature({"kind":"raw"})


def run():
    if (BASE/"selection.lock.json").exists(): raise RuntimeError("existing selection")
    setup()
    code={str(p.relative_to(HERE)):sha(p) for p in [BASE/x for x in ("choose.py","residual.py","fresh.py","PROTOCOL.md")]+[HERE/x for x in ("assets.py","models.py","cohort.py")]}
    stamp=BASE/"fit_design.json"
    if stamp.exists():
        assert json.loads(stamp.read_text())["sha256"]==code
    else:
        dump(stamp,{"sha256":code,"time":datetime.now(timezone.utc).isoformat()})
    modeldir=BASE/"checkpoints";modeldir.mkdir(exist_ok=True)
    lock={"code":code,"models":{},"files":{"data.json":sha(BASE/"data.json")},"fit_control":{}}
    all_rows,guard_rows=[],[]
    for model in MODELS:
        sessions={}
        trial={}
        base_metrics={}
        select_names=("dec_select","select")
        guard_names=("dec_guard","threshold")
        for seed in SEEDS:
            cv,lp=harvest(model,seed)
            lock.setdefault("log_prior",lp.tolist())
            for key in (*select_names,*guard_names):
                d=cv[key]
                base_metrics[seed,key]=metric(confusion(d["y"],d["q"].argmax(1)))
            sessions[seed]=(cv,lp)
        for scope,feat in product(SCOPES,FEATURES):
            print("fitting",model,scope,feat,flush=True)
            arrays={}
            for seed in SEEDS:
                cv,lp=sessions[seed]
                d=cv["fit" if scope=="old" else "expanded"]
                dest=modeldir/f"{model}_{seed}_{scope}_{feat}.pt"
                if not dest.exists():
                    state=fit(d["q"], d["features"],feat,d["y"],d["month"],seed)
                    tmp=dest.with_suffix(".tmp");torch.save(state,tmp);tmp.replace(dest)
                else:state=torch.load(dest,map_location="cpu",weights_only=True)
                lock["files"][str(dest.relative_to(BASE))]=sha(dest)
                lock["fit_control"][f"{model}/{seed}/{scope}/{feat}"]={"rows":len(d["id"]),"parameters":state["count"]}
                for key in (*guard_names,*select_names):
                    part=cv[key]
                    corr=correction(part["q"],part["features"],feat,state)
                    arrays[seed,key]=(logq(part["q"]),corr)
            def evaluate(r,keynames):
                records=[]
                for seed in SEEDS:
                    cv,lp=sessions[seed]
                    for key in keynames:
                        d=cv[key];b,corr=arrays[seed,key]
                        z=b+r["alpha"]*corr
                        if r["kind"]=="full":
                            p=full(z,lp,r["g"])
                        else:
                            p=gated(gate_parts(d["q"],z,lp,r["g"],r["tg"],r["outgap"]),r["veto"],r["rescue"])
                        m=metric(confusion(d["y"],p));base=base_metrics[seed,key]
                        records.append((seed,key,m,{k:m[k]-base[k] for k in base}))
                return records
            rankings=[]
            defaults={"scope":scope,"features":feat}
            full_r=[dict(kind="full",alpha=a,g=g,**defaults) for a,g in product(MIX,GAMMA)]
            for r in full_r:
                scores=evaluate(r,guard_names)
                d=[row[-1] for row in scores];gains=[z["f1"] for z in d]
                rankings.append((min(min(z["f1"],z["balanced"]) for z in d),np.mean(gains),-len(rankings),r))
                for s,k,v,_ in scores:
                    guard_rows.append(dict(model=model,seed=s,split=k,setting=signature(r),**v))
            first=max(rankings,key=lambda t:t[:3])[-1]
            gate_r=[dict(kind="gate",alpha=first["alpha"],g=first["g"],tg=t,outgap=gap,veto=v,rescue=h,**defaults)
                    for t,gap,(v,h) in product(GATE_PRIOR,(0.,1.),TRADES)]
            for r in full_r+gate_r:
                key=signature(r);scores=evaluate(r,select_names);trial[key]=[t[-1] for t in scores]
                for s,k,v,_ in scores:
                    all_rows.append(dict(model=model,seed=s,split=k,setting=key,**v))
        baseline={"kind":"raw"}
        for (s,split),d in base_metrics.items():
            row=dict(model=model,seed=s,split=split,setting=signature(baseline),**d)
            (all_rows if split in select_names else guard_rows).append(row)
        choices={"raw":baseline}
        for criterion in ("macro","dual","protected","both","strict"):
            choices[criterion]=json.loads(selected(trial,trial.keys(),criterion))
        for scope,feat in product(SCOPES,FEATURES):
            fulls=[k for k in trial if json.loads(k)["scope"]==scope and json.loads(k)["features"]==feat]
            for crit in ("macro","dual","protected"):
                choices[f"{scope}_{feat}_{crit}"]=json.loads(selected(trial,fulls,crit))
            for g in (0.,.25):
                choices[f"{scope}_{feat}_fixed{g:g}"]=dict(kind="full",alpha=1.,g=g,scope=scope,features=feat)
        lock["models"][model]=choices
        print("selected",model,{k:choices[k] for k in ("macro","dual","protected","both","strict")},flush=True)
        del sessions,cv
    table(BASE/"march_dec_all.csv",all_rows);table(BASE/"earlier_guard.csv",guard_rows)
    for p in ("march_dec_all.csv","earlier_guard.csv","ever_seen.npz"):
        lock["files"][p]=sha(BASE/p)
    for tag in ("sept_fit","dec_fit","dec_dev"):
        for s in SEEDS:
            p=f"{tag}_{s}.npz";lock["files"][p]=sha(BASE/p)
    lock["created"]=datetime.now(timezone.utc).isoformat()
    dump(BASE/"selection.lock.json",lock)


if __name__=="__main__":
    run()
