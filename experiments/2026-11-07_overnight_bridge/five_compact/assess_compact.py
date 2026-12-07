"""Confirm paired teacher and compressed student scores on locked populations."""
import argparse,csv,json
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
from compress import *
import assess_students as historical
te=historical.te
assert Path(te.__file__).resolve()==(paired.TD/'evaluate.py').resolve()
assert callable(te.get_data) and callable(te.MatrixModel)
POPS=("202504","202505","S_May","S_April")
BFORM=("teacher","full_CE","full_KD",*ARMS)
PARAMS={"teacher":sum(TEACHER_COMPONENTS.values()),"full_CE":443528,"full_KD":443528,
        **{k:STRUCTURES[k.split("_")[0]] for k in ARMS}}
PAIRS=(("rank72_KD","teacher"),("prefix2_KD","teacher"),("full_KD","teacher"),
       ("rank72_CE","teacher"),("prefix2_CE","teacher"),("rank72_direct","teacher"),
       ("rank72_KD","rank72_CE"),("prefix2_KD","prefix2_CE"),("full_KD","full_CE"),
       ("rank72_direct","full_KD"),("rank72_KD","rank72_direct"),("rank72_KD","full_KD"),
       ("prefix2_KD","full_KD"))

def table(path,rows):
    historical.csvout(path,rows)

def full_model(seed,field):
    src=PAIR/f"{KEY}_s{seed}/adapted_{field}.pt"
    assert q.sha(src)==q.read(src.with_suffix(".json"))['sha256']
    model=q.Prefix(20,3);model.load_state_dict(torch.load(src,weights_only=True,map_location="cpu"));return model.eval()

def pred(model,x):
    return q.infer(model.eval(),x,256).argmax(1).astype("u1")

def readouts(pop,seed,x,ids,y,freeze,sub):
    tag=f"{KEY}_s{seed}";folder=PAIR/tag
    path=HERE/"predictions"/pop/f"s{seed}.npz";path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path) as z:
            assert str(z["weights"])==freeze and str(z["seal"])==sub
            np.testing.assert_array_equal(ids,z["id"]);np.testing.assert_array_equal(y,z["y"])
            return {k:z[k] for k in BFORM}
    vals={}
    old=PAIR/"predictions"/pop/f"{tag}.npz"
    if old.exists() and (folder/"complete.json").exists():
        with np.load(old) as z:
            assert str(z["freeze"])==q.sha(folder/"complete.json")
            np.testing.assert_array_equal(z["id"],ids)
            vals={"teacher":z["dual_teacher"],"full_CE":z["adapted_CE"],"full_KD":z["adapted_KD"]}
    else:
        summary={"S_May":"MayS","S_April":"AprilS"}.get(pop,pop)
        cell=paired.cell_path(KEY,seed)
        prior=cell.parents[1]/"readout"/f"{summary}_{tag}.npz"
        if prior.exists() and prior.with_suffix(".json").exists():
            rec=q.read(prior.with_suffix(".json"))
            assert q.sha(prior)==rec["archive_sha256"]
            for k in ("single","global_raw_temporal"):
                assert rec["model_hashes"][k]==q.sha(cell/f"{k}.pt")
            with np.load(prior) as z:
                np.testing.assert_array_equal(z["id"],ids);np.testing.assert_array_equal(z["y"],y)
                vals["teacher"]=z["global_raw_temporal"]
        else:
            _,teacher=paired.teacher_parts(KEY,seed)
            vals["teacher"]=np.concatenate([teacher(x[i:i+2048])[1].argmax(1).astype("u1") for i in range(0,len(x),2048)])
        for c in ("CE","KD"):vals["full_"+c]=pred(full_model(seed,c),x)
    for k in ARMS:vals[k]=pred(release(seed,k),x)
    m.to_npz(path,weights=freeze,seal=sub,id=ids,y=y,**vals)
    return vals


def daily(y,p,w,day):
    days,di=np.unique(day,return_inverse=True)
    code=(di*20+y)*20+p
    return np.bincount(code,weights=w,minlength=len(days)*400).reshape(len(days),20,20)

def met(c):
    n=c.sum(-1);cols=c.sum(-2);valid=n>0
    tp=np.diagonal(c,axis1=-1,axis2=-2)
    norm=c/np.maximum(n[...,None],1e-15)
    return {"natural":(2*tp/np.maximum(cols+n,1e-15)).mean(-1),
            "uniform":(2*np.diagonal(norm,axis1=-1,axis2=-2)/np.maximum(norm.sum(-2)+valid,1e-15)).mean(-1),
            "accuracy":tp.sum(-1)/n.sum(-1)}

def run(pop):
    m.setup()
    plan=q.read(HERE/"evaluation_design.json")
    for name,digest in plan["files"].items():assert q.sha(HERE/name)==digest,name
    freeze=q.sha(HERE/"weights_lock.json");lock=q.read(HERE/"weights_lock.json")
    assert lock["design"]==q.sha(HERE/"design_lock.json")
    for s in SEEDS:assert check(s)==lock["runs"][str(s)]
    seal=""
    if pop=="S_April":
        path=HERE.parent/"review/final_family_lock.json"
        assert path.is_file() and q.read(path)["files"][str((HERE/"weights_lock.json").relative_to(ROOT))]==freeze
        sys.path.insert(0,str(HERE.parent/"review"));import populations
        seal=populations.binding()
    x,y,days,ids,w=historical.s_data(pop);y=y.astype("i8");w=w.astype("f8")
    canonical={"all":np.ones(len(y),bool)}
    if pop!="S_April":
        loc=HERE.parent/"compact/audit"
        ref=q.read(loc/"ready.json")["populations"][pop]
        a=loc/f"{pop}.npz";assert q.sha(a)==ref["mask_sha256"]
        with np.load(a) as z:
            np.testing.assert_array_equal(z["id"],ids);np.testing.assert_array_equal(z["y"],y)
            canonical["common_clean"]=z["keep_union"]
    labels=q.read(m.SRC/"data.json")["classes"]
    stats=[];serv=[];ci=[];group=defaultdict(list);vars=defaultdict(list)
    for seed in SEEDS:
        print("readout",pop,seed,flush=True)
        preds=readouts(pop,seed,x,ids,y,freeze,seal)
        for scope,inc in canonical.items():
            yy,dd,ww=y[inc],days[inc],w[inc];nr=len(np.unique(dd))
            b=np.random.default_rng(18970+POPS.index(pop)).multinomial(nr,np.full(nr,1/nr),size=2000).astype("f8")
            ss={};samples={}
            for k,prediction in preds.items():
                pp=prediction[inc].astype("i8");counts=daily(yy,pp,ww,dd);cm=counts.sum(0)
                raw=np.bincount(yy*20+pp,minlength=400).reshape(20,20)
                ss[k]=met(cm);samples[k]=met((b@counts.reshape(nr,400)).reshape(-1,20,20))
                support=cm.sum(1);output=cm.sum(0)
                for i,cls in enumerate(labels):
                    tp=cm[i,i]
                    serv.append(dict(population=pop,subset=scope,seed=seed,arm=k,service=cls,
                                     raw_n=raw[i].sum(),raw_TP=raw[i,i],raw_FP=raw[:,i].sum()-raw[i,i],raw_FN=raw[i].sum()-raw[i,i],
                                     weight=support[i],tp=tp,fp=output[i]-tp,fn=support[i]-tp,
                                     precision=tp/max(output[i],1e-15),recall=tp/max(support[i],1e-15),f1=2*tp/max(output[i]+support[i],1e-15)))
            for k,value in ss.items():
                dn=ss["teacher"]["natural"]-value["natural"];du=ss["teacher"]["uniform"]-value["uniform"]
                ratio=PARAMS["teacher"]/PARAMS[k]
                row=dict(population=pop,subset=scope,n=len(yy),weight=float(ww.sum()),dates=nr,seed=seed,arm=k,
                         active_parameters=PARAMS[k],parameter_ratio=ratio,**value,gap_natural=dn,gap_uniform=du,
                         natural_and_param_one_sided=int(dn<=.02 and ratio>=5),
                         gap_abs_and_param_natural=int(abs(dn)<=.02 and ratio>=5),
                         gap_abs_and_param_uniform=int(abs(du)<=.02 and ratio>=5))
                stats.append(row)
            for child,base in PAIRS:
                for k in ss[base]:
                    ds=samples[child][k]-samples[base][k];v=ss[child][k]-ss[base][k]
                    lo,hi=np.quantile(ds,[.025,.975])
                    ci.append(dict(population=pop,subset=scope,seed=str(seed),candidate=child,reference=base,metric=k,
                                   delta=v,ci_low=lo,ci_high=hi))
                    group[scope,child,base,k].append(ds);vars[scope,child,base,k].append(v)
    for (scope,child,base,k),bs in group.items():
        z=np.stack(bs).mean(0);lo,hi=np.quantile(z,[.025,.975])
        ci.append(dict(population=pop,subset=scope,seed="mean_of_five_shared_days",candidate=child,reference=base,
                       metric=k,delta=np.mean(vars[scope,child,base,k]),ci_low=lo,ci_high=hi))
    table(HERE/f"{pop}_metrics.csv",stats);table(HERE/f"{pop}_services.csv",serv);table(HERE/f"{pop}_intervals.csv",ci)
    q.dump(HERE/f"{pop}_verification.json",{"population":pop,"weight_lock":freeze,"global_holdout_lock":seal,
           "ids":m.rowhash(ids),"y":m.rowhash(y),"w":m.rowhash(w),"outputs":{str(s):q.sha(HERE/f"predictions/{pop}/s{s}.npz") for s in SEEDS},
           "scores":q.sha(HERE/f"{pop}_metrics.csv"),"created":datetime.now(timezone.utc).isoformat()})

if __name__=="__main__":run(sys.argv[1])
