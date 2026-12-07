"""Paired evaluation of two post-hoc recovery arms, reusing locked original predictions."""
import sys
from collections import defaultdict
from datetime import datetime,timezone
import fit_recovery as fit
import assess_compact as ref
from fit_recovery import HERE,COMPACT,c,torch,np,m,q
from sklearn.metrics import f1_score
BASE=("teacher","full_KD","rank72_direct","rank72_KD")
CAND=tuple(fit.ARMS)
PAIRS={"direct_gain":("direct_recovery","rank72_direct"),
       "trained_gain":("trained_recovery","rank72_KD"),
       "equal_compute":("direct_recovery","trained_recovery"),
       "direct_vs_main":("direct_recovery","rank72_KD"),
       "direct_vs_teacher":("direct_recovery","teacher"),
       "trained_vs_teacher":("trained_recovery","teacher")}


def run(pop):
    assert pop in ref.POPS
    m.setup()
    lock=HERE/"lock.json";freeze=q.sha(lock);r=q.read(lock)
    assert r["evaluation"]==q.sha(HERE/"eval_specs.json") and r["original"]==q.sha(COMPACT/"weights_lock.json")
    for f,d in q.read(HERE/"eval_specs.json")["files"].items():assert q.sha(HERE/f)==d,f
    seal=""
    if pop=="S_April":
        fp=COMPACT.parent/"review/final_family_lock.json";assert fp.is_file()
        assert q.read(fp)["files"][str(lock.relative_to(c.ROOT))]==freeze
        sys.path.insert(0,str(fp.parent));import populations
        seal=populations.binding()
    old=COMPACT/f"{pop}_verification.json";orig=q.read(old)
    assert orig["global_holdout_lock"]==seal and orig["weight_lock"]==r["original"]
    x,y,day,ids,w=ref.historical.s_data(pop);y=y.astype("i8");w=w.astype("f8")
    assert (m.rowhash(ids),m.rowhash(y),m.rowhash(w))==(orig["ids"],orig["y"],orig["w"])
    masks={"all":np.ones(len(y),bool)}
    if pop!="S_April":
        a=COMPACT.parent/"compact/audit";mfile=a/f"{pop}.npz"
        assert q.sha(mfile)==q.read(a/"ready.json")["populations"][pop]["mask_sha256"]
        with np.load(mfile) as z:
            np.testing.assert_array_equal(ids,z["id"]);np.testing.assert_array_equal(y,z["y"]);masks["common_clean"]=z["keep_union"]
    classes=q.read(m.SRC/"data.json")["classes"]
    stats=[];serv=[];ci=[];values=defaultdict(list);distributions=defaultdict(list)
    outdir=HERE/"predictions"/pop;outdir.mkdir(parents=True,exist_ok=True)
    checks=[];checks_bal=[];saved={}
    for seed in c.SEEDS:
        print("readout",pop,seed,flush=True)
        files=r["models"][str(seed)]
        for arm in CAND:
            p=HERE/f"s{seed}/{arm}.pt";assert q.sha(p)==files[arm]["sha256"] and q.sha(p.with_suffix(".json"))==files[arm]["receipt"]
        original=COMPACT/f"predictions/{pop}/s{seed}.npz"
        assert q.sha(original)==orig["outputs"][str(seed)]
        with np.load(original) as z:
            assert str(z["seal"])==seal and str(z["weights"])==r["original"]
            np.testing.assert_array_equal(ids,z["id"]);np.testing.assert_array_equal(y,z["y"])
            preds={k:z[k] for k in BASE}
        f=outdir/f"s{seed}.npz"
        if f.exists():
            with np.load(f) as z:
                assert str(z["seal"])==seal and str(z["weights"])==freeze and str(z["baseline"])==q.sha(original)
                np.testing.assert_array_equal(ids,z["id"]);np.testing.assert_array_equal(y,z["y"])
                preds.update({k:z[k] for k in CAND})
        else:
            for k in CAND:preds[k]=ref.pred(fit.release(seed,k),x)
            m.to_npz(f,id=ids,y=y,seal=seal,weights=freeze,baseline=q.sha(original),**{k:preds[k] for k in CAND})
        saved[str(seed)]=q.sha(f)
        for scope,inc in masks.items():
            yy,dd,ww=y[inc],day[inc],w[inc];nr=len(np.unique(dd))
            b=np.random.default_rng(18970+ref.POPS.index(pop)).multinomial(nr,np.full(nr,1/nr),size=2000).astype("f8")
            labels=np.arange(20);inv=1/np.bincount(yy,weights=ww,minlength=20)[yy]
            score={};samples={}
            for k,p in preds.items():
                pp=p[inc].astype("i8");counts=ref.daily(yy,pp,ww,dd);cm=counts.sum(0)
                raw=np.bincount(yy*20+pp,minlength=400).reshape(20,20)
                score[k]=ref.met(cm);samples[k]=ref.met((b@counts.reshape(nr,400)).reshape(-1,20,20))
                if k in CAND:
                    sk=f1_score(yy,pp,average="macro",labels=labels,sample_weight=ww)
                    su=f1_score(yy,pp,average="macro",labels=labels,sample_weight=ww*inv)
                    checks.append(abs(sk-score[k]["natural"]));checks_bal.append(abs(su-score[k]["uniform"]))
                    for j,s in enumerate(classes):
                        n=cm[j].sum();col=cm[:,j].sum();tp=cm[j,j]
                        serv.append(dict(population=pop,subset=scope,seed=seed,arm=k,service=s,raw_n=raw[j].sum(),
                                         raw_TP=raw[j,j],raw_FP=raw[:,j].sum()-raw[j,j],raw_FN=raw[j].sum()-raw[j,j],
                                         weight=n,tp=tp,fp=col-tp,fn=n-tp,precision=tp/max(col,1e-15),
                                         recall=tp/max(n,1e-15),f1=2*tp/max(n+col,1e-15)))
            for k,s in score.items():
                params=ref.PARAMS.get(k,391304);ratio=ref.PARAMS["teacher"]/params
                gn=score["teacher"]["natural"]-s["natural"];gu=score["teacher"]["uniform"]-s["uniform"]
                stats.append(dict(population=pop,subset=scope,seed=seed,arm=k,n=len(yy),weight=ww.sum(),dates=nr,
                                  parameters=params,ratio=ratio,**s,gap_natural=gn,gap_uniform=gu,
                                  natural_abs=int(ratio>=5 and abs(gn)<=.02),uniform_abs=int(ratio>=5 and abs(gu)<=.02),
                                  natural_one_sided=int(ratio>=5 and gn<=.02)))
            for met in score["teacher"]:
                series={name:samples[dst][met]-samples[src][met] for name,(dst,src) in PAIRS.items()}
                delta={name:score[dst][met]-score[src][met] for name,(dst,src) in PAIRS.items()}
                series["gain_interaction"]=series["direct_gain"]-series["trained_gain"]
                delta["gain_interaction"]=delta["direct_gain"]-delta["trained_gain"]
                for name,v in delta.items():
                    draws=series[name];lo,hi=np.quantile(draws,[.025,.975])
                    ci.append(dict(population=pop,subset=scope,seed=seed,contrast=name,metric=met,delta=v,ci_low=lo,ci_high=hi))
                    values[scope,name,met].append(v);distributions[scope,name,met].append(draws)
    for (scope,name,met),vals in values.items():
        draws=np.stack(distributions[scope,name,met]).mean(0);lo,hi=np.quantile(draws,[.025,.975])
        ci.append(dict(population=pop,subset=scope,seed="mean_of_five_shared_days",contrast=name,metric=met,
                       delta=np.mean(vals),ci_low=lo,ci_high=hi))
    assert max(checks+checks_bal)<1e-9,(max(checks),max(checks_bal))
    paths={}
    for name,rows in (("metrics",stats),("services",serv),("intervals",ci)):
        f=HERE/f"{pop}_{name}.csv";ref.table(f,rows);paths[name]=q.sha(f)
    q.dump(HERE/f"{pop}_verification.json",dict(utc=datetime.now(timezone.utc).isoformat(),population=pop,
           original=q.sha(old),lock=freeze,global_holdout_lock=seal,outputs=saved,report_files=paths,
           max_sklearn_diff_natural=max(checks),max_sklearn_diff_uniform=max(checks_bal),n_checks=len(checks)))
if __name__=="__main__":run(sys.argv[1])
