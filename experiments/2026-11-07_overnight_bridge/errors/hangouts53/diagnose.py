"""Explain which validation restrictions bind and which traffic shapes overlap."""
from expert import *
from choose import sumcm,metrics
from collections import defaultdict
from sklearn.metrics import average_precision_score,roc_auc_score
import csv


def gates():
    group=defaultdict(dict)
    for r in csv.DictReader((HERE/"dev_trials.csv").open()):
        group[r["model"],r["name"]][r["tag"],int(r["seed"])]={k:float(v) for k,v in r.items() if k not in ("model","name","tag","seed") and v!=""}
    counts=[];near_misses=[];raw_key=spec_key({"kind":"raw"})
    for model in MODELS:
        baseline=group[model,raw_key]
        for kind in KINDS:
            names=[key for m,key in group if m==model and json.loads(key)["kind"]==kind]
            stages=defaultdict(int);front=defaultdict(list)
            for n in names:
                v=group[model,n]
                d={lab:{a:row[a]-baseline[lab][a] for a in row} for lab,row in v.items()}
                full=[x for (s,_),x in d.items() if s.startswith("val")]
                extra=[x for (s,_),x in d.items() if s.startswith("extra")]
                base_prec=all(x["p"]>=-1e-10 and x["fp"]<=1e-8 and x["raw_fp"]<=0 for x in full)
                av=[np.mean([x["p"] for (s,t),x in d.items() if t==seed and s.startswith("val")]) for seed in SEEDS]
                f=[np.mean([x["fp"] for (s,t),x in d.items() if t==seed and s.startswith("val")]) for seed in SEEDS]
                macro=all(min(x["uniform"],x["f1"])>=-.000500001 for x in full)
                fp3=all(sum(x[f"neg{c}"] for c in RIVALS)<=1e-8 for x in extra)
                steps=(True,all(x["raw_tp"]>=0 and x["r"]>=-1e-10 for x in full),base_prec,
                       min(av)>1e-10 and max(f)<-1e-8,macro,all(x["raw_tp"]>=0 and x["r"]>=-1e-10 for x in extra),fp3)
                if all(steps[:5]) and not all(steps):
                    for (part,seed),delta in d.items():
                        original=baseline[part,seed]
                        near_misses.append(dict(model=model,spec=n,split=part,seed=seed,
                            base_nH=int(original["raw_true"]),base_raw_TP=int(original["raw_tp"]),
                            delta_raw_TP=int(delta["raw_tp"]),delta_raw_FP=int(delta["raw_fp"]),
                            delta_p_pp=100*delta["p"],delta_r_pp=100*delta["r"],delta_weighted_FP=delta["fp"]))
                for idx in range(len(steps)):
                    stages[idx]+=int(all(steps[:idx+1]))
                for limit in (0.,.0025,.005,.01,.02):
                    if base_prec and min(av)>1e-10 and max(f)<-1e-8 and macro and fp3 and min(x["r"] for x in d.values())>=-limit-1e-10:
                        front[limit].append((min(av),max(f),n))
            for i,title in enumerate(("enumerated","official_recall","also_official_P_FP","also_both_seed_gain",
                    "also_global_budget","also_new_challenge_recall","also_new_three_source_FP")):
                counts.append(dict(model=model,kind=kind,stage=title,remaining=stages[i]))
            for limit in (0.,.0025,.005,.01,.02):
                counts.append(dict(model=model,kind=kind,stage=f"frontier_loss_at_most_{100*limit:g}pp",remaining=len(front[limit])))
    table(HERE/"constraint_counts.csv",counts)
    if near_misses:table(HERE/"development_near_miss.csv",near_misses)


def diagnose():
    p.core.setup(1);out=[];rank=[]
    for tag in ("val202409","val202411","extra202409","extra202411",*POPS):
        d=load(HERE/f"data/{tag}.npz")
        for seed in SEEDS:
            qd=load(HERE/f"data/{tag}_{seed}.npz")
            for model in MODELS:
                q=qd[model];raw,riv,margin=basics(q);y=d["y"];x=d["X"];w=d["weight"]
                route=margin>=-2.4
                groups={"H_true_alarm":(y==H)&(raw==H),"H_missed":(y==H)&(raw!=H)}
                for c in RIVALS:
                    groups[f"FP_{p.core.CLASSES[c]}"]=(y==c)&(raw==H)
                    groups[f"ordinary_{p.core.CLASSES[c]}"]=(y==c)&(raw==c)
                for group_name,mask in groups.items():
                    if not mask.any():continue
                    rows=x[mask].astype("f4");di=rows[:,1];sz=rows[:,2];ip=rows[:,0]
                    live=di!=0;small=(sz<=160)&live;large=(sz>=1200)&live
                    vals=dict(length=live.sum(1),suffix_n=live[:,10:].sum(1),prefix_small=small[:,:10].sum(1),
                              suffix_big=large[:,10:].sum(1),prefix_positive=(di[:,:10]>0).sum(1),
                              suffix_positive=(di[:,10:]>0).sum(1),prefix_ms=(ip[:,:10]*live[:,:10]).sum(1),
                              suffix_ms=(ip[:,10:]*live[:,10:]).sum(1),base_H_log_margin=margin[mask])
                    out.append(dict(tag=tag,model=model,seed=seed,group=group_name,n=int(mask.sum()),w=float(w[mask].sum()),
                                    suffix_empty_fraction=float(np.mean(vals["suffix_n"]==0)),
                                    **{k+qtag:float(np.quantile(v,quant)) for k,v in vals.items() for qtag,quant in (("_q25",.25),("_med",.5),("_q75",.75))}))
                # Evaluate discriminatory signal precisely among packets eligible for any H rule.
                iy=y[route];wt=w[route];xx=x[route];qt=q[route];gr=group(riv[route])-1
                signals={"base":margin[route]}
                for kind in KINDS:
                    est=joblib.load(HERE/f"{kind}_{seed}.joblib")
                    val=score_arrays(est,kind,xx);signals[kind]=val[np.arange(len(xx)),gr]
                for c in RIVALS:
                    only=(iy==H)|(iy==c);binary=iy[only]==H
                    if len(np.unique(binary))!=2:continue
                    for n,values in signals.items():
                        ap=average_precision_score(binary,values[only],sample_weight=wt[only])
                        auc=roc_auc_score(binary,values[only],sample_weight=wt[only])
                        rank.append(dict(tag=tag,model=model,seed=seed,rival=p.core.CLASSES[c],evidence=n,
                                         n=int(only.sum()),h_n=int(binary.sum()),ap=ap,auc=auc))
    table(HERE/"shape_overlap.csv",out);table(HERE/"routed_pair_rank.csv",rank)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        gates()
        if len(sys.argv)==1:diagnose()
