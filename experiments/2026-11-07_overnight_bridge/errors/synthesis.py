"""Paired capture-day resampling, teacher gaps, misassignment origin and mechanism audit."""
import json
from pathlib import Path
import csv
from assets import (CACHE,CLASSES,HERE,MODELS,SEEDS,TEST,setup,table,dump,sha)
from cohort import load,score
from models import N,TARGETS,np

NBOOT=2000
PRIMARY=("raw","prior","macro","protected","hard","hard_matched")
BOUNDED=("raw","macro","dual","protected","both","strict","old_q_fixed0","expanded_q_fixed0",
         "old_packet_fixed0","expanded_packet_fixed0","old_q_fixed0.25","expanded_q_fixed0.25",
         "old_packet_fixed0.25","expanded_packet_fixed0.25")
SERVICE_READ=("raw","macro","dual","protected","both","hard","hard_matched","strict")


def resolve(phase,model):
    basedir=HERE if phase=="primary" else HERE/"bounded"
    locked=json.loads((basedir/"selection.lock.json").read_text())["models"][model]
    choices=locked["recipes"] if phase=="primary" else {k:json.dumps(v,sort_keys=True,separators=(",",":")) for k,v in locked.items()}
    return basedir,choices


def metrics(c):
    r=c.sum(-1);p=c.sum(-2);d=np.diagonal(c,axis1=-2,axis2=-1)
    uf=c/np.maximum(r[...,None],1e-15)
    u=2*np.diagonal(uf,axis1=-2,axis2=-1)/np.maximum(1+uf.sum(-2),1e-15)
    out={"f1":np.mean(2*d/np.maximum(r+p,1e-15),-1),"balanced":u.mean(-1),
         "accuracy":d.sum(-1)/r.sum(-1)}
    for j in TARGETS:
        out[f"p{j}"]=d[...,j]/np.maximum(p[...,j],1e-15)
        out[f"r{j}"]=d[...,j]/np.maximum(r[...,j],1e-15)
    return out


def daily(phase,tag,model,seed,scope):
    base,choices=resolve(phase,model)
    z=np.load(base/f"confirmed/day_{tag}_{model}_{seed}_{scope}.npz")
    names=list(z["settings"]);return z,{k:names.index(v) for k,v in choices.items()}


def intervals(w,c):
    d=w@c.reshape(len(c),-1)
    return metrics(d.reshape(len(d),N,N))


def bootstrap():
    summary,gaps=[],[]
    for tag in TEST:
        for phase,read in (("primary",PRIMARY),("bounded",BOUNDED)):
            for scope in ("all","strict"):
                bs={}
                for model in MODELS:
                    for s in SEEDS:
                        z,which=daily(phase,tag,model,s,scope)
                        n=len(z["day"]);rng=np.random.default_rng(42070+TEST.index(tag))
                        w=rng.multinomial(n,np.repeat(1/n,n),size=NBOOT).astype("f8")
                        masks={}
                        for name in read:
                            i=which[name]
                            if i not in masks:
                                c=z[f"r{i}"];masks[i]=(metrics(c.sum(0)),intervals(w,c))
                            bs[model,s,name]=masks[i]
                        z.close()
                        for name in read:
                            a,dist=bs[model,s,name];base,bd=bs[model,s,"raw"]
                            row=dict(phase=phase,month=tag,scope=scope,model=model,seed=s,recipe=name)
                            for k in a:
                                lo,hi=np.percentile(dist[k]-bd[k],[2.5,97.5])
                                row.update({k:float(a[k]),f"d_{k}":float(a[k]-base[k]),f"lo_{k}":lo,f"hi_{k}":hi})
                            summary.append(row)
                for name in read:
                    for s in SEEDS:
                        t,bt=bs["teacher",s,name];u,bu=bs["prefix3",s,name]
                        rawt,brt=bs["teacher",s,"raw"];rawu,bru=bs["prefix3",s,"raw"]
                        for met in ("f1","balanced"):
                            gap=t[met]-u[met];oldgap=rawt[met]-rawu[met]
                            # Positive closing means student improvement exceeds teacher improvement.
                            close=oldgap-gap;dist=brt[met]-bru[met]-bt[met]+bu[met]
                            lo,hi=np.quantile(dist,[.025,.975])
                            gaps.append(dict(month=tag,scope=scope,phase=phase,recipe=name,seed=s,metric=met,
                                             teacher=t[met],student=u[met],raw_teacher=rawt[met],raw_student=rawu[met],
                                             gap_to_old_teacher=rawt[met]-u[met],gap=gap,raw_gap=oldgap,closing=close,
                                             lo_closing=lo,hi_closing=hi,abs_pp2=int(abs(gap)<=.02)))
    table(HERE/"paired_day_intervals.csv",summary);table(HERE/"paired_teacher_gaps.csv",gaps)


def errors():
    swaps,origins,signatures=[],[],[]
    for tag in TEST:
        rows=load(tag)
        y=rows["y"];w=rows["weight"]
        for phase in ("primary","bounded"):
            for model in MODELS:
                base,choices=resolve(phase,model)
                uniq=list(dict.fromkeys(choices.values()))
                labels=[k for k in SERVICE_READ if k in choices]
                for seed in SEEDS:
                    z=np.load(base/f"confirmed/{tag}_{model}_{seed}.npz")
                    np.testing.assert_array_equal(rows["id"],z["id"])
                    original=z[f"r{uniq.index(choices['raw'])}"]
                    hist={}
                    for label in labels:
                        idx=uniq.index(choices[label])
                        if idx not in hist:
                            new=z[f"r{idx}"];out=[];source=[]
                            for target in TARGETS:
                                truth=y==target
                                for kind,mask in (("kept", (new==target)&(original==target)),
                                                  ("added",(new==target)&(original!=target)),
                                                  ("vetoed",(new!=target)&(original==target))):
                                    out.append((CLASSES[target],kind,int((mask&truth).sum()),int((mask&~truth).sum()),
                                                float(w[mask&truth].sum()),float(w[mask&~truth].sum())))
                                for i,c in enumerate(CLASSES):
                                    rows_i=y==i;mistake=rows_i&(new==target)
                                    source.append((CLASSES[target],c,int(rows_i.sum()),int(mistake.sum()),
                                                   float(w[rows_i].sum()),float(w[mistake].sum()),
                                                   float(w[mistake].sum()/max(w[rows_i].sum(),1e-15))))
                            hist[idx]=out,source
                        swap,src=hist[idx]
                        ctx=dict(phase=phase,month=tag,model=model,seed=seed,recipe=label)
                        for t,kind,tp,fp,wtp,wfp in swap:
                            swaps.append(dict(**ctx,target=t,change=kind,rows_true=tp,rows_other=fp,
                                              weight_true=wtp,weight_other=wfp))
                        for t,service,n,fp,nw,weighted_fp,rate in src:
                            origins.append(dict(**ctx,target=t,source_service=service,source_n=n,
                                raw_to_target=fp,source_weight=nw,weighted_to_target=weighted_fp,
                                rate_within_source=rate))
                    if phase=="primary":
                        q=score(tag,seed,model,rows["id"])
                        for t in TARGETS:
                            for i in range(N):
                                for kind,mask in (("to_target",(y==i)&(original==t)),("elsewhere",(y==i)&(original!=t))):
                                    if not mask.any(): continue
                                    f=rows["features"][mask]
                                    vals=dict(n_packets=f[:,0],log_bytes=f[:,1],log_ms=f[:,2],
                                              direction_runs=f[:,35],fixed_score=q[mask,t],
                                              outside_score=np.delete(q[mask],t,axis=1).max(1))
                                    row=dict(month=tag,model=model,seed=seed,target=CLASSES[t],source=CLASSES[i],
                                             group=kind,n=len(f))
                                    for k,v in vals.items():
                                        a,b,c=np.quantile(v,[.25,.5,.75])
                                        row.update({k+"_25":a,k+"_50":b,k+"_75":c})
                                    # S sampling is uniform within each true-class stratum, so raw centiles apply within stratum.
                                    signatures.append(row)
                    z.close()
    table(HERE/"target_changes.csv",swaps);table(HERE/"target_origins.csv",origins);table(HERE/"packet_signatures.csv",signatures)


if __name__=="__main__":
    setup();bootstrap();errors()
