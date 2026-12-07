"""Conditionally revert one parameter group from the locked KD student to its parent."""
import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from setup_kd import BASE, HIST, OUT, SEEDS, atomic_npz, np, rc, setup, timestamp, torch, weights_hash
from lock_dev import load_model
from fixed_assessment import cohort_data, fmetrics, save_csv, summarize

AREA=Path(__file__).resolve().parent
GROUPS=("stem","block1","block2","block3","readout")
POPS=("dev_202407","dev_202411","dev_202503","202504_reference","202505_reference","S_May")


def group(name):
    if name.startswith("encoder.cnn_ppi."):
        return "block"+str(int(name.split(".")[2])+1)
    if name.startswith("encoder."):
        return "stem"
    if name.startswith("readout."):
        return "readout"
    raise ValueError(name)


def split_states(source):
    kd=load_model("KD",source).eval();parent=rc.student("mixed20",source,"prefix3").eval()
    base=kd.state_dict();original=parent.state_dict()
    names=set(dict(kd.named_parameters()))
    assert names==set(dict(parent.named_parameters())) and original.keys()==base.keys()
    assert sum(base[k].numel() for k in names)==443528
    assert set(group(k) for k in base)==set(GROUPS)
    unique={};aliases={};changes={}
    def add(arm,model,keys):
        h=weights_hash(model)
        st=model.state_dict()
        unique.setdefault(h,model.eval())
        aliases[arm]=h
        changes[arm]=dict(tensors=keys,parameter_scalars=sum(st[k].numel() for k in keys if k in names),
                          buffer_scalars=sum(st[k].numel() for k in keys if k not in names),
                          actually_changed=sum(int((st[k]!=base[k]).sum()) for k in keys))
    add("KD",kd,[]);add("parent",parent,list(original))
    for scope in (*GROUPS,"all"):
        group_keys=[k for k in base if scope=="all" or group(k)==scope]
        for policy in ("parameters","state"):
            keys=[k for k in group_keys if policy=="state" or k in names]
            state={**base,**{k:original[k] for k in keys}}
            model=copy.deepcopy(kd)
            model.load_state_dict(state)
            add(f"{scope}_{policy}",model,keys)
    assert aliases["all_state"]==aliases["parent"]
    assert sum(changes[s+"_parameters"]["parameter_scalars"] for s in GROUPS)==443528
    return unique,aliases,changes


def population(pop):
    if not pop.startswith("dev_"):
        return cohort_data(pop)
    month=pop.split("_")[1]
    path=BASE/f"val_{month}.npz"
    assert rc.sha(path)==rc.read(HIST/"data_manifest.json")["files"][f"mixed20/{path.name}"]
    with np.load(path) as z:
        x,y,ids,day=[z[k] for k in ("X","y","id","day")]
    return x,y,ids,day,np.bincount(y,minlength=20)


def main():
    assert rc.sha(AREA/"PROTOCOL.md")=="b086cb9ebb1e322f4f2b11c2c409838e4dfdf080cf06599231ad65614fb0a419"
    # Confirmation for the deployment study must already be complete.
    assert rc.read(OUT/"crossed/results/receipt.json")["lock_sha256"]==rc.sha(OUT/"crossed/lock.json")
    models={};records={}
    for source in SEEDS:
        unique,aliases,changes=split_states(source)
        models[source]=unique,aliases
        records[source]=dict(aliases=aliases,changed=changes)
    rc.dump(AREA/"states.json",dict(locked=timestamp(),protocol_sha256=rc.sha(AREA/"PROTOCOL.md"),
            code_sha256=rc.sha(Path(__file__)),crossed_lock_sha256=rc.sha(OUT/"crossed/lock.json"),sources=records))
    classes=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    rows=[];services=[];intervals=[];interactions=[];pred_hashes={}
    for pop in POPS:
        x,y,ids,days,prior=population(pop)
        drawscount=len(np.unique(days))
        draws=np.random.default_rng(20261107).multinomial(drawscount,np.ones(drawscount)/drawscount,2000)
        sampled={};points={}
        for source in SEEDS:
            unique,aliases=models[source]
            pmap={h:rc.infer(m,x).argmax(1).astype("u1") for h,m in unique.items()}
            if pop.startswith("dev_"):
                orig=rc.read(OUT/"lock.json")["dev"][str(source)]["KD"][pop.split("_")[1]]["natural"]
                now=rc.metric(y,pmap[aliases["KD"]],20)["natural"]
                np.testing.assert_allclose(now,orig,atol=1e-10)
            else:
                with np.load(OUT/f"results/{pop}_s{source}.npz") as z:
                    np.testing.assert_array_equal(z["id"],ids);np.testing.assert_array_equal(z["KD"],pmap[aliases["KD"]])
            computed={}; samps={}
            bpred=pmap[aliases["KD"]]
            for h,p in pmap.items():
                s,cm,by_day,w=summarize(y,p,prior,days)
                cnt=cm.sum(1)
                nat=fmetrics(cm*w[:,None]);uf=fmetrics(cm/np.maximum(cnt,1)[:,None])
                dif=[]
                for block in np.array_split(draws,8):
                    b=np.einsum("br,rij->bij",block,by_day,optimize=True)*w[None,:,None]
                    dif.append(100*fmetrics(b)["f1"].mean(1))
                samps[h]=np.concatenate(dif)
                computed[h]=(s,nat,uf,cnt,dict(disagree=int((bpred!=p).sum()),KD_correct_restored_wrong=int(((bpred==y)&(p!=y)).sum()),
                               restored_correct_KD_wrong=int(((p==y)&(bpred!=y)).sum())))
            origin=computed[aliases["KD"]][0]
            for arm,h in aliases.items():
                s,nat,uf,cnt,err=computed[h]
                rows.append(dict(population=pop,source=source,intervention=arm,model_state_sha256=h,n=len(y),**s,
                                 **{m+"_minus_KD_pp":s[m]-origin[m] for m in ("natural","uniform","accuracy")},**err))
                sampled.setdefault(arm,[]).append(samps[h]-samps[aliases["KD"]])
                points.setdefault(arm,[]).append(s["natural"]-origin["natural"])
                for i,name in enumerate(classes):
                    services.append(dict(population=pop,source=source,intervention=arm,service=name,support=int(cnt[i]),
                                         natural_f1=100*nat["f1"][i],uniform_f1=100*uf["f1"][i],precision=100*nat["precision"][i],recall=100*nat["recall"][i]))
            for metric in ("natural","uniform","accuracy"):
                single=sum(computed[aliases[s+"_state"]][0][metric]-origin[metric] for s in GROUPS)
                whole=computed[aliases["all_state"]][0][metric]-origin[metric]
                interactions.append(dict(population=pop,source=source,metric=metric,sum_individual_pp=single,
                                         full_rollback_pp=whole,full_minus_sum_pp=whole-single))
            pfile=AREA/f"{pop}_s{source}.npz"
            atomic_npz(pfile,id=ids,y=y.astype("u1"),day=days,prior=prior,**pmap)
            pred_hashes[pfile.name]=rc.sha(pfile)
            print(pop,source,len(unique),"unique frozen states",flush=True)
        for arm,by_seed in sampled.items():
            lo,hi=np.percentile(np.mean(by_seed,axis=0),[2.5,97.5])
            intervals.append(dict(population=pop,intervention=arm,mean_natural_minus_KD_pp=np.mean(points[arm]),
                                  paired_day_low=lo,paired_day_high=hi,days=drawscount))
    for fname,data in (("scores",rows),("services",services),("day_sensitivity",intervals),("nonadditivity",interactions)):
        save_csv(AREA/f"{fname}.csv",data)
    rc.dump(AREA/"receipt.json",dict(completed=timestamp(),states_sha256=rc.sha(AREA/"states.json"),raw_predictions=pred_hashes,
            tables_sha256={p.name:rc.sha(p) for p in sorted(AREA.glob("*.csv"))},interpretation="Local functional intervention in a jointly trained model."))


if __name__=="__main__":
    setup()
    main()
