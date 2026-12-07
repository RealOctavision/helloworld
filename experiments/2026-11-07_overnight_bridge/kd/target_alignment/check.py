"""Score the fixed shuffled-response control and its true KD and CE references."""
import sys
from pathlib import Path
AREA=Path(__file__).resolve().parent;KD=AREA.parent
sys.path.insert(0,str(KD))
from setup_kd import BASE, HIST, SEEDS, atomic_npz, np, rc, setup, timestamp, torch
from frozen_kd import empty_prefix
from lock_dev import load_model
from fixed_assessment import cohort_data, fmetrics, save_csv, summarize

POPS=("dev_202407","dev_202411","dev_202503","202504_reference","202505_reference","S_May")
ARMS=("true_KD","shuffled_KD","CE")
PAIRS=(("true_KD","shuffled_KD"),("shuffled_KD","CE"),("true_KD","CE"))


def get_data(pop):
    if pop.startswith("dev_"):
        m=pop.split("_")[1];file=BASE/f"val_{m}.npz"
        assert rc.sha(file)==rc.read(HIST/"data_manifest.json")["files"][f"mixed20/{file.name}"]
        with np.load(file) as d:x,y,ids,days=[d[k] for k in ("X","y","id","day")]
        return x,y,ids,days,np.bincount(y,minlength=20)
    if pop not in POPS[3:]:raise ValueError(pop)
    return cohort_data(pop)


def main():
    lock=rc.read(AREA/"lock.json")
    assert lock["source_lock"]==rc.sha(KD/"lock.json")
    initial=rc.read(KD/"lock.json")["dev"]
    original=rc.read(KD/"results/receipt.json")
    classes=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    result=AREA/"results";result.mkdir(exist_ok=True)
    affected=[];rows=[];classes_rows=[];intervals=[];hashes={}
    for pop in POPS:
        x,y,ids,days,prior=get_data(pop)
        nd=len(np.unique(days));rng=np.random.default_rng(20261107)
        draws=rng.multinomial(nd,np.ones(nd)/nd,2000)
        boot_effect={};point_effect={}
        for source in SEEDS:
            rec=lock["sources"][str(source)]
            path=AREA/f"checkpoints/KD_s{source}.pt"
            assert rc.sha(path)==rec["new_checkpoint_sha256"]
            shuffled=empty_prefix();shuffled.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            p={"shuffled_KD":rc.infer(shuffled.eval(),x).argmax(1)}
            if pop.startswith("dev_"):
                for role,m in (("true_KD","KD"),("CE","CE")):
                    assert rc.sha(KD/f"ckpt/{m}_s{source}.pt")==rec["old_checkpoint_sha256"][m]
                    p[role]=rc.infer(load_model(m,source),x).argmax(1)
                    score=rc.metric(y,p[role],20)
                    for k in ("natural","uniform","accuracy"):
                        np.testing.assert_allclose(score[k],initial[str(source)][m][pop.split("_")[1]][k],atol=1e-12)
            else:
                ref=KD/f"results/{pop}_s{source}.npz"
                assert rc.sha(ref)==original["predictions_sha256"][ref.name]
                with np.load(ref) as z:
                    np.testing.assert_array_equal(z["id"],ids);np.testing.assert_array_equal(z["y"],y)
                    np.testing.assert_array_equal(z["day"],days);np.testing.assert_array_equal(z["prior"],prior)
                    p["true_KD"]=z["KD"];p["CE"]=z["CE"]
            bank=result/f"{pop}_s{source}.npz"
            atomic_npz(bank,id=ids,y=y.astype("u1"),day=days,prior=prior,**{k:v.astype("u1") for k,v in p.items()})
            hashes[bank.name]=rc.sha(bank)
            scores={};boot={}
            for arm in ARMS:
                s,cm,by_day,w=summarize(y,p[arm],prior,days)
                scores[arm]=s
                rows.append(dict(population=pop,seed=source,arm=arm,n=len(y),**s))
                cnt=cm.sum(1);nat=fmetrics(cm*w[:,None]);uf=fmetrics(cm/np.maximum(cnt,1)[:,None])
                for i,name in enumerate(classes):
                    classes_rows.append(dict(population=pop,seed=source,arm=arm,service=name,support=int(cnt[i]),
                                       natural_f1=100*nat["f1"][i],uniform_f1=100*uf["f1"][i],precision=100*nat["precision"][i],recall=100*nat["recall"][i]))
                sampled=[]
                for block in np.array_split(draws,8):
                    b=np.einsum("br,rij->bij",block,by_day,optimize=True)*w[None,:,None]
                    sampled.append(100*fmetrics(b)["f1"].mean(1))
                boot[arm]=np.concatenate(sampled)
            for a,b in PAIRS:
                name=f"{a}-{b}"
                dif={m+"_pp":scores[a][m]-scores[b][m] for m in ("natural","uniform","accuracy")}
                df=boot[a]-boot[b]
                lo,hi=np.percentile(df,[2.5,97.5])
                affected.append(dict(population=pop,seed=source,comparison=name,**dif,
                     paired_day_low=lo,paired_day_high=hi,days=nd,disagree=int((p[a]!=p[b]).sum()),
                     a_correct_b_wrong=int(((p[a]==y)&(p[b]!=y)).sum()),b_correct_a_wrong=int(((p[b]==y)&(p[a]!=y)).sum())))
                boot_effect.setdefault(name,[]).append(df)
                point_effect.setdefault(name,[]).append(dif)
            print(pop,source,{k:round(v["natural"],4) for k,v in scores.items()},flush=True)
        for name,values in boot_effect.items():
            lo,hi=np.percentile(np.mean(values,axis=0),[2.5,97.5])
            intervals.append(dict(population=pop,comparison=name,
                 **{k:np.mean([v[k] for v in point_effect[name]]) for k in point_effect[name][0]},
                 paired_day_low=lo,paired_day_high=hi,days=nd,seeds=2))
    for name,data in (("scores",rows),("services",classes_rows),("paired",affected),("day_sensitivity",intervals)):
        save_csv(result/f"{name}.csv",data)
    rc.dump(AREA/"receipt.json",dict(completed=timestamp(),lock_sha256=rc.sha(AREA/"lock.json"),
        code_sha256=rc.sha(Path(__file__)),prediction_sha256=hashes,
        rows=len(rows),tables_sha256={p.name:rc.sha(p) for p in sorted(result.glob("*.csv"))},
        populations=POPS,external="No S April or external data read for this diagnostic."))


if __name__=="__main__":
    setup();main()
