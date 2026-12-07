"""Score the frozen comparison on the exact historical confirmation rows."""
import csv
import sys
from pathlib import Path

from setup_kd import BASE, HIST, MODES, OUT, ROOT, SEEDS, atomic_npz, np, rc, setup, timestamp
from lock_dev import load_model

EVAL = ROOT/"experiments/2026-11-06_mixed20_paired_final/evaluation"
sys.path.insert(0,str(EVAL))
from readout import full_meta

POPS=("202409_strict","202412_raw","202504_reference","202505_reference","S_May")
ARMS=(*MODES,"archive","teacher")


def save_csv(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def fmetrics(cm):
    row=cm.sum(axis=-1)
    col=cm.sum(axis=-2)
    diag=np.diagonal(cm,axis1=-2,axis2=-1)
    div=lambda a,b: np.divide(a,b,out=np.zeros_like(a,dtype=np.float64),where=b>0)
    f=div(2*diag,row+col)
    return {"f1":f,"recall":div(diag,row),"precision":div(diag,col),
            "accuracy":div(diag.sum(axis=-1),row.sum(axis=-1))}


def summarize(y,p,pop,days):
    _,d=np.unique(days,return_inverse=True)
    n=len(np.unique(days))
    by_day=np.bincount((d*20+y)*20+p,minlength=n*400).reshape(n,20,20)
    cm=by_day.sum(0)
    support=cm.sum(1)
    weights=np.divide(pop,support,out=np.zeros(20,dtype=float),where=support>0)
    ncm=cm*weights[:,None]
    ucm=np.divide(cm,support[:,None],out=np.zeros_like(cm,dtype=float),where=support[:,None]>0)
    fs=fmetrics(ncm); uf=fmetrics(ucm)
    result=dict(natural=100*fs["f1"].mean(),uniform=100*uf["f1"].mean(),
                accuracy=100*fs["accuracy"],support_classes=int((support>0).sum()))
    return result,cm,by_day,weights


def cohort_data(popname):
    if popname=="S_May":
        folder=ROOT/"experiments/2026-11-06_mixed20_paired_final/review/replication"
        path=folder/"S_May.npz"
        manifest=rc.read(folder/"manifest.json")
        assert rc.sha(path)==manifest["data_hashes"]["S_May"]
        with np.load(path) as data:
            x,y,ids,days,w=[data[k] for k in ("X","y","id","day","weight")]
        prior=np.bincount(y,weights=w,minlength=20)
        np.testing.assert_allclose(w,(prior/np.bincount(y,minlength=20))[y],rtol=1e-6)
        return x,y,ids,days,prior
    m,kind=popname.split("_")
    source=rc.read(BASE/"confirmation_lock.json")["sources"][popname]
    xfile=ROOT/source["path"]
    assert rc.sha(xfile)==source["sha256"]
    with np.load(xfile) as data:
        x,y,ids=(data[k] for k in ("X","y","id"))
        prior=data["population_counts"] if "population_counts" in data else np.bincount(y,minlength=20)
        if kind=="reference":
            full=full_meta(m)
            np.testing.assert_array_equal(full["id"][full["common"]],ids)
            np.testing.assert_array_equal(full["y"][full["common"]],y)
            days=full["day"][full["common"]]
        else:
            days=data["day"]
    return x,y,ids,days,prior


def evaluate():
    full_lock=rc.read(OUT/"crossed/lock.json")
    representation_lock=rc.read(OUT/"representations/lock.json")
    assert representation_lock["base_lock_sha256"]==rc.sha(OUT/"lock.json")
    assert full_lock["base_lock_sha256"]==rc.sha(OUT/"lock.json")
    lock=rc.read(OUT/"lock.json")
    assert lock["protocol_sha256"]==rc.sha(OUT/"PROTOCOL.md")
    assert lock["source_confirmation_lock_sha256"]==rc.sha(BASE/"confirmation_lock.json")
    source=rc.read(BASE/"confirmation_lock.json")["sources"]
    classes=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    all_rows=[];svc_rows=[];paired_rows=[];between_rows=[];hashes={};confusions={}
    for popname in POPS:
        outdir=OUT/"results"
        outdir.mkdir(parents=True,exist_ok=True)
        x,y,ids,days,prior=cohort_data(popname)
        cm_days={}
        wgt=None
        for seed in SEEDS:
            if popname=="S_May":
                teacher=rc.Teacher("mixed20",seed)
                archive=load_model("archive",seed)
                pred={"teacher":teacher.predict(x),"archive":rc.infer(archive,x).argmax(1)}
                note=None
            else:
                afile=BASE/f"confirmation/{popname}_{seed}.npz"
                note=rc.read(afile.with_suffix(".json"))
                assert note["source_sha256"]==source[popname]["sha256"]
                assert rc.sha(afile)==note["prediction_sha256"]
                with np.load(afile) as archived:
                    np.testing.assert_array_equal(ids,archived["id"])
                    np.testing.assert_array_equal(y,archived["y"])
                    pred={"archive":archived["prefix3"],"teacher":archived["teacher"]}
            for mode in MODES:
                assert rc.sha(OUT/f"ckpt/{mode}_s{seed}.pt")==lock["checkpoints"][str(seed)][mode]["checkpoint_sha256"]
                model=load_model(mode,seed)
                pred[mode]=rc.infer(model,x).argmax(1)
            metrics={}
            for arm in ARMS:
                score,cm,cmday,wgt=summarize(y,pred[arm],prior,days)
                confusions[f"{popname}_s{seed}_{arm}"]=cm
                metrics[arm]=score
                cm_days.setdefault(arm,[]).append(cmday)
                all_rows.append(dict(population=popname,seed=seed,arm=arm,n=len(y),days=len(cmday),**score))
                support=cm.sum(1)
                nat=fmetrics(cm*wgt[:,None])
                uf=fmetrics(np.divide(cm,support[:,None],out=np.zeros_like(cm,dtype=float),where=support[:,None]>0))
                for i,name in enumerate(classes):
                    svc_rows.append(dict(population=popname,seed=seed,arm=arm,service=name,support=support[i],
                        false_alarms_sample=cm[:,i].sum()-cm[i,i],natural_f1=100*nat["f1"][i],
                        uniform_f1=100*uf["f1"][i],precision=100*nat["precision"][i],recall=100*nat["recall"][i]))
                if arm in ("teacher","archive") and note is not None:
                    orig=note["scores"]["prefix3" if arm=="archive" else "teacher"]
                    np.testing.assert_allclose([score["natural"],score["uniform"]],
                        100*np.array([orig["estimated_natural"],orig["uniform"]]),atol=1e-8)
            comparisons=(("KD","CE"),("hint","KD"),("KD","archive"),("teacher","KD"),("teacher","hint"),("teacher","archive"),("teacher","CE"))
            for a,b in comparisons:
                paired_rows.append(dict(population=popname,seed=seed,comparison=f"{a}-{b}",
                        natural_pp=metrics[a]["natural"]-metrics[b]["natural"],
                        uniform_pp=metrics[a]["uniform"]-metrics[b]["uniform"],
                        accuracy_pp=metrics[a]["accuracy"]-metrics[b]["accuracy"],
                        a_correct_b_wrong=int(np.sum((pred[a]==y)&(pred[b]!=y))),
                        b_correct_a_wrong=int(np.sum((pred[b]==y)&(pred[a]!=y))),
                        disagree=int(np.sum(pred[a]!=pred[b]))))
            # Small frozen hard predictions suffice for all independent natural-frequency recomputations.
            p=outdir/f"{popname}_s{seed}.npz"
            atomic_npz(p,id=ids,y=y.astype("u1"),day=days,prior=np.array(prior),**{k:v.astype("u1") for k,v in pred.items()})
            hashes[p.name]=rc.sha(p)
            print(popname,seed,{a:round(v["natural"],3) for a,v in metrics.items()},flush=True)
        # Date-block sensitivity conditional on the same two trained models.
        # Paired days and rows across arms and seeds, prevalence weights from original design.
        rng=np.random.default_rng(20261107)
        nd=cmday.shape[0]
        draws=rng.multinomial(nd,np.ones(nd)/nd,2000)
        boot={}
        for a,mat in cm_days.items():
            samples=np.einsum("br,srij->bsij",draws,np.stack(mat),optimize=True)*wgt[None,None,:,None]
            boot[a]=100*fmetrics(samples)["f1"].mean(axis=(1,2))
        for a,b in comparisons:
            dif=boot[a]-boot[b]
            lo,hi=np.percentile(dif,[2.5,97.5])
            point=np.mean([v["natural_pp"] for v in paired_rows if v["population"]==popname and v["comparison"]==f"{a}-{b}"])
            between_rows.append(dict(population=popname,comparison=f"{a}-{b}",mean_paired_pp=point,
                   paired_day_low=lo,paired_day_high=hi,days=nd,seed_count=2,bootstrap_draws=2000))
    for name,records in [("scores.csv",all_rows),("services.csv",svc_rows),
                         ("paired.csv",paired_rows),("day_sensitivity.csv",between_rows)]:
        save_csv(OUT/"results"/name,records)
    atomic_npz(OUT/"results/confusions.npz",services=np.asarray(classes),**confusions)
    rc.dump(OUT/"results/receipt.json",dict(completed=timestamp(),lock_sha256=rc.sha(OUT/"lock.json"),
        crossed_lock_sha256=rc.sha(OUT/"crossed/lock.json"),
        representation_lock_sha256=rc.sha(OUT/"representations/lock.json"),
        code_sha256=rc.sha(Path(__file__)),predictions_sha256=hashes,rows=len(all_rows),
        tables_sha256={p.name:rc.sha(p) for p in sorted((OUT/"results").glob("*.csv"))},
        confusions_sha256=rc.sha(OUT/"results/confusions.npz")))


if __name__=="__main__":
    setup()
    evaluate()
