"""Score the locked students first, then join immutable teacher-lane predictions by ID and hash."""
import time
import csv
from pathlib import Path
from frozen_transfer import AREA, KD, load_student, predict
from setup_kd import HIST, SEEDS, atomic_npz, np, rc, setup, timestamp, torch
from fixed_assessment import cohort_data, fmetrics, save_csv, summarize

POPS={"202504_reference":"202504","202505_reference":"202505","S_May":"MayS"}
ARMS=("B","Bprime","M_old","M_new")
PAIRS=(("Bprime","B"),("M_new","M_old"))
TEACHER=KD.parent/"teacher/extended"
AUDIT=KD.parent/"compact/audit"
OUT=AREA/"results"


@torch.inference_mode()
def student_predictions(source,x):
    base_new=load_student(source,"Bprime")
    mo=load_student(source,"M_old")
    mn=load_student(source,"M_new")
    assert torch.equal(mo.mean,mn.mean) and torch.equal(mo.std,mn.std)
    result={name:np.empty(len(x),dtype="u1") for name in ARMS}
    for i in range(0,len(x),256):
        xx=torch.as_tensor(x[i:i+256],dtype=torch.float32)
        f=mo.extractor(xx);b=f[:,:20]
        standard=(f-mo.mean)/mo.std
        values={"B":b.contiguous(),"Bprime":base_new(xx),
                "M_old":b+mo.alpha*mo.head(standard),"M_new":b+mn.alpha*mn.head(standard)}
        for name,z in values.items():
            result[name][i:i+len(xx)]=z.softmax(1).argmax(1).numpy()
    for name in ARMS:
        np.testing.assert_array_equal(result[name][:256],predict(load_student(source,name),x[:256]))
    return result


def collect():
    lock=rc.read(AREA/"lock.json")
    original=rc.read(KD/"results/receipt.json")
    OUT.mkdir(exist_ok=True)
    rows=[];effects=[];hashes={}
    for pop in POPS:
        x,y,ids,days,prior=cohort_data(pop)
        for source in SEEDS:
            dest=OUT/f"{pop}_s{source}.npz"
            p=student_predictions(source,x)
            ref=KD/f"results/{pop}_s{source}.npz"
            assert rc.sha(ref)==original["predictions_sha256"][ref.name]
            with np.load(ref) as z:
                np.testing.assert_array_equal(z["id"],ids)
                np.testing.assert_array_equal(z["KD"],p["B"])
                p["T_old"]=z["teacher"]
            atomic_npz(dest,id=ids,y=y,day=days,prior=prior,**p)
            hashes[dest.name]=rc.sha(dest)
            scores={name:summarize(y,val,prior,days)[0] for name,val in p.items()}
            for name,rec in scores.items():rows.append(dict(population=pop,source=source,arm=name,rows=len(y),**rec))
            for a,b in PAIRS:
                effects.append(dict(population=pop,source=source,comparison=f"{a}-{b}",
                                    **{m+"_pp":scores[a][m]-scores[b][m] for m in ("natural","uniform","accuracy")}))
            print("student",pop,source,{nm:round(s["natural"],3) for nm,s in scores.items()},flush=True)
    save_csv(OUT/"student_scores.csv",rows);save_csv(OUT/"student_deltas.csv",effects)
    rc.dump(AREA/"student_inference_ready.json",dict(utc=timestamp(),lock_sha256=rc.sha(AREA/"lock.json"),
        predictions_sha256=hashes,teacher_pending="Join separately locked teacher-lane same-row confirmation predictions.",
        tables_sha256={n:rc.sha(OUT/n) for n in ("student_scores.csv","student_deltas.csv")}))


def finish():
    ready=rc.read(AREA/"student_inference_ready.json")
    lock=rc.read(AREA/"lock.json")
    assert ready["lock_sha256"]==rc.sha(AREA/"lock.json")
    assert rc.sha(TEACHER/"champion_lock.json")==lock["teacher_champion_lock_sha256"]
    # Teacher team already scheduled the identical expensive forest inference. Share it;
    # no one may substitute a new teacher or an evaluation-selected checkpoint here.
    paths=[TEACHER/f"pred_{s}_{n}.json" for s in POPS.values() for n in SEEDS]
    while not all(path.exists() for path in paths):
        time.sleep(30)
    labels=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    audit=rc.read(AUDIT/"ready.json")
    exposure=TEACHER.parent/"overlap"
    exposure_meta=rc.read(exposure/"receipt.json")
    assert exposure_meta["records"]==rc.sha(exposure/"exact.csv")
    with (exposure/"exact.csv").open() as f:
        exposure_rows=list(csv.DictReader(f))
    rows=[];svc=[];diffs=[];intervals=[];sensitivity=[];asset_hashes={};baseline_numerics={}
    teacher_costs={"T_old":2547814,"T_new":2547814+582804}
    checks=(*PAIRS,*( (t,s) for t in teacher_costs for s in ARMS),("T_new","T_old"))
    for pop,sh in POPS.items():
        sampled={};points={}
        short="S_May" if pop=="S_May" else sh
        mask_path=AUDIT/f"{short}.npz"
        assert rc.sha(mask_path)==audit["populations"][short]["mask_sha256"]
        with np.load(mask_path) as z:mask=z["keep_mixed"];mask_ids=z["id"];mask_y=z["y"]
        source_hash=audit["populations"][short]["input_sha256"]
        assert {r["source_sha256"] for r in exposure_rows if r["split"]==sh}=={source_hash}
        with np.load(exposure/f"{sh}_matches.npz") as z:
            extended_seen=z["extended"]
        assert extended_seen.dtype.kind=="b" and extended_seen.shape==mask.shape
        masks={"prior_teacher_and_student":mask,"include_expanded_teacher":mask & ~extended_seen}
        for source in SEEDS:
            dest=OUT/f"{pop}_s{source}.npz"
            assert rc.sha(dest)==ready["predictions_sha256"][dest.name]
            with np.load(dest) as z:
                ids,y,days,prior=[z[k] for k in ("id","y","day","prior")]
                p={k:z[k] for k in (*ARMS,"T_old")}
            np.testing.assert_array_equal(ids,mask_ids);np.testing.assert_array_equal(y,mask_y)
            tf=TEACHER/f"pred_{sh}_{source}.npz";tm=rc.read(tf.with_suffix(".json"))
            assert tm["model"]==lock["teacher_champion_lock_sha256"]
            assert tm["source"]==audit["populations"][short]["input_sha256"] and rc.sha(tf)==tm["pred"]
            asset_hashes[tf.name]=tm["pred"]
            with np.load(tf) as z:
                np.testing.assert_array_equal(z["id"],ids);np.testing.assert_array_equal(z["y"],y)
                np.testing.assert_array_equal(z["day"],days)
                live_old=z["baseline"]
                disagreements=int(np.sum(live_old!=p["T_old"]))
                assert disagreements<=max(2,len(y)*.001),"Unexpected teacher identity discrepancy"
                baseline_numerics[f"{pop}_{source}"]=dict(n=len(y),archived_vs_live_unequal=disagreements)
                p["T_old"]=live_old
                np.testing.assert_allclose(np.bincount(y,weights=z["weight"],minlength=20),prior)
                p["T_new"]=z["champion"]
            nd=len(np.unique(days));draws=np.random.default_rng(20261107).multinomial(nd,np.ones(nd)/nd,2000)
            scores={};boots={}
            for name,hard in p.items():
                s,cm,daycm,w=summarize(y,hard,prior,days);scores[name]=s
                nat=fmetrics(cm*w[:,None]);uf=fmetrics(cm/np.maximum(cm.sum(1),1)[:,None])
                for i,lab in enumerate(labels):
                    svc.append(dict(population=pop,source=source,arm=name,service=lab,support=int(cm[i].sum()),
                               natural_f1=100*nat["f1"][i],uniform_f1=100*uf["f1"][i],precision=100*nat["precision"][i],recall=100*nat["recall"][i]))
                by=[]
                for block in np.array_split(draws,8):
                    b=np.einsum("br,rij->bij",block,daycm,optimize=True)*w[None,:,None]
                    by.append(100*fmetrics(b)["f1"].mean(1))
                boots[name]=np.concatenate(by)
                for policy,keep in masks.items():
                    subprior=np.bincount(y[keep],weights=w[y[keep]],minlength=20)
                    clean=summarize(y[keep],hard[keep],subprior,days[keep])[0]
                    sensitivity.append(dict(population=pop,source=source,arm=name,exposure_policy=policy,rows=int(keep.sum()),
                                            removed=int((~keep).sum()),**clean,natural_change_pp=clean["natural"]-s["natural"]))
            for name,s in scores.items():
                cnt=teacher_costs[name] if name in teacher_costs else lock["artifacts"][str(source)][name]["nn_parameters"]
                rec=dict(population=pop,source=source,arm=name,rows=len(y),**s,nn_parameters=cnt)
                for t,denom in teacher_costs.items():
                    gap=scores[t]["natural"]-s["natural"]
                    rec[t+"_gap_pp"]=gap;rec[t+"_compression"]=denom/cnt
                    rec[t+"_KPI"]=bool(denom/cnt>=5 and gap<=2) if name in ARMS else ""
                rows.append(rec)
            for a,b in checks:
                tag=f"{a}-{b}"
                point=scores[a]["natural"]-scores[b]["natural"]
                sampled.setdefault(tag,[]).append(boots[a]-boots[b]);points.setdefault(tag,[]).append(point)
                diffs.append(dict(population=pop,source=source,comparison=tag,
                    **{m+"_pp":scores[a][m]-scores[b][m] for m in ("natural","uniform","accuracy")},
                    disagree=int((p[a]!=p[b]).sum()),a_correct_b_wrong=int(((p[a]==y)&(p[b]!=y)).sum()),
                    b_correct_a_wrong=int(((p[b]==y)&(p[a]!=y)).sum())))
        for tag,boot in sampled.items():
            lo,hi=np.percentile(np.mean(boot,axis=0),[2.5,97.5])
            intervals.append(dict(population=pop,comparison=tag,mean_natural_effect_pp=np.mean(points[tag]),day_low=lo,day_high=hi,days=nd))
    for name,data in (("scores",rows),("services",svc),("paired",diffs),("day_sensitivity",intervals),("strict",sensitivity)):
        save_csv(OUT/f"{name}.csv",data)
    rc.dump(AREA/"receipt.json",dict(completed=timestamp(),lock_sha256=rc.sha(AREA/"lock.json"),teacher_predictions_sha256=asset_hashes,
            prior_teacher_archived_vs_live=baseline_numerics,
            exposure_receipt_sha256=rc.sha(exposure/"receipt.json"),
            extended_masks_sha256={s:rc.sha(exposure/f"{s}_matches.npz") for s in POPS.values()},
            student_prediction_receipt_sha256=rc.sha(AREA/"student_inference_ready.json"),
            tables_sha256={p.name:rc.sha(p) for p in sorted(OUT.glob("*.csv"))},code_sha256=rc.sha(Path(__file__))))


if __name__=="__main__":
    setup()
    if not (AREA/"student_inference_ready.json").exists():
        collect()
    finish()
