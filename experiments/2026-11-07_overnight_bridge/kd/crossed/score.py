"""Fixed-checkpoint inference, then within-cell comparisons on the same five populations."""
import csv
from run import CROSS, MODES, OUT, RNG_SEEDS, SEEDS, rc, setup
from setup_kd import HIST, atomic_npz, np, timestamp
from fixed_assessment import POPS, cohort_data, fmetrics, save_csv, summarize
from frozen_kd import load_student, predict

RESULT=CROSS/"results"
PAIRS=(("KD","CE"),("hint","KD"),("teacher","CE"),("teacher","KD"),("teacher","hint"))
METRICS=("natural","uniform","accuracy")
TEACHER_PARAMS=2547814


def cell_predictions(popname,source,seed,x,archived,case_hash,lock_hash):
    if source==seed:
        return {m:archived[m] for m in (*MODES,"teacher")}
    path=RESULT/f"{popname}_{source}_{seed}.npz"
    meta=path.with_suffix(".json")
    if meta.exists():
        doc=rc.read(meta)
        assert (doc["case_hash"],doc["lock_sha256"],doc["prediction_sha256"])==(case_hash,lock_hash,rc.sha(path))
        with np.load(path) as z:
            hard={m:z[m] for m in MODES}
    else:
        hard={m:predict(load_student(source,seed,m),x).astype("u1") for m in MODES}
        atomic_npz(path,**hard)
        rc.dump(meta,dict(case_hash=case_hash,lock_sha256=lock_hash,prediction_sha256=rc.sha(path)))
    return {**hard,"teacher":archived["teacher"]}


def bootstrap(matrices,weights,days):
    # Conditional on these ten fitted students and their two teachers. Draw the same
    # days for all arms and cells. No bootstrap of two teachers or IID test on 10 fits.
    rng=np.random.default_rng(20261107)
    draws=rng.multinomial(days,np.ones(days)/days,2000)
    by_arm={}
    for arm,day_cms in matrices.items():
        cm=np.stack(day_cms)
        chunks=[]
        for block in np.array_split(draws,20):
            b=np.einsum("br,srij->bsij",block,cm,optimize=True)*weights[None,None,:,None]
            chunks.append(100*fmetrics(b)["f1"].mean(axis=(1,2)))
        by_arm[arm]=np.concatenate(chunks)
    return {f"{a}-{b}":np.percentile(by_arm[a]-by_arm[b],[2.5,97.5]).tolist() for a,b in PAIRS}


def score():
    lock=rc.read(CROSS/"lock.json")
    lock_hash=rc.sha(CROSS/"lock.json")
    diag=rc.read(OUT/"results/receipt.json")
    assert diag["lock_sha256"]==lock["base_lock_sha256"]
    classes=rc.read(HIST/"protocol.json")["cohorts"]["mixed20"]["classes"]
    RESULT.mkdir(exist_ok=True)
    rows=[];paired=[];services=[];intervals=[];population_goals={}
    for popname in POPS:
        x,y,ids,days,prior=cohort_data(popname)
        matrices={a:[] for a in (*MODES,"teacher")}
        for source in SEEDS:
            orig=OUT/f"results/{popname}_s{source}.npz"
            case_hash=rc.sha(orig)
            assert case_hash==diag["predictions_sha256"][orig.name]
            with np.load(orig) as data:
                np.testing.assert_array_equal(data["id"],ids)
                np.testing.assert_array_equal(data["day"],days)
                np.testing.assert_array_equal(data["y"],y)
                np.testing.assert_array_equal(data["prior"],prior)
                archived={m:data[m] for m in (*MODES,"teacher")}
            for seed in RNG_SEEDS:
                key=dict(population=popname,source=source,training_seed=seed)
                pred=cell_predictions(popname,source,seed,x,archived,case_hash,lock_hash)
                scores={}
                for arm in (*MODES,"teacher"):
                    score,cm,day_cm,weight=summarize(y,pred[arm],prior,days)
                    scores[arm]=score
                    matrices[arm].append(day_cm)
                    if arm=="teacher" and source!=seed:
                        continue
                    nat=fmetrics(cm*weight[:,None])
                    cnt=cm.sum(1)
                    denominator=np.where(cnt,cnt,1)
                    uf=fmetrics(cm/denominator[:,None])
                    for i,service in enumerate(classes):
                        services.append(dict(**key,arm=arm,service=service,support=int(cnt[i]),
                                            precision=100*nat["precision"][i],recall=100*nat["recall"][i],
                                            natural_f1=100*nat["f1"][i],uniform_f1=100*uf["f1"][i]))
                rows.append(dict(**key,arm="teacher",n=len(y),**scores["teacher"],
                                 nn_parameters=TEACHER_PARAMS,ratio_teacher_student=1.,ordinary_gap=0.,pass_goal=""))
                for arm in MODES:
                    n=lock["checkpoints"][f"{source}_{seed}"][arm]["parameters"]
                    ratio=TEACHER_PARAMS/n
                    gap=scores["teacher"]["natural"]-scores[arm]["natural"]
                    passed=bool(ratio>=5 and gap<=2)
                    rows.append(dict(**key,arm=arm,n=len(y),**scores[arm],nn_parameters=n,
                                     ratio_teacher_student=ratio,ordinary_gap=gap,pass_goal=passed))
                    population_goals[popname,source,seed,arm]=passed
                for a,b in PAIRS:
                    paired.append(dict(**key,comparison=f"{a}-{b}",
                        **{f"{m}_pp":scores[a][m]-scores[b][m] for m in METRICS},
                        a_correct_b_wrong=int(((pred[a]==y)&(pred[b]!=y)).sum()),
                        b_correct_a_wrong=int(((pred[b]==y)&(pred[a]!=y)).sum()),
                        disagree=int((pred[a]!=pred[b]).sum())))
                print(popname,source,seed,{a:round(s["natural"],3) for a,s in scores.items()},flush=True)
        sampled=bootstrap(matrices,weight,len(day_cm))
        for comparison,lohi in sampled.items():
            point=np.mean([r["natural_pp"] for r in paired if r["population"]==popname and r["comparison"]==comparison])
            intervals.append(dict(population=popname,comparison=comparison,point=point,
                                  paired_day_low=lohi[0],paired_day_high=lohi[1],days=len(day_cm)))
    for name,data in (("scores",rows),("paired",paired),("services",services),("day_sensitivity",intervals)):
        save_csv(RESULT/f"{name}.csv",data)
    pooled=[];effects=[]
    for popname in POPS:
        for group,members in (("both",SEEDS),*( (str(v),(v,)) for v in SEEDS)):
            for arm in (*MODES,"teacher"):
                group_rows=[r for r in rows if r["arm"]==arm and r["source"] in members and r["population"]==popname
                            and (arm!="teacher" or r["training_seed"]==r["source"])]
                worst=min(group_rows,key=lambda r:r["natural"])
                pooled.append(dict(population=popname,source_group=group,arm=arm,models=len(group_rows),
                                   **{"mean_"+m:float(np.mean([r[m] for r in group_rows])) for m in METRICS},
                                   minimum_natural=worst["natural"],worst_source=worst["source"],worst_training_seed=worst["training_seed"],
                                   maximum_natural=max(r["natural"] for r in group_rows),
                                   mean_teacher_gap_pp=float(np.mean([r["ordinary_gap"] for r in group_rows])),
                                   max_teacher_gap_pp=max(r["ordinary_gap"] for r in group_rows),
                                   passes_kpi=sum(r["pass_goal"] is True for r in group_rows) if arm!="teacher" else ""))
            for a,b in PAIRS:
                comparison=f"{a}-{b}"
                pr=[r for r in paired if r["population"]==popname and r["source"] in members and r["comparison"]==comparison]
                worst=min(pr,key=lambda r:r["natural_pp"])
                effects.append(dict(population=popname,source_group=group,comparison=comparison,cells=len(pr),
                                    **{"mean_"+m+"_pp":float(np.mean([r[m+"_pp"] for r in pr])) for m in METRICS},
                                    minimum_natural_pp=worst["natural_pp"],worst_source=worst["source"],worst_training_seed=worst["training_seed"],
                                    maximum_natural_pp=max(r["natural_pp"] for r in pr),
                                    positive_natural=sum(r["natural_pp"]>0 for r in pr)))
    common=("202504_reference","202505_reference")
    jointly=[dict(source=source,training_seed=seed,arm=arm,
                  both_pass=all(population_goals[pop,source,seed,arm] for pop in common))
             for source in SEEDS for seed in RNG_SEEDS for arm in MODES]
    for name,data in (("pooled",pooled),("effects",effects),("both_months_kpi",jointly)):
        save_csv(RESULT/f"{name}.csv",data)
    checks={p.name:rc.sha(p) for p in sorted(RESULT.glob("*.csv"))}
    rc.dump(RESULT/"receipt.json",dict(completed=timestamp(),lock_sha256=lock_hash,
            original_predictions_receipt_sha256=rc.sha(OUT/"results/receipt.json"),files_sha256=checks,
            populations=POPS,unique_students=30,unique_teachers=2,n_student_scores=len([r for r in rows if r['arm']!='teacher']),
            code={"score.py":rc.sha(CROSS/"score.py"),"fixed_assessment.py":rc.sha(OUT/"fixed_assessment.py")}))


if __name__=="__main__":
    # Run only one CPU-heavy lane at a time. The late transfer study needs its
    # development lock for the shared external evaluation before this long sweep.
    if (OUT/"champion_transfer/PROTOCOL.md").exists():
        import time
        while not (OUT/"champion_transfer/student_inference_ready.json").exists():
            time.sleep(15)
    setup()
    score()
