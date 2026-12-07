"""Paired, date-clustered, within-month readout; this script does not select models."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from readout import ARMS, C, CLASSES, HERE, HIST, MONTHS, PRED, SEEDS, full_meta, get_prediction, write_json

NAMES = ("natural_f1", "uniform_f1", "accuracy")
SPLITS = ("school_full", "historical_common")
N_BOOT = 2000
T = "M2"
CONTRASTS = {
    "position_with_CE": {"B_CE": 1, "A_CE": -1},
    "position_with_old_KD": {"B_oldKD": 1, "A_oldKD": -1},
    "KD_on_global": {"A_oldKD": 1, "A_CE": -1},
    "KD_on_position": {"B_oldKD": 1, "B_CE": -1},
    "position_by_KD_interaction": {"B_oldKD": 1, "B_CE": -1, "A_oldKD": -1, "A_CE": 1},
    "position_main_effect_mean": {"B_oldKD": .5, "B_CE": .5, "A_oldKD": -.5, "A_CE": -.5},
    "KD_main_effect_mean": {"B_oldKD": .5, "B_CE": -.5, "A_oldKD": .5, "A_CE": -.5},
    "strict_vs_original_KD": {"B_strictKD": 1, "B_oldKD": -1},
    "expanded_vs_original_KD": {"B_newKD": 1, "B_oldKD": -1},
    "expanded_vs_strict_KD": {"B_newKD": 1, "B_strictKD": -1},
    "strict_KD_vs_CE": {"B_strictKD": 1, "B_CE": -1},
    "expanded_KD_vs_CE": {"B_newKD": 1, "B_CE": -1},
    "length_occupancy_under_CE": {"C_lenCE": 1, "A_CE": -1},
    "localized_features_beyond_occupancy_CE": {"B_CE": 1, "C_lenCE": -1},
    "M2_minus_primary": {"M2": 1, "B_oldKD": -1},
    "strict_teacher_minus_strict_student": {"strict": 1, "B_strictKD": -1},
    "expanded_teacher_minus_expanded_student": {"expanded": 1, "B_newKD": -1},
}


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b != 0)


def service_f1(cm):
    return divide(2 * cm.diagonal(axis1=-2, axis2=-1), cm.sum(axis=-1) + cm.sum(axis=-2))


def scores(cm):
    uniform = divide(cm, cm.sum(axis=-1, keepdims=True))
    correct = cm.diagonal(axis1=-2, axis2=-1).sum(axis=-1)
    return np.stack((service_f1(cm).mean(axis=-1), service_f1(uniform).mean(axis=-1),
                     divide(correct, cm.sum(axis=(-1,-2)))), axis=-1)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    temp.replace(path)


def aggregate(data):
    by_model = defaultdict(list)
    for row in data:
        by_model[(row["split"], row["month"], row["arm"])].append(row)
    rows=[]
    for (split,month,arm), group in by_model.items():
        rows.append(dict(split=split, month=month, arm=arm, model_seeds=len(group), n=group[0]["n"],
            **{f"{metric}_{summary}_pct": float(operation([r[metric + "_pct"] for r in group]))
               for metric in NAMES for summary, operation in (("mean", np.mean),("min", np.min),("max", np.max))}))
    return rows


def run():
    per_seed, services, pairs, effects, kpi, teacher_gaps=[], [], [], [], [], []
    sensitivity=[]
    for month in MONTHS:
        meta = full_meta(month)
        day_values, all_days = np.unique(meta["day"], return_inverse=True)
        nd = len(day_values)
        rng = np.random.default_rng(20261106 + int(month))
        # The same resampled dates apply to both models AND every seed in that month.
        boot_weights = rng.multinomial(nd, np.ones(nd)/nd, N_BOOT).astype("f8")
        seed_weights = rng.multinomial(len(SEEDS), np.ones(len(SEEDS))/len(SEEDS), N_BOOT).T
        for split in SPLITS:
            mask = np.ones(len(all_days), dtype=bool) if split == "school_full" else meta["common"]
            y = meta["y"][mask].astype("i4")
            days = all_days[mask].astype("i4")
            sample_scores = {}
            boot_scores = {}
            seed_boot_scores = {}
            params = {}
            for arm in (*HIST, *ARMS, "strict", "expanded"):
                seeds = (301,) if arm == "expanded" else SEEDS
                sampled=[]; boots=[]
                for seed in seeds:
                    pred, rec = get_prediction(arm, seed, month, meta)
                    p = pred[mask]
                    cm_day = np.bincount(days*C*C + y*C + p, minlength=nd*C*C).reshape(nd,C,C)
                    cm = cm_day.sum(0)
                    assert np.all(cm.sum(1)>0) and cm.sum()==len(y)
                    point = scores(cm) * 100
                    sampled.append(point)
                    # Count-based bootstrap computes nonlinear F1 afresh for each sampled month.
                    pseudo_cm = (boot_weights @ cm_day.reshape(nd,-1).astype("f8")).reshape(-1,C,C)
                    boots.append(scores(pseudo_cm) * 100)
                    params[arm]=rec.get("parameters")
                    per_seed.append(dict(split=split,month=month,arm=arm,seed=seed,n=len(y),days=nd,
                                     **{name+"_pct":float(value) for name,value in zip(NAMES,point)}))
                    prec=divide(np.diag(cm), cm.sum(0)); recall=divide(np.diag(cm), cm.sum(1))
                    natural=service_f1(cm); uniform=service_f1(divide(cm,cm.sum(1,keepdims=True)))
                    for label, name in enumerate(CLASSES):
                        services.append(dict(split=split,month=month,arm=arm,seed=seed,service=name,
                            support=int(cm[label].sum()),true_positives=int(cm[label,label]),
                            false_positives=int(cm[:,label].sum()-cm[label,label]),natural_precision_pct=float(prec[label]*100),
                            recall_pct=float(recall[label]*100),natural_f1_pct=float(natural[label]*100),
                            uniform_f1_pct=float(uniform[label]*100)))
                sample_scores[arm]=np.stack(sampled)
                seed_boot_scores[arm]=np.stack(boots)
                boot_scores[arm]=seed_boot_scores[arm].mean(axis=0)
            for name, coefs in CONTRASTS.items():
                delta=sum(v*sample_scores[a] for a,v in coefs.items())
                intervals=np.quantile(sum(v*boot_scores[a] for a,v in coefs.items()), [.025,.975], axis=0)
                assert delta.shape==(len(SEEDS),len(NAMES))
                seed_day_delta = sum(v*seed_boot_scores[a] for a,v in coefs.items())
                crossed = (seed_day_delta * seed_weights[...,None]).sum(axis=0) / len(SEEDS)
                crossed_ci = np.quantile(crossed,[.025,.975],axis=0)
                for i,metric in enumerate(NAMES):
                    v=delta[:,i]
                    loo = (v.sum()-v)/(len(v)-1)
                    sensitivity.append(dict(split=split,month=month,contrast=name,metric=metric,
                        delta_pp=float(v.mean()),paired_seed_sd_pp=float(v.std(ddof=1)),
                        leave_one_seed_out_min_pp=float(loo.min()),leave_one_seed_out_max_pp=float(loo.max()),
                        crossed_seed_day_low_pp=float(crossed_ci[0,i]),crossed_seed_day_high_pp=float(crossed_ci[1,i])))
                    effects.append(dict(split=split,month=month,contrast=name,metric=metric,
                         delta_pp=float(v.mean()), seed_min_pp=float(v.min()), seed_max_pp=float(v.max()),
                         seeds_positive=int((v>0).sum()), date_ci95_low_pp=float(intervals[0,i]),
                         date_ci95_high_pp=float(intervals[1,i])))
                    for seed,d in zip(SEEDS,v):
                        pairs.append(dict(split=split,month=month,contrast=name,metric=metric,seed=seed,delta_pp=float(d)))
            for arm in ARMS:
                ref="expanded" if arm=="B_newKD" else ("strict" if arm=="B_strictKD" else "M2")
                losses=sample_scores["M2"][:,0]-sample_scores[arm][:,0]
                uniform_losses=sample_scores["M2"][:,1]-sample_scores[arm][:,1]
                own=sample_scores[ref][:,0]-sample_scores[arm][:,0]
                sz=695593/params[arm]
                eligible=arm!="B_newKD"
                for ix,seed in enumerate(SEEDS):
                    kpi.append(dict(split=split,month=month,arm=arm,seed=seed,primary_arm=arm=="B_oldKD",
                        full_fitting_budget_eligible=eligible,parameters=params[arm],M2_parameters=695593,
                        shrink_vs_M2=sz,M2_minus_student_natural_pp=losses[ix],
                        M2_minus_student_uniform_pp=uniform_losses[ix],reference_size_pass=sz>=5,
                        reference_natural_loss_pass=losses[ix]<=2,
                        numeric_both=bool(sz>=5 and losses[ix]<=2),
                        budget_and_numeric_both=bool(eligible and sz>=5 and losses[ix]<=2)))
                    teacher_gaps.append(dict(split=split,month=month,arm=arm,student_seed=seed,teacher=ref,
                        teacher_seed=301 if ref=="expanded" else seed, teacher_minus_student_natural_pp=own[ix],
                        teacher_minus_student_uniform_pp=(sample_scores[ref][:,1]-sample_scores[arm][:,1])[ix]))
                kpi.append(dict(split=split,month=month,arm=arm,seed="mean",primary_arm=arm=="B_oldKD",
                    full_fitting_budget_eligible=eligible,parameters=params[arm],M2_parameters=695593,shrink_vs_M2=sz,
                    M2_minus_student_natural_pp=losses.mean(),M2_minus_student_uniform_pp=uniform_losses.mean(),
                    reference_size_pass=sz>=5,reference_natural_loss_pass=losses.mean()<=2,
                    numeric_both=bool(sz>=5 and losses.mean()<=2),budget_and_numeric_both=bool(eligible and sz>=5 and losses.mean()<=2)))
    for name, records in (("per_seed",per_seed),("summary",aggregate(per_seed)),("services",services),
                          ("paired_seed",pairs),("paired_effects",effects),("paired_seed_day_sensitivity",sensitivity),("school_kpi",kpi),("training_teacher_gaps",teacher_gaps)):
        write_csv(HERE / (name+".csv"), records)
    write_json(HERE / "summary_metadata.json",dict(bootstrap=N_BOOT,domains=list(SPLITS),sample_unit="recorded calendar day",
        days_sampled_with_replacement=True, conditional_on_observed_months_and_fixed_training_seeds=True,
        procedure="recompute each seed's F1 on pooled resampled day confusions; then average paired differences over five seeds",
        inference_interval="unadjusted exploratory paired day percentile 95%; not a five-seed or external-environment interval",
        class_order=CLASSES, official_kpi="4월 school_full natural Macro-F1, 5-seed mean M2 - B_oldKD <= 2pp AND 695593 / deployed student parameters >= 5; May secondary"))

if __name__=="__main__":
    run()
