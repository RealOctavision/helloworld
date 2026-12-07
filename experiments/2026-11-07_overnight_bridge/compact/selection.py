"""Choose settings using exactly the two historical and one recent development cohorts."""
import argparse
from datetime import datetime, timezone
import json
from collections import defaultdict

from shared import HERE, DATA, Q1, ROOT, RESEARCH, DEV, SEEDS, replay, save_json, save_csv

FAMILIES=("prefix2","rank227","rank139")
TEACHER_PARAMS=2547814
MONTHS=("202504","202505","S_May")


def pop_path(month):
    if month=="S_May": return RESEARCH/"review/replication/S_May.npz"
    return ROOT/"experiments/2026-11-01_student_improvements/evaluation_inputs"/f"google_included20_{month}.npz"


def baseline_record(family,seed):
    if family=="prefix2":
        meta=replay.read(Q1/f"prefix2_{seed}.json")
        f=Q1/meta['file']
        return dict(path=str(f.relative_to(ROOT)),root="workspace",sha256=meta["sha256"])
    f=HERE/"checkpoints"/f"{family}_s{seed}_initial.pt"
    return dict(path=str(f.relative_to(HERE)),root="compact",sha256=replay.sha(f))


def checkpoint(cp):
    return (ROOT if cp.get("root")=="workspace" else HERE)/cp["path"]


def base_trials():
    trials=[]
    for family in FAMILIES:
        pairs={}
        for s in SEEDS:
            ce,kd=[replay.read(HERE/"training"/f"{family}_s{s}_{m}.json") for m in ("ce","kd")]
            assert ce["mini_batch_hash"]==kd["mini_batch_hash"]
            assert ce["start_scores"]==kd["start_scores"]
            assert ce["train_id_sha256"]==kd["train_id_sha256"] and ce['train_targets_sha256']==kd['train_targets_sha256']
            initial=baseline_record(family,s)
            assert initial["sha256"]==replay.sha(checkpoint(initial))
            pairs.setdefault("initial",{})[str(s)]=dict(**initial,scores=ce["start_scores"],nparams=ce["nparams"])
            for rec in (ce,kd):
                for cand in rec["candidates"]:
                    key=f'{rec["mode"]}_{cand["step"]}_w{int(100*cand["fraction"])}'
                    entry={k:cand[k] for k in ("path","sha256","scores","stream")}
                    assert replay.sha(checkpoint(entry))==entry['sha256']
                    pairs.setdefault(key,{})[str(s)]=dict(**entry,nparams=rec["nparams"])
        trials.extend(dict(family=family,setting=key,seeds=perseed) for key,perseed in pairs.items())
    return trials


def score(trials,base):
    teacher=replay.read(DATA/"teacher_selected.json")["scores"]
    for row in trials:
        per=row["seeds"]
        history=[per[str(s)]["scores"][m]["uniform"] for s in SEEDS for m in DEV[:2]]
        dif=[per[str(s)]["scores"][m]["uniform"]-base[str(s)]["scores"][m]["uniform"] for s in SEEDS for m in DEV[:2]]
        march=[per[str(s)]["scores"][DEV[2]]["natural"] for s in SEEDS]
        gaps=[teacher[str(s)][DEV[2]]["natural"]*100-m for s,m in zip(SEEDS,march)]
        parms=[per[str(s)]["nparams"] for s in SEEDS]
        assert len(history)==4 and all(p>0 for p in parms)
        row.update(history_gate=min(dif)>=-.5,history_min_delta=min(dif),min_history=min(history),
                   min_march=min(march),avg_march=sum(march)/len(march),max_march_gap=max(gaps),
                   max_params=max(parms),meets_dev_target=(max(gaps)<=2 and min(dif)>=-.5 and max(parms)<=TEACHER_PARAMS/5))
    return trials


def rank(row):
    return (row["history_gate"],row["min_march"],row["avg_march"],row["min_history"])


def stripped(row):
    return {**{k:v for k,v in row.items() if k!="seeds"},
            "seeds":{s:{k:v for k,v in entry.items() if k!="scores"} for s,entry in row["seeds"].items()}}


def choose(trials):
    passing=[r for r in trials if r["meets_dev_target"]]
    if passing:
        return max(passing,key=lambda r:(-r["max_params"],*rank(r)))
    return max(trials,key=rank)


def group_arms(trials):
    arms={}
    for f in sorted({r['family'] for r in trials}):
        subset=[r for r in trials if r['family']==f]
        for label,allowed in (("winner",subset),("ce",[r for r in subset if r["setting"].startswith("ce_")]),
                              ("kd",[r for r in subset if r["setting"].startswith("kd_")])):
            if allowed: arms[f"{f}_{label}"]=max(allowed,key=rank)
    return arms


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run(stage):
    if stage=="base" and (HERE/"core_lock.json").exists(): return
    if stage=="final" and (HERE/"confirm_lock.json").exists(): return
    rows=base_trials()
    base=next(r for r in rows if r["family"]=="prefix2" and r["setting"]=="initial")["seeds"]
    rows=score(rows,base)
    core=choose(rows)
    code=["shared.py","train.py","lowrank.py","selection.py"]
    if stage=="base":
        lock=dict(utc=timestamp(),representative=stripped(core),escalate=not any(r['meets_dev_target'] for r in rows),
                  policies={f:replay.sha(HERE/f) for f in ("PROTOCOL.md","ESCALATION.md")},
                  code={f:replay.sha(HERE/f) for f in code},
                  family_winners={k:stripped(v) for k,v in group_arms(rows).items()})
        save_json(HERE/"core_lock.json",lock)
    else:
        pre=replay.read(HERE/"core_lock.json")
        assert pre["representative"]==stripped(core)
        for f,h in pre['policies'].items(): assert replay.sha(HERE/f)==h
        if pre["escalate"]:
            from residual import trials as residual_trials
            rows+=score(residual_trials(),base)
            code+=["residual.py"]
        representative=choose(rows)
        arms=group_arms(rows)
        arms["representative"]=representative
        arms["pre_extra"]=core
        # Descriptive, pre-specified same-recipe contrast. These are reported separately from selected winners.
        for f in FAMILIES:
            for mode in ("ce","kd"):
                setting=f"{mode}_1500_w75"
                arms[f"{f}_{setting}"]=next(r for r in rows if r['family']==f and r['setting']==setting)
        if pre["escalate"]:
            for f in ("residual_phase","residual_tap","residual_both"):
                for mode in ("ce","kd"):
                    setting=f"{mode}_4000_s100"
                    arms[f"{f}_{setting}"]=next(r for r in rows if r['family']==f and r['setting']==setting)
        from tiny import select as select_tiny
        tiny_rows,tiny_arms=select_tiny()
        arms.update(tiny_arms)
        rows+=tiny_rows
        code+=["serve_compact.py","evaluate.py","prefix_eval.py","benchmark.py","early_gate.py","tiny.py","restarts.py"]
        lock=dict(utc=timestamp(),prior_lock=replay.sha(HERE/"core_lock.json"),code={f:replay.sha(HERE/f) for f in code},
                  teacher_params=TEACHER_PARAMS,tiny_policy=replay.sha(HERE/"TINY.md"),early_policy=replay.sha(HERE/"EARLY_GATE.md"),restart_policy=replay.sha(HERE/"RESTART.md"),inputs={m:dict(file=str(pop_path(m).relative_to(ROOT)),sha256=replay.sha(pop_path(m))) for m in MONTHS},
                  representative=stripped(representative),arms={k:stripped(v) for k,v in arms.items()},
                  research_development_mode="existing previously inspected cohorts, no candidate confirmation before this lock")
        save_json(HERE/"confirm_lock.json",lock)
    flat=[]
    for r in rows:
        for seed,v in r['seeds'].items():
            flat += [dict(family=r['family'],setting=r['setting'],seed=seed,month=m,nparams=v['nparams'],
                         natural=q['natural'],uniform=q['uniform'],accuracy=q['accuracy'],
                         history_gate=r['history_gate'],history_floor_difference=r['history_min_delta'],
                         max_teacher_march_loss_pp=r['max_march_gap'],all_dev_targets=r['meets_dev_target'])
                     for m,q in v['scores'].items()]
    save_csv(HERE/f"{stage}_dev_ledger.csv",flat)
    print('Selected',stage,lock["representative"]["family"],lock["representative"]["setting"],lock["representative"]["max_march_gap"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("base","final"))
    run(p.parse_args().stage)
