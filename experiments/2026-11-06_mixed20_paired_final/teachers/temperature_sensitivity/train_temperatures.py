"""Reuse the locked B-student training loop and vary only distillation temperature."""
import argparse
import hashlib
import inspect
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
PRIMARY = OUT.parents[1] / "training"
sys.path.insert(0, str(PRIMARY))
import fit
from model import PositionStudent

ARMS = ("B_oldKD","B_strictKD","B_newKD")
SEEDS = tuple(range(201,206))
TEMPS = (1,2,4)


def freeze():
    path = OUT / "protocol.json"
    if path.exists():
        raise FileExistsError(path)
    protocol = dict(scope="Posthoc to original T=1 school May/April results. No test result from the sensitivity runs used in fitting or temperature selection.",
                    freeze_before_sensitivity_training=True,
                    arms=list(ARMS),seeds=list(SEEDS),temperature=list(TEMPS),
                    fixed_T_reports="All teacher-specific T=1,2,4 training procedures",
                    sensitivity_fit_count="30 new T=2 or 4; 15 existing T=1; one extra parity run duplicating old T=1 seed201",
                    shared_temperature_policy="For each teacher, select one temperature shared across 5 seeds with highest average February natural Macro-F1 for each arm's Feb-selected epoch; ties lower mean Feb ground-truth CE, then earlier mean selected epoch, then lower temperature.",
                    checkpoint_selection="Primary February per seed; maximize natural Macro-F1, minimize CE, earlier epoch",
                    primary_hyperparameters=dict(alpha=.5,temperature=1),
                    loss="0.5*CE(logits,y)+0.5*T^2*KL(softmax(log(p_teacher)/T)||softmax(logits/T)). KD temperatures affect training only.",
                    prior_research_overlap="T=2,4 had been used in the original midterm M5 grid with a different student; this is an exploratory, matched sensitivity for the new B architecture and all three teachers.",
                    evaluation="Use all originally locked April/May rows and pre-existing nonoverlap subset, both seeds and dates matched. No new comparison about deployment labels or total teacher cost.",
                    code_sha256={f:fit.sha(PRIMARY/f) for f in ("fit.py","model.py","protocol.json")},
                    sensitivity_train_sha256=fit.sha(Path(__file__)))
    fit.write_json(path,protocol)


def softened_target(prob, temperature):
    if temperature == 1:
        return prob
    return (torch.log(prob)/temperature).softmax(dim=1)


def distill_loss(logits, labels, prob, temperature):
    ce = F.cross_entropy(logits,labels)
    if temperature == 1:
        return .5 * ce + .5 * F.kl_div(F.log_softmax(logits,1),prob,reduction="batchmean")
    kl = F.kl_div(F.log_softmax(logits / temperature,1),prob,reduction="batchmean")
    return .5 * ce + .5 * temperature**2 * kl


def train(seed, arm, temperature):
    # Import the exact previously frozen 1600-step code. Direct only its output and KD loss.
    # The original inputs/temperature-independent selection and original source digest checks remain intact.
    protocol=json.loads((OUT/"protocol.json").read_text())
    assert fit.sha(Path(__file__)) == protocol["sensitivity_train_sha256"]
    for f,expected in protocol["code_sha256"].items():
        assert fit.sha(PRIMARY/f) == expected
    source = inspect.getsource(fit.train)
    replacements = [
        ('out = HERE / "runs" / f"{arm}_s{seed}"', 'out = sensitivity_run_dir'),
        ('probs, target = load_target(arm, seed, path, tr)',
         'probs, target = load_target(arm, seed, path, tr)\n    probs = softened_target(probs, temperature)'),
        ('loss = F.cross_entropy(logits, y[ii])\n            if probs is not None:\n                loss = .5 * loss + .5 * F.kl_div(F.log_softmax(logits, 1), probs[ii], reduction="batchmean")',
         'loss = distill_loss(logits, y[ii], probs[ii], temperature)')]
    for old,new in replacements:
        if source.count(old)!=1:
            raise RuntimeError("Frozen training template diverged: "+old)
        source = source.replace(old,new)
    run = OUT/"runs"/f"T{temperature}"/f"{arm}_s{seed}"
    scope = dict(fit.__dict__, sensitivity_run_dir=run, softened_target=softened_target,
                 distill_loss=distill_loss, temperature=temperature)
    exec(compile(source,str(Path(__file__))+"#frozen-training-loop","exec"), scope)
    scope["train"](seed,arm)
    m = json.loads((run/"metrics.json").read_text())
    m.update(temperature=temperature,sensitivity_protocol_sha256=fit.sha(OUT/"protocol.json"))
    fit.write_json(run/"metrics.json",m)


def parity():
    arm,seed="B_oldKD",201
    new=OUT/"runs"/"T1"/f"{arm}_s{seed}"
    old=PRIMARY/"runs"/f"{arm}_s{seed}"
    nm=json.loads((new/"metrics.json").read_text())
    om=json.loads((old/"metrics.json").read_text())
    keys=("initial_state_sha256","train_ids_sha256","validation_ids_sha256","batch_order_sha256","selection","selected_epoch","steps","parameters","best_sha256")
    for k in keys:
        if nm[k]!=om[k]:
            raise ValueError(f"T1 parity failed: {k}")
    assert (new/"history.json").read_bytes() == (old/"history.json").read_bytes()
    for t in (1,2,4):
        z=torch.tensor([[.3,1.,-.5]],dtype=torch.float64)
        student=torch.tensor([[1.,.4,-.4]],dtype=torch.float64)
        y=torch.tensor([1]);q=softened_target(z.softmax(1),t)
        assert torch.allclose(q,(z/t).softmax(1))
        kd=distill_loss(student,y,q,t)
        manual=(q*(q.log()-(student/t).log_softmax(1))).sum()
        assert torch.allclose(kd,.5*F.cross_entropy(student,y)+.5*t*t*manual)
    fit.write_json(OUT/"parity.json", dict(arm=arm,seed=seed,matched_checks=list(keys)+["all_50_epochs_metrics_bytewise","closed_form_temperature_formula"],best_sha256=nm["best_sha256"]))


def call(payload):
    t,a,s=payload
    run=OUT/"runs"/f"T{t}"/f"{a}_s{s}"
    if (run/"metrics.json").exists():
        m=json.loads((run/"metrics.json").read_text())
        assert m["best_sha256"]==fit.sha(run/"best.pt") and m["sensitivity_protocol_sha256"]==fit.sha(OUT/"protocol.json")
        return
    env=os.environ.copy()
    for k in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        env[k]="1"
    log=OUT/"logs"/f"T{t}_{a}_s{s}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as fh:
        p=subprocess.run([sys.executable,"-u",str(Path(__file__)),"fit",str(t),a,str(s)],env=env,stdout=fh,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f"Failure in {log}: {log.read_text()[-1000:]}")
    print("finished",t,a,s,flush=True)


def source(arm,seed,t):
    root=PRIMARY/"runs" if t==1 else OUT/"runs"/f"T{t}"
    return root/f"{arm}_s{seed}"


def lock():
    if not (OUT/"parity.json").is_file():
        raise RuntimeError("T=1 replay missing")
    choices={}
    runs={}
    for a in ARMS:
        c=[]
        for t in TEMPS:
            cells=[]
            for s in SEEDS:
                r=source(a,s,t); m=json.loads((r/"metrics.json").read_text()); orig=json.loads((source(a,s,1)/"metrics.json").read_text())
                for key in ("train_ids_sha256","validation_ids_sha256","initial_state_sha256","batch_order_sha256","target","steps","parameters"):
                    assert m[key]==orig[key],(t,a,s,key)
                assert fit.sha(r/"best.pt")==m["best_sha256"]
                if t!=1:assert m["sensitivity_protocol_sha256"]==fit.sha(OUT/"protocol.json")
                cells.append(m)
                runs[f"{a}_T{t}_s{s}"]=dict(checkpoint_sha256=m["best_sha256"],metric_sha256=fit.sha(r/"metrics.json"),
                                             selected_epoch=m["selected_epoch"],feb_natural=m["selection"]["macro_f1"],
                                             feb_ce=m["selection"]["ce"])
            c.append(dict(temperature=t,feb_natural_pct=float(np.mean([m["selection"]["macro_f1"]*100 for m in cells])),
                          feb_ce=float(np.mean([m["selection"]["ce"] for m in cells])),
                          mean_selected_epoch=float(np.mean([m["selected_epoch"] for m in cells]))))
        best=max(c,key=lambda x:(x["feb_natural_pct"],-x["feb_ce"],-x["mean_selected_epoch"],-x["temperature"]))
        choices[a]=dict(chosen_temperature=best["temperature"],february=c)
    fit.write_json(OUT/"selection_lock.json",dict(protocol_sha256=fit.sha(OUT/"protocol.json"),choices=choices,checkpoints=runs))
    print({a:d["chosen_temperature"] for a,d in choices.items()},flush=True)


def queue():
    if not (OUT/"protocol.json").exists():freeze()
    call((1,"B_oldKD",201))
    parity()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(call,product((2,4),ARMS,SEEDS)):
            pass
    lock()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["queue","fit","lock"])
    parser.add_argument("temperature",type=int,nargs="?")
    parser.add_argument("arm",choices=ARMS,nargs="?")
    parser.add_argument("seed",type=int,nargs="?")
    a=parser.parse_args()
    if a.action=="queue":queue()
    elif a.action=="lock":lock()
    else:train(a.seed,a.arm,a.temperature)
