"""Repeat the already measured B student teacher/temperature comparison on genuinely different January draws."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
ROOT=EXP.parents[1]
REPL=EXP/"factorial_replication"
OLD=HERE.parent/"temperature_sensitivity"
SEEDS=tuple(range(206,211))
ARMS=("B_oldKD","B_newKD")
TEMPS=(1,2,4)

# Load the original, byte-pinned temperature implementation and the fresh-seed input
# accessors. All overrides are local to this isolated training process.
sys.path.insert(0,str(REPL))
import fit as base
assert Path(base.__file__).resolve()==REPL/"fit.py"
spec=importlib.util.spec_from_file_location("original_temperature_implementation",OLD/"train_temperatures.py")
sensitivity=importlib.util.module_from_spec(spec)
spec.loader.exec_module(sensitivity)
sensitivity.fit=base
sensitivity.PRIMARY=REPL
sensitivity.OUT=HERE
base.TEACHERS=HERE


def read(p):return json.loads(p.read_text())
def now():return datetime.now(timezone.utc).isoformat()


def frozen():
    out=HERE/"protocol.json"
    if out.exists():raise FileExistsError(out)
    prior=read(OLD/"protocol.json");primary=read(REPL/"protocol.json")
    assert primary['seeds']==list(SEEDS) and (primary['epochs'],primary['warmup'],primary['batch_size'])==(50,5,128)
    assert base.sha(OLD/"train_temperatures.py")==prior['sensitivity_train_sha256']
    input_sha={f.name:base.sha(f) for f in (REPL/"inputs").glob("google_included20_*.npz")}
    assert input_sha==primary["inputs"] and len(input_sha)==6
    origin={f:base.sha(REPL/f) for f in ("fit.py","model.py","protocol.json")}
    assert origin["model.py"]==prior["code_sha256"]["model.py"]
    data={}
    for seed in SEEDS:
        path=REPL/"inputs"/f"google_included20_s{seed}.npz"
        with np.load(path) as d:
            assert len(set(d["id"]))==4000 and np.all(np.bincount(d['y'],minlength=20)==200)
            assert np.isfinite(d['teacher_logits']).all() and d['teacher_logits'].shape==(4000,20)
            data[str(seed)]={k:base.raw_hash(d[k]) for k in ('id','y','X','teacher_logits')}
    base.write_json(out,dict(utc=now(),seeds=list(SEEDS),arms=list(ARMS),temperatures=TEMPS,
        scope="Complete matched five-new-January-draw/fit-seed repeat of old-M2 vs fixed expanded301 B students. February validation and April/May heldout populations are shared with the first five. Historical discovery 201–205 examined first; new draws are replication of fitting seeds only. Expanded301 used additional labeled supervision. No external-network or newly heldout period claim.",
        fitting="25 new selected checkpoints: old M2 T=2,4 and fixed expanded301 T=1,2,4 per seed; T1 old M2 reused unchanged from factorial_replication. Same initialization, January training examples, validation, order, clipping policy, loss weight .5, 1600 updates and optimizer as prior. No April/May evaluation in this script.",
        selection_per_seed="For each teacher and seed, select maximum February ordinary Macro-F1 at the epoch already selected within each T; break ties by lower February CE, earlier selected epoch then smaller T.",
        selection_shared="For each teacher, also select one T by mean February F1 over its five seeds; tie break lower mean CE, earlier mean selected epoch then smaller T. Separately evaluate all fixed temperatures 1,2,4.",
        expanded_policy="Use targets/s{seed}.npz published from the pre-existing fixed mixed20 expanded301 teacher only. Before each new seed's first fit on this teacher, pin file SHA, row-aligned ids/labels and probability SHA, and enforce them on all temperatures. No selection of teacher source or engineering variant.",
        primary_prior_protocol_sha256=base.sha(OLD/'protocol.json'),preexisting_sensitivity_parity_sha256=base.sha(OLD/'parity.json'),
        sensitivity_train_sha256=prior['sensitivity_train_sha256'],code_sha256=origin,orchestrator_sha256=base.sha(Path(__file__)),
        source_m2_provenance=primary['input_source'],input_file_sha256=input_sha,per_seed_arrays=data))


def teacher_lock(seed,arm,protocol):
    path=REPL/"inputs"/f"google_included20_s{seed}.npz"
    assert base.sha(path)==protocol["input_file_sha256"][path.name]
    target=path if arm=="B_oldKD" else HERE/"targets"/f"s{seed}.npz"
    sha=base.sha(target)
    tr=base.read_input(path)
    pr,meta=base.load_target(arm,seed,path,tr)
    assert np.isfinite(pr.numpy()).all() and np.all(pr.numpy()>0)
    assert sha==meta["sha256"] and np.array_equal(np.argmax(pr.numpy(),axis=1),np.argmax(pr.numpy()**.25,axis=1))
    lock=HERE/"target_locks"/f"{arm}_s{seed}.json";lock.parent.mkdir(exist_ok=True)
    rec=dict(arm=arm,seed=seed,target_file=str(target.relative_to(ROOT)),sha256=sha,probabilities_sha256=meta['probabilities_sha256'],
        id_sha256=base.raw_hash(tr['id']),label_sha256=base.raw_hash(tr['y']),input_sha256=base.sha(path),protocol_sha256=base.sha(HERE/'protocol.json'))
    if lock.exists():
        assert read(lock)==rec
    else:base.write_json(lock,rec)
    return rec


def run_path(seed,arm,t):
    if arm=="B_oldKD" and t==1:return REPL/"runs"/f"{arm}_s{seed}"
    return HERE/"runs"/f"T{t}"/f"{arm}_s{seed}"


def one(seed,arm,t):
    proto=read(HERE/"protocol.json")
    assert proto['orchestrator_sha256']==base.sha(Path(__file__))
    rec=teacher_lock(seed,arm,proto)
    run=run_path(seed,arm,t)
    assert not (arm=="B_oldKD" and t==1)
    if (run/"metrics.json").exists():
        meta=read(run/"metrics.json")
        assert meta["target"]["probabilities_sha256"]==rec["probabilities_sha256"] and meta["target"]["sha256"]==rec["sha256"]
        assert base.sha(run/'best.pt')==meta['best_sha256'];return
    sensitivity.train(seed,arm,t)
    meta=read(run/"metrics.json")
    assert meta["target"]["sha256"]==rec["sha256"] and meta["target"]["probabilities_sha256"]==rec["probabilities_sha256"]


def seal():
    out=HERE/"selection_lock.json"
    if out.exists():raise FileExistsError(out)
    proto=read(HERE/'protocol.json');outputs={};choices={}
    for s in SEEDS:
        outputs[str(s)]={};choices[str(s)]={}
        ref=read(run_path(s,"B_oldKD",1)/"metrics.json")
        for a in ARMS:
            by_t={};rec=teacher_lock(s,a,proto)
            for t in TEMPS:
                job=run_path(s,a,t);m=read(job/"metrics.json");hist=read(job/"history.json")
                assert len(hist)==50 and m["steps"]==1600 and m["parameters"]==49308
                assert m["initial_state_sha256"]==ref["initial_state_sha256"] and m["batch_order_sha256"]==ref["batch_order_sha256"]
                assert m['train_ids_sha256']==ref['train_ids_sha256']==rec["id_sha256"] and m["validation_ids_sha256"]==ref["validation_ids_sha256"]
                assert m["target"]["sha256"]==rec["sha256"] and m["target"]["probabilities_sha256"]==rec["probabilities_sha256"]
                assert m["arm"]==a and m["seed"]==s and base.sha(job/"best.pt")==m["best_sha256"]
                sel=sorted(hist,key=lambda x:(-x['macro_f1'],x['ce'],x['epoch']))[0]
                assert sel==m['selection'] and sel['epoch']==m['selected_epoch']
                by_t[str(t)]=dict(checkpoint=str((job/'best.pt').relative_to(ROOT)),sha256=m['best_sha256'],selected_epoch=sel['epoch'],
                    feb_f1=sel['macro_f1'],feb_ce=sel['ce'],target_sha256=rec['sha256'],input_id_sha256=m['train_ids_sha256'],
                    feb_ids_sha256=m['validation_ids_sha256'],initial_state_sha256=m['initial_state_sha256'],batch_order_sha256=m['batch_order_sha256'])
            outputs[str(s)][a]=by_t
            choices[str(s)][a]=min(TEMPS,key=lambda t:(-by_t[str(t)]['feb_f1'],by_t[str(t)]['feb_ce'],by_t[str(t)]['selected_epoch'],t))
    shared={}
    for a in ARMS:
        def priority(t):
            arr=[outputs[str(s)][a][str(t)] for s in SEEDS]
            return (-np.mean([r['feb_f1'] for r in arr]),np.mean([r['feb_ce'] for r in arr]),np.mean([r['selected_epoch'] for r in arr]),t)
        shared[a]=min(TEMPS,key=priority)
    base.write_json(out,dict(utc=now(),protocol_sha256=base.sha(HERE/'protocol.json'),shared_choices=shared,choices=choices,outputs=outputs))
    print("sealed",choices,shared,flush=True)


def queue():
    # 一 worker. Run all available old-M2 targets without waiting for expanded targets.
    for arm,ts in (("B_oldKD",(2,4)),("B_newKD",TEMPS)):
        for seed in SEEDS:
            if arm=="B_newKD":
                path=HERE/'targets'/f's{seed}.npz'
                while not path.is_file():time.sleep(5)
            for t in ts:
                out=HERE/'logs';out.mkdir(exist_ok=True)
                with (out/f'{arm}_s{seed}_T{t}.log').open('w') as f:
                    subseq=[sys.executable,str(Path(__file__)),'fit','--seed',str(seed),'--arm',arm,'--temperature',str(t)]
                    subprocess.run(subseq,stdout=f,stderr=subprocess.STDOUT,check=True)
                print('finished',arm,seed,t,flush=True)
    while not all((run_path(s,'B_oldKD',1)/'metrics.json').is_file() for s in SEEDS):time.sleep(8)
    seal()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","fit","queue","seal"));p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--arm",choices=ARMS);p.add_argument("--temperature",type=int,choices=TEMPS)
    a=p.parse_args()
    if a.stage=="freeze":frozen()
    elif a.stage=="fit":one(a.seed,a.arm,a.temperature)
    elif a.stage=="seal":seal()
    else:queue()
