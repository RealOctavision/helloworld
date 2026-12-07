"""Call the original I_KD_50 implementation; adapt new-seed inputs and output folders only."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NEW=HERE.parent;MAIN=NEW.parent;SOURCE=MAIN/"init_control"
sys.path.insert(0,str(SOURCE))
from train_init import original,train_arm,read,load_compact

SEEDS=tuple(range(206,211))
def freeze():
    assert not (NEW/"lock.json").exists() and not list((NEW/"readout/predictions").glob("*.npy"))
    verified=read(SOURCE/"design_lock.json")
    assert original.sha(SOURCE/"train_init.py")==verified["fit_source_sha256"]
    for n,h in verified["parent_source_sha256"].items():assert original.sha(MAIN/n)==h
    target=HERE/"design_lock.json"
    if target.exists():raise FileExistsError(target)
    original.write(target,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,
        arm="I_KD_50",implementation_sha256=original.sha(SOURCE/"train_init.py"),
        historical_protocol_sha256=original.sha(SOURCE/"PROTOCOL.md"),new_seed_main_design_sha256=original.sha(NEW/"series_design_lock.json"),
        historical_train_lock_sha256=original.sha(SOURCE/"training_lock.json"),supplement_sha256=original.sha(HERE/"PROTOCOL.md"),
        fit_adapter_sha256=original.sha(HERE/"run.py"),inputs=read(NEW/"inputs/manifest.json")["files"],
        declared_before_new_seed_short_lock=True,historical_selection="Earlier April results of the inherited long arm known before this supplementary replication."))
def run(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=read(HERE/"design_lock.json")
    assert seed in d["seeds"] and d["implementation_sha256"]==original.sha(SOURCE/"train_init.py")
    assert original.sha(HERE/"run.py")==d["fit_adapter_sha256"] and d["supplement_sha256"]==original.sha(HERE/"PROTOCOL.md")
    source=NEW/"students"/f"s{seed}"
    marker=source/"done.json"
    while not marker.exists():time.sleep(5)
    short=read(marker);teacher=NEW/"teachers"/f"s{seed}"/"best.pt"
    assert original.sha(teacher)==short["teacher_sha256"]
    initial=source/"D0.pt"
    assert original.sha(initial)==short["outputs"]["D0"]["sha256"]
    xfile=NEW/"inputs"/f"s{seed}.npz";assert original.sha(xfile)==d["inputs"][str(seed)]
    with np.load(xfile) as z: x=torch.from_numpy(z["X"]).float();y=torch.from_numpy(z["y"]).long();ids=z["id"]
    targets=source/"matched_train_logits.npz"
    with np.load(targets) as z:
        assert np.array_equal(ids,z["id"]);logits=torch.from_numpy(z["logits"]).float()
    assert np.array_equal(np.bincount(y.numpy()),np.full(20,200)) and logits.shape==(4000,20)
    valid=original.read_split("google_included20","validation");vx=torch.from_numpy(valid["X"]).float();vy=torch.from_numpy(valid["y"]).long()
    dest=HERE/"runs"/f"s{seed}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").exists():raise FileExistsError(dest)
    result=train_arm("I_KD_50",initial,seed,dest,x,y,logits,vx,vy)
    count=sum(p.numel() for p in load_compact(dest/"I_KD_50.pt").parameters())
    assert count==short["n_params"] and count<=139118 and result["initial_val"]["f1"]==short["outputs"]["D0"]["score"]["f1"]
    original.write(dest/"done.json",dict(seed=seed,n_params=count,teacher_sha256=original.sha(teacher),initial_sha256=original.sha(initial),
        teacher_logits_sha256=original.sha(targets),inputs_sha256=original.sha(xfile),design_sha256=original.sha(HERE/"design_lock.json"),result=result))
def lock():
    rows={};sources={}
    for s in SEEDS:
        dest=HERE/"runs"/f"s{s}";runs=dest/"done.json";r=read(runs);cp=dest/"I_KD_50.pt"
        assert original.sha(cp)==r["result"]["sha256"] and r["design_sha256"]==original.sha(HERE/"design_lock.json")
        for rel,h in [(str(cp.relative_to(HERE)),r["result"]["sha256"]),(str(runs.relative_to(HERE)),original.sha(runs)),
                      (f"../teachers/s{s}/best.pt",r["teacher_sha256"]),(f"../inputs/s{s}.npz",r["inputs_sha256"])]:
            assert original.sha(HERE/rel)==h;sources[rel]=h
        rows[str(s)]=dict(n_params=r["n_params"],epoch=r["result"]["epoch"],feb=r["result"]["selected_val"]["f1"])
    original.write(HERE/"lock.json",dict(seeds=SEEDS,design_sha256=original.sha(HERE/"design_lock.json"),
        frozen_utc=datetime.now(timezone.utc).isoformat(),artifacts=sources,per_seed=rows))
def orchestrate():
    for s in SEEDS:
        if not (HERE/"runs"/f"s{s}"/"done.json").exists():subprocess.run([sys.executable,str(HERE/"run.py"),"--seed",str(s)],check=True)
        print("frozen I_KD_50",s,flush=True)
    lock()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--freeze",action="store_true");p.add_argument("--run",action="store_true");p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.freeze:freeze()
    if a.seed:run(a.seed)
    if a.run:orchestrate()
