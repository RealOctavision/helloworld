"""One post-hoc source-logit intervention in the existing long compact student."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
FAC=HERE.parent
INIT=FAC/"init_control"
NEW=FAC/"new_seed_replication"
sys.path.insert(0,str(INIT))
from train_init import train_arm, state_hash
sys.path.insert(0,str(INIT/"full_teacher_continuation"))
from train_full import load_full
sys.path.insert(0,str(FAC))
import fit as original
from factor_model import load_compact

SEEDS=tuple(range(201,211))
ARM="I_contTeacher_KD_50"
sha=original.sha
def read(path):return json.loads(path.read_text())
def utc():return datetime.now(timezone.utc).isoformat()
def filenames(s):
    first=s<=205
    strict_parent=INIT if first else NEW
    oldstudent=INIT if first else NEW/"long_control"
    src=original.INPUTS/f"google_included20_s{s}.npz" if first else NEW/"inputs"/f"s{s}.npz"
    return dict(train=src,old_logits=src if first else NEW/"students"/f"s{s}/matched_train_logits.npz",
       strong=strict_parent/"full_teacher_continuation/runs"/f"s{s}/M2_KD_50.pt",
       strong_lock=strict_parent/"full_teacher_continuation/training_lock.json",
       teacher=original.CPROOT/f"M2_s{s}_n200/best.pt" if first else NEW/"teachers"/f"s{s}/best.pt",
       init=(FAC/"runs" if first else NEW/"students")/f"s{s}/D0.pt",
       calibration=(FAC/"runs" if first else NEW/"students")/f"s{s}/calibration.json",
       ref=oldstudent/"runs"/f"s{s}/I_KD_50.pt",ref_detail=oldstudent/"runs"/f"s{s}/done.json",
       ref_lock=INIT/"training_lock.json" if first else NEW/"long_control/lock.json")

def ref_record(s, paths):
    d=read(paths["ref_detail"])
    return d["outputs"]["I_KD_50"] if s<=205 else d["result"]

def freeze():
    dest=HERE/"design_lock.json"
    if dest.exists(): raise FileExistsError(dest)
    files=[HERE/"PROTOCOL.md",Path(__file__),INIT/"train_init.py",INIT/"full_teacher_continuation/train_full.py",FAC/"factor_model.py",FAC/"fit.py",original.SCHOOL/"models.py"]
    refs={}
    for s in SEEDS:
        paths=filenames(s)
        hashes={k:sha(v) for k,v in paths.items()}
        strong=read(paths["strong_lock"])["outputs"][str(s)]
        ref=ref_record(s,paths)
        assert ref["initial_sha256"]==hashes["init"] and ref["sha256"]==hashes["ref"]
        assert strong["sha256"]==hashes["strong"] and strong["source_M2_sha256"]==hashes["teacher"]
        assert strong["comparison_state_sha256"]==hashes["ref"]
        assert strong["batch_indices_sha256"]==ref["batch_indices_sha256"] and strong["steps"]==ref["steps"]==1600
        active_ref=read(paths["ref_lock"])
        frozen_old=active_ref["outputs"][str(s)]["I_KD_50"]["sha256"] if s<=205 else active_ref["artifacts"][f"runs/s{s}/I_KD_50.pt"]
        assert frozen_old==hashes["ref"]
        refs[str(s)]={k:dict(path=str(v.relative_to(original.ROOT)),sha256=hashes[k]) for k,v in paths.items()}
    val=original.SCHOOL/"prepared/google_included20/validation.npz"
    original.write(dest,dict(utc=utc(),seeds=SEEDS,arm=ARM,cohorts=[[201,202,203,204,205],[206,207,208,209,210]],
      source_sha256={str(f.relative_to(original.ROOT)):sha(f) for f in files},references=refs,
      validation_sha256=sha(val),validation_path=str(val.relative_to(original.ROOT)),
      changes="Only same-seed M2->M2_KD_50 in-sample 4000 fit-row soft logits. Exact source train_arm and same original D0."))

def checked(s):
    design=read(HERE/"design_lock.json")
    paths=filenames(s)
    assert all(sha(original.ROOT/k)==v for k,v in design["source_sha256"].items())
    assert all(sha(v)==design["references"][str(s)][k]["sha256"] for k,v in paths.items())
    return paths

def train_rows(s,paths):
    with np.load(paths["train"]) as f:train={k:f[k] for k in ("id","X","y")}
    with np.load(paths["old_logits"]) as f:
        assert np.array_equal(f["id"],train["id"])
        old=f["teacher_logits" if s<=205 else "logits"]
    assert old.shape==(4000,20) and np.isfinite(old).all()
    assert len(np.unique(train["id"]))==4000 and np.all(np.bincount(train["y"],minlength=20)==200)
    if s<=205:
        original_train=original.read_split("google_included20",f"main_seed{s}",200)
        assert all(np.array_equal(v,original_train[k]) for k,v in train.items())
    assert original.arrsha(train["id"])==read(paths["calibration"])["train_ids_sha256"]
    return train,old

@torch.inference_mode()
def generate():
    if (HERE/"target_lock.json").exists():raise FileExistsError("targets already locked")
    targetdir=HERE/"targets";targetdir.mkdir(exist_ok=True)
    outputs={};profiles=[]
    for s in SEEDS:
        paths=checked(s)
        tr,old=train_rows(s,paths)
        x=torch.from_numpy(tr["X"]).float();y=torch.from_numpy(tr["y"]).long()
        old_m=original.make_model("M2",20,s,original.load_config(),load_pretrained=False)
        old_m.load_state_dict(torch.load(paths["teacher"],map_location="cpu",weights_only=True)["model"]);old_m.eval()
        strong_m=load_full(paths["strong"])
        old_local=torch.cat([old_m(chunk) for chunk in x.split(96)])
        z=torch.cat([strong_m(chunk) for chunk in x.split(96)])
        actual_old=torch.from_numpy(old).float()
        error=(actual_old-old_local).abs().max().item();assert error<.01
        # Cross-check first/middle/last permuted examples with a different forward grouping.
        ix=np.random.default_rng(20261107+s).choice(4000,83,replace=False)
        new_err=(z[ix]-strong_m(x[ix])).abs().max().item();assert new_err<.01
        assert z.shape==(4000,20) and z.isfinite().all()
        dest=targetdir/f"s{s}.npz";tmp=dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:np.savez_compressed(stream,id=tr["id"],y=tr["y"],logits=z.numpy())
        tmp.replace(dest)
        for kind,logits in (("M2",actual_old),("M2_KD_50",z)):
            row=dict(seed=s,cohort="201-205" if s<=205 else "206-210",teacher=kind,rows=4000,
                top1_accuracy_pct=100*float((logits.argmax(1)==y).double().mean()))
            for temp in (1,2):
                q=(logits/temp).softmax(1).double()
                assert torch.isfinite(q).all()
                row[f"mean_true_probability_T{temp}"]=float(q[torch.arange(4000),y].mean())
                row[f"mean_entropy_nats_T{temp}"]=float((-q*q.clamp_min(1e-30).log()).sum(1).mean())
                row[f"mean_top_probability_T{temp}"]=float(q.max(1).values.mean())
            profiles.append(row)
        outputs[str(s)]=dict(file_sha256=sha(dest),ids_sha256=original.arrsha(tr["id"]),X_sha256=original.arrsha(tr["X"]),
            labels_sha256=original.arrsha(tr["y"]),logits_sha256=original.arrsha(z.numpy()),
            old_teacher=sha(paths["teacher"]),new_teacher=sha(paths["strong"]),old_logits_file=sha(paths["old_logits"]),
            old_allrows_replay_maxerr=error,new_regrouped_rows_maxerr=new_err,
            old_replay_argmax_diff=int((actual_old.argmax(1)!=old_local.argmax(1)).sum()),
            teachers_top1_disagree=int((z.argmax(1)!=actual_old.argmax(1)).sum()),
            avg_T2_total_variation=float(((z/2).softmax(1)-(actual_old/2).softmax(1)).abs().sum(1).mean()/2))
        print("targets",s,flush=True)
    with (HERE/"target_profiles.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(profiles[0]));w.writeheader();w.writerows(profiles)
    original.write(HERE/"target_lock.json",dict(design_sha256=sha(HERE/"design_lock.json"),outputs=outputs,
       profile_sha256=sha(HERE/"target_profiles.csv"),frozen_before_training_utc=utc()))

def fit(s):
    paths=checked(s);ref=ref_record(s,paths)
    target=read(HERE/"target_lock.json");assert target["design_sha256"]==sha(HERE/"design_lock.json")
    t=target["outputs"][str(s)];src=HERE/"targets"/f"s{s}.npz";assert sha(src)==t["file_sha256"]
    tr,old=train_rows(s,paths)
    with np.load(src) as f:
        assert np.array_equal(f["id"],tr["id"]) and np.array_equal(f["y"],tr["y"])
        logits=torch.from_numpy(f["logits"]).float()
    assert original.arrsha(logits.numpy())==t["logits_sha256"]
    va=original.read_split("google_included20","validation")
    design=read(HERE/"design_lock.json")
    assert sha(original.ROOT/design["validation_path"])==design["validation_sha256"]
    assert original.arrsha(va["id"])==read(paths["calibration"])["validation_ids_sha256"]
    x=torch.from_numpy(tr["X"]).float();y=torch.from_numpy(tr["y"]).long()
    vx=torch.from_numpy(va["X"]).float();vy=torch.from_numpy(va["y"]).long()
    dest=HERE/"runs"/f"s{s}";dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").exists():raise FileExistsError(dest)
    result=train_arm(ARM,paths["init"],s,dest,x,y,logits,vx,vy)
    for key in ("initial_sha256","initial_val","steps","batch_indices_sha256","epochs","learning_rate","warmup"):
        assert ref[key]==result[key],(s,key)
    m=load_compact(dest/f"{ARM}.pt");params=sum(p.numel() for p in m.parameters())
    assert params==sum(p.numel() for p in load_compact(paths["ref"]).parameters())<=139118
    result.update(seed=s,params=params,checkpoint=f"runs/s{s}/{ARM}.pt",initial_tensor_state=state_hash(load_compact(paths["init"])),
       frozen_reference_sha256=sha(paths["ref"]),raw_input_sha256=original.arrsha(tr["X"]),ids_sha256=original.arrsha(tr["id"]),
       target_file_sha256=sha(src),target_logits_sha256=t["logits_sha256"],soft_teacher_sha256=sha(paths["strong"]),
       selection="February F1, CE, earlier, epoch 0 through 50, state reloaded against score",target_lock_sha256=sha(HERE/"target_lock.json"),
       design_sha256=sha(HERE/"design_lock.json"))
    original.write(dest/"done.json",result)
    print("fit",s,result["epoch"],result["selected_val"]["f1"],flush=True)

def seal():
    outputs={}
    for s in SEEDS:
        r=read(HERE/"runs"/f"s{s}/done.json")
        assert r["design_sha256"]==sha(HERE/"design_lock.json") and r["target_lock_sha256"]==sha(HERE/"target_lock.json")
        assert sha(HERE/r["checkpoint"])==r["sha256"] and r["arm"]==ARM and r["seed"]==s
        outputs[str(s)]=r
    original.write(HERE/"training_lock.json",dict(utc=utc(),design_sha256=sha(HERE/"design_lock.json"),
        target_lock_sha256=sha(HERE/"target_lock.json"),outputs=outputs,separate_cohorts=["201-205","206-210"]))
def one(s):
    if (HERE/f"runs/s{s}/done.json").exists():return
    with (HERE/f"fit_s{s}.log").open("a") as f:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"fit","--seed",str(s)],check=True,stdout=f,stderr=subprocess.STDOUT)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("freeze","targets","fit","queue","seal"));p.add_argument("--seed",type=int,choices=SEEDS)
    args=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32);torch.backends.nnpack.set_flags(False)
    if args.action=="freeze":freeze()
    elif args.action=="targets":generate()
    elif args.action=="seal":seal()
    elif args.action=="fit":fit(args.seed)
    else:
        with ThreadPoolExecutor(3) as pool:list(pool.map(one,SEEDS))
        seal()
