"""Recheck February-only selection and the loaded standalone weights before interpreting scores."""
import csv
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from teacher import HERE,ROOT,SCHOOL,read_split,frozen_config,digest,write_json
from training import logits_for, metrics, selection_key
from models import make_model
sys.path.insert(0,str(HERE.parent))
from fit import val as student_validation
from factor_model import load_compact

def run():
    lock=json.loads((HERE/"lock.json").read_text())
    assert all(digest(HERE/k)==v for k,v in lock["artifacts"].items())
    assert digest(HERE/"series_design_lock.json")==lock["series_design_sha256"]
    source=json.loads((HERE/"series_design_lock.json").read_text())
    assert all(digest(ROOT/k)==v for k,v in source["sha256"].items())
    cfg,policy=frozen_config();co=policy["cohort"]
    valid=read_split(co,"validation");x=torch.from_numpy(valid["X"]).float();y=torch.from_numpy(valid["y"]).long()
    cpu201=HERE/"teachers/s201"
    archived,=(SCHOOL/"main_recovered").glob("training_*/extracted/main_training/runtime.json")
    original=json.loads(archived.read_text())
    for k,sha in original["source_hashes"].items():assert digest(SCHOOL/k)==sha
    records=[];pred_count=0
    torch.backends.nnpack.set_flags(False);torch.set_num_interop_threads(1)
    for seed in (201,*range(206,211)):
        torch.set_num_threads(2)
        directory=HERE/"teachers"/f"s{seed}"
        meta=json.loads((directory/"metrics.json").read_text())
        ref=json.loads((directory/"locked.json").read_text())
        assert ref["best_sha256"]==digest(directory/"best.pt")
        hist=meta["history"];assert [r["epoch"] for r in hist]==list(range(1,51)) and hist[-1]["updates"]==1600
        assert ref["selected_epoch"]==max(hist,key=lambda h:selection_key(h["validation"],h["epoch"]))["epoch"]
        model=make_model("M2",20,seed,cfg,load_pretrained=False)
        cp=torch.load(directory/"best.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(cp["model"],strict=True);model.eval()
        assert sum(p.numel() for p in model.parameters())==695593==meta["parameters"]
        out=logits_for(model,valid["X"],torch.device("cpu")).softmax(1).numpy()
        with np.load(directory/"validation_predictions.npz") as z:
            assert np.array_equal(z["id"],valid["id"]) and np.array_equal(z["y"],valid["y"])
            assert np.array_equal(out.argmax(1),z["probabilities"].argmax(1))
            maxerr=float(abs(out-z["probabilities"]).max())
        assert maxerr<1e-5 and abs(metrics(valid["y"],out,20)["macro_f1"]-ref["validation_f1"])<1e-12
        pred_count+=len(y)
        records.append(dict(seed=seed,name="M2",n_params=meta["parameters"],params_ratio=1,
            selected_epoch=ref["selected_epoch"],validation_f1_pct=100*ref["validation_f1"],updates=1600,
            artifact_sha256=ref["best_sha256"],matching_teacher_sha256="",cpu_training_seconds=ref["end_unix"]-ref["start_unix"]))
        if seed==201:continue
        torch.set_num_threads(1)
        folder=HERE/"students"/f"s{seed}"
        meta=json.loads((folder/"done.json").read_text());s=meta["outputs"]["D_KD"]
        assert digest(folder/"D_KD.pt")==s["sha256"] and meta["teacher_sha256"]==ref["best_sha256"]
        hist=json.loads((folder/"D_KD_val.json").read_text())
        assert [r["epoch"] for r in hist]==list(range(21))
        assert s["epoch"]==max(hist,key=lambda h:(h["f1"],-h["ce"],-h["epoch"]))["epoch"]
        model=load_compact(folder/"D_KD.pt");got=student_validation(model,x,y)
        assert all(abs(got[k]-s["score"][k])<1e-7 for k in ("f1","ce","acc"))
        params=sum(p.numel() for p in model.parameters());assert params<=139118
        records.append(dict(seed=seed,name="D_KD",n_params=params,params_ratio=695593/params,selected_epoch=s["epoch"],
            validation_f1_pct=100*got["f1"],updates=640,artifact_sha256=s["sha256"],matching_teacher_sha256=ref["best_sha256"],
            cpu_training_seconds=meta["seconds"]))
        pred_count+=len(y)
    with (HERE/"fit_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write_json(HERE/"training_verification.json",dict(teachers_verified=6,students_verified=5,validation_rows_by_replayed_model=len(y),
        cumulative_validation_predictions=pred_count,all_original_school_file_hashes_match_a100_runtime=True,
        cpu_bridge=json.loads((cpu201/"locked.json").read_text())["a100_bridge"],
        original_software={k:original[k] for k in ("device","python","packages","precision","cuda")},
        cpu_software=dict(platform=platform.platform(),python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ("torch","numpy","cesnet-models")}),
        integrity="Independent model reload & epoch reselection from the saved histories. New teacher/student seeds 206–210 only; CPU201 is a separate bridge."))
if __name__=="__main__":run()
