"""Replay all February selections and independently retrain one fixed January seed."""
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

import fit
from factor_model import load_compact

HERE=Path(__file__).resolve().parent
ARMS=("D0","D_CE","D_KD")


def run():
    # fit.run configures intra/inter-op settings in this clean process.
    seed=201
    check=[]
    with tempfile.TemporaryDirectory(prefix="four_stage_4k_") as tmp:
        fit.HERE=Path(tmp)
        for file in ("PROTOCOL.md","fit.py","factor_model.py"):
            shutil.copy2(HERE/file,fit.HERE/file)
        fit.run(seed)
        retrained=fit.HERE/"runs"/f"s{seed}"
        expected=HERE/"runs"/f"s{seed}"
        for arm in ARMS:
            old=torch.load(expected/f"{arm}.pt",map_location="cpu",weights_only=True)
            new=torch.load(retrained/f"{arm}.pt",map_location="cpu",weights_only=True)
            assert old["epoch"]==new["epoch"] and old["ranks"]==new["ranks"]
            assert set(old["model"])==set(new["model"])
            errors=[(old["model"][k]-new["model"][k]).abs().max().item() for k in old["model"]]
            assert max(errors)==0
            check.append(dict(seed=seed,arm=arm,trained_states=len(errors),max_abs_tensor_error=max(errors),
                selected_epoch=new["epoch"],ranks_identical=True,artifact_bytes_identical=fit.sha(expected/f"{arm}.pt")==fit.sha(retrained/f"{arm}.pt")))
        fit.HERE=HERE
    valid=fit.read_split("google_included20","validation")
    x=torch.from_numpy(valid["X"]).float();y=torch.from_numpy(valid["y"]).long()
    valchecks=[]
    for seed in range(201,206):
        folder=HERE/"runs"/f"s{seed}"
        records=json.loads((folder/"done.json").read_text())["outputs"]
        for arm in ARMS:
            cp=folder/f"{arm}.pt"
            loaded=load_compact(cp)
            scores=fit.val(loaded,x,y)
            old=records[arm]["score"]
            error=max(abs(scores[k]-old[k]) for k in ("f1","ce","acc"))
            assert error<1e-7
            valchecks.append(dict(seed=seed,arm=arm,checkpoint=fit.sha(cp),metric_max_abs_error=error))
    fit.write(HERE/"reproducibility.json",dict(full_retraining=check,all_15_february_score_replay=valchecks,
        rows_february=len(y),note="Same machine & software; full from-January retraining is seed 201 only."))
if __name__=="__main__":run()
