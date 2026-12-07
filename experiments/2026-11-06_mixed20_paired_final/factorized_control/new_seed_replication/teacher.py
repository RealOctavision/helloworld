"""Use the unmodified school M2 fitting code on the local CPU."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
SCHOOL=ROOT/"experiments/2026-10-30_midterm_restart"
sys.path.insert(0,str(SCHOOL))
from colab_main import frozen_config
from data import read_split,digest,write_json
from training import fit_network,hash_bytes


def run(seed):
    cohort="google_included20";cfg,frozen=frozen_config()
    assert cfg["training"]["cpu_threads"]==2 and frozen["selected"]["M2"]==.0001
    assert digest(ROOT/cfg["pretrained_checkpoint"])==cfg["pretrained_sha256"]
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    if seed==201:
        train=read_split(cohort,"main_seed201",200)
    else:
        manifest=json.loads((HERE/"inputs/manifest.json").read_text())
        path=HERE/"inputs"/f"s{seed}.npz"
        assert digest(path)==manifest["files"][str(seed)]
        with np.load(path) as d:train=dict(d)
    val=read_split(cohort,"validation")
    target=HERE/"teachers"/f"s{seed}"
    if (target/"metrics.json").exists():raise FileExistsError(target)
    start=time.time()
    model,metadata=fit_network("M2",train,val,cfg,target,cohort,seed,200,frozen["selected"]["M2"],frozen["epochs"],device="cpu",
        alpha=0.,temperature=1,phase="main",time_limit=6500,resume_from=target/"last.pt" if (target/"last.pt").exists() else None)
    assert metadata["completed_epochs"]==50 and metadata["parameters"]==695593 and metadata["bn_statistics_unchanged"]
    result=dict(seed=seed,start_unix=start,end_unix=time.time(),cpu_threads=2,device="cpu",initial_state_sha256=metadata["initial_state_sha256"],
        best_sha256=digest(target/"best.pt"),selected_epoch=metadata["selected_epoch"],validation_f1=metadata["validation"]["macro_f1"],
        train_sha256=hash_bytes(train["X"]),train_ids_sha256=hash_bytes(train["id"]),frozen_settings=digest(SCHOOL/"main_frozen.json"))
    if seed==201:
        orig,=(SCHOOL/"main_recovered").glob("training_*/extracted/main_training/fits/M2_s201_n200/metrics.json")
        old=json.loads(orig.read_text())
        for k in ("train_ids_sha256","train_labels_sha256","train_input_sha256","validation_ids_sha256","total_epochs","steps_per_epoch","lr","alpha","temperature","bn_statistics_unchanged","source_hashes"):
            assert old[k]==metadata[k],k
        result["a100_bridge"]=dict(feb_f1=old["validation"]["macro_f1"],epoch=old["selected_epoch"],device=old["device_name"],
            initial_state_hash_equal=metadata["initial_state_sha256"]==old["initial_state_sha256"],
            old_hash=old["initial_state_sha256"],torch=old["torch_version"],local_torch=str(torch.__version__),delta_cpu_minus_a100_pp=100*(metadata["validation"]["macro_f1"]-old["validation"]["macro_f1"]))
    write_json(target/"locked.json",result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("seed",type=int,choices=[201,206,207,208,209,210]);run(p.parse_args().seed)
