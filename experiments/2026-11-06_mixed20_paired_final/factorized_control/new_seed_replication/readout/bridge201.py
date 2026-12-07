"""Single matched seed201 CPU-vs-A100 optimization bridge, kept outside new-seed analysis."""
import json
from pathlib import Path

import numpy as np
import torch

from read_new import C, HERE, NEW, MONTHS, TEACHER_FITS, NAMES, arr_sha, dataset, file_sha, forward, get_prediction, m2_model, scores, write_csv, write_json


def bridge():
    seed=201
    cpu_dir=NEW/"teachers/s201"
    cpu=cpu_dir/"best.pt"
    lock=json.loads((cpu_dir/"locked.json").read_text())
    assert lock["seed"]==201 and file_sha(cpu)==lock["best_sha256"]
    old_dir=TEACHER_FITS/"M2_s201_n200"
    old=old_dir/"best.pt"
    om=json.loads((old_dir/"metrics.json").read_text())
    assert om["best_checkpoint_sha256"]==file_sha(old)
    cm=json.loads((cpu_dir/"metrics.json").read_text())
    for k in ("train_ids_sha256","train_labels_sha256","train_input_sha256","validation_ids_sha256",
              "total_epochs","steps_per_epoch","lr","alpha","temperature","bn_statistics_unchanged","source_hashes"):
        assert cm[k]==om[k],k
    cpu_model=m2_model(cpu,seed)
    orig_model=m2_model(old,seed)
    out=HERE/"bridge201"
    out.mkdir(exist_ok=True)
    table=[]
    for tag in ("bridge_feb",*MONTHS):
        x,meta,source=dataset(tag)
        y=meta["y"].astype(np.int32)
        pc=forward(cpu_model,x)
        if tag=="bridge_feb":
            po=forward(orig_model,x)
        else:
            po,rec=get_prediction("M2",seed,tag,meta)
            assert rec["checkpt_sha256"]==file_sha(old)
            probe=np.random.default_rng(201+int(tag)).choice(len(y),1024,replace=False)
            assert np.array_equal(forward(orig_model,x[probe]),po[probe])
        np.savez_compressed(out/f"{tag}.npz",id=meta["id"],y=y,cpu=pc,a100=po)
        ks=[]
        for estimated in (pc,po):
            conf=np.bincount(y*C+estimated,minlength=C*C).reshape(C,C)
            ks.append(scores(conf)*100)
        if tag=="bridge_feb":
            assert abs(ks[0][0]-100*lock["validation_f1"])<1e-8
            assert abs(ks[1][0]-100*lock["a100_bridge"]["feb_f1"])<1e-8
        for j,metric in enumerate(NAMES):
            table.append(dict(seed=201,source=tag,n=len(y),metric=metric,
                cpu=ks[0][j],a100=ks[1][j],cpu_minus_a100_pp=ks[0][j]-ks[1][j],
                predictions_agree_pct=100*float((pc==po).mean()),disagree=int((pc!=po).sum())))
        print("bridge",tag,len(y),flush=True)
    write_csv(out/"scores.csv",table)
    write_json(out/"provenance.json",dict(seed=seed,load_cpu=file_sha(cpu),load_a100=file_sha(old),
        local_lock=file_sha(cpu_dir/"locked.json"),cpu_selected_epoch=lock["selected_epoch"],
        a100_selected_epoch=om["selected_epoch"],cpu_torch=cm["torch_version"],a100_torch=om["torch_version"],
        common_seed_and_training_recipe=True,initial_state_hash_equal=lock["a100_bridge"]["initial_state_hash_equal"],
        note="Compares two fitting executions, not accelerator-isolated effect. Same official fitting recipe and training seed, host/device, libraries and numerics differ. April/May score original authenticated A100 predictions vs actual same-row selected CPU checkpoint. Original checkpoint replay of 1024 randomly selected rows/month 100% matches."))


if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    bridge()
