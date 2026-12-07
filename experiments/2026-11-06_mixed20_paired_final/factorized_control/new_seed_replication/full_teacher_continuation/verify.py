"""Independently verify final teacher continuation fits, retained state, and three readouts."""
import argparse
import csv
import sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from fit_final import ARM, HERE, NEW, OLDER, SEEDS, original, read, load_full, make, buffer_hash

def fits():
    lock=read(HERE/"training_lock.json");design=read(HERE/"design_lock.json")
    assert all(original.sha(original.ROOT/p)==h for p,h in design["source_sha256"].items())
    valid=original.read_split("google_included20","validation")
    vx=torch.from_numpy(valid["X"]).float();vy=torch.from_numpy(valid["y"]).long()
    rows=[]
    for seed in SEEDS:
        folder=HERE/"runs"/f"s{seed}";ref=lock["outputs"][str(seed)]
        src=NEW/"teachers"/f"s{seed}"/"best.pt";cp=folder/f"{ARM}.pt"
        assert original.sha(src)==design["parents"][str(seed)]["M2"]==ref["source_M2_sha256"]
        assert original.sha(cp)==ref["sha256"] and original.sha(NEW/"long_control/runs"/f"s{seed}"/"I_KD_50.pt")==ref["comparison_state_sha256"]
        old=make(seed);old.load_state_dict(torch.load(src,map_location="cpu",weights_only=True)["model"]);new=load_full(cp)
        assert buffer_hash(old)==buffer_hash(new)==ref["buffer_sha256"]
        history=read(folder/"val_history.json")
        assert [x["epoch"] for x in history]==list(range(51)) and ref["steps"]==1600
        selected=max(history,key=lambda x:(x["f1"],-x["ce"],-x["epoch"]))
        replay=original.val(new,vx,vy)
        assert ref["epoch"]==selected["epoch"] and all(abs(replay[k]-selected[k])<1e-7 for k in ("f1","ce","acc"))
        count=sum(t.numel() for t in new.parameters())
        assert count==695593 and ref["batch_indices_sha256"]==design["parents"][str(seed)]["order_sha256"]
        changes=sum(not torch.equal(p,q) for p,q in zip(old.parameters(),new.parameters(),strict=True))
        rows.append(dict(seed=seed,params=count,selected_checkpoint_sha256=ref["sha256"],updates=ref["steps"],
            selected_epoch=selected["epoch"],initial_feb_pct=100*history[0]["f1"],selected_feb_pct=100*selected["f1"],
            changed_learned_tensors=changes,learned_tensors=sum(1 for p in new.parameters()),
            source_logit_spot_max_ae=ref["cached_logit_spot_max_abs"],all_buffers_equal=True,matched_long_student_batch_order=True,
            measured_fit_seconds=ref["seconds"]))
    with (HERE/"fit_verification.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def metrics():
    sys.path.insert(0,str(NEW/"readout"))
    from read_new import dataset
    directory=HERE/"readout"
    with (directory/"per_seed.csv").open() as f:table=list(csv.DictReader(f))
    with (directory/"kpi.csv").open() as f:kpis=list(csv.DictReader(f))
    assert len(kpis)==60 and len(table)==90
    cells=[r for r in table if r["arm"]==ARM]
    largest=0.
    for tag in ("202504","202505","S_May"):
        _,meta,_=dataset(tag)
        all_y=meta["y"].astype(int);weights=meta.get("weight",np.ones(len(all_y)))
        clean=np.load(NEW/"readout"/f"clean_{tag}.npy")
        for row in (r for r in cells if r["source"]==tag):
            mask=clean if row["split"]=="fit_val_clean" else np.ones(len(all_y),bool)
            y=all_y[mask];w=weights[mask]
            p=np.load(directory/"predictions"/f"{ARM}_s{row['seed']}_{tag}.npy")[mask]
            uniform=w/np.bincount(y,weights=w,minlength=20)[y]
            scores=100*np.array([f1_score(y,p,average="macro",sample_weight=w),
                f1_score(y,p,average="macro",sample_weight=uniform),accuracy_score(y,p,sample_weight=w)])
            err=float(abs(scores-[float(row[k]) for k in ("natural_f1","uniform_f1","accuracy")]).max())
            assert err<1e-8
            largest=max(largest,err)
    for row in kpis:
        gap=float(row["teacher"])-float(row["student"]); ratio=695593/int(row["params"])
        assert abs(gap-float(row["gap_pp"]))<1e-10 and abs(ratio-float(row["ratio"]))<1e-10
        assert (row["pass_both"]=="True")==(gap<=2 and ratio>=5)
    original.write(HERE/"final_verification.json",dict(final_teacher_cells=len(cells),
        sklearn_scores_checked=len(cells)*3,max_abs_difference_pp=largest,both_comparator_kpi_rows_recalculated=len(kpis),
        previously_checked_M2_and_I_KD_50=original.sha(NEW/"readout_verification.json"),frozen_before_readout=read(HERE/"training_lock.json")["utc"]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["fits","metrics"]);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    fits() if a.mode=="fits" else metrics()
