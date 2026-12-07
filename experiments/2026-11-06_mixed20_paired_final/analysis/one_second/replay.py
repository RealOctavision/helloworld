"""A fixed, finite-time prefix replay of completed checkpoints. No fitting."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
for sub in ("evaluation","training","pretrained_control","factorized_control"):
    sys.path.insert(0,str(EXP/sub))
from factor_model import load_compact
from public_prefix import load_prefix_run
from model import load_run
from readout import MONTHS, PREP, SCHOOL, SEEDS, TEACHER_FITS, arr_sha, file_sha, full_meta, get_prediction, write_json
from summarize import NAMES, scores, write_csv
sys.path.insert(0,str(SCHOOL))
from models import make_model

ARMS = ("M2","B_oldKD","P_publicOldKD","D_KD")
PRED = HERE / "predictions"
PARAMS = {"M2":695593,"B_oldKD":49308,"P_publicOldKD":85096}


def prefix(x):
    if x.dtype != np.int32 or x.ndim != 3 or x.shape[1:] != (3,30):
        raise ValueError("Expected canonical int32 [N,3,30]")
    ipt, direction = x[:,0], x[:,1]
    valid = direction != 0
    lengths = valid.sum(1)
    assert np.all((direction>=-1)&(direction<=1)) and np.all(lengths>=1)
    assert np.array_equal(valid,np.arange(30)[None,:]<lengths[:,None])
    assert not ipt[:,0].any() and ipt.min()>=0 and not x.transpose(0,2,1)[~valid].any()
    age = ipt.cumsum(axis=1,dtype=np.int64)
    keep = (age<=1000) & valid
    n = keep.sum(1)
    assert np.array_equal(keep,np.arange(30)[None,:]<n[:,None]) and n.min()>=1
    result = np.where(keep[:,None,:],x,0)
    assert not result.transpose(0,2,1)[~keep].any()
    assert np.array_equal(result.transpose(0,2,1)[keep],x.transpose(0,2,1)[keep])
    cutoff = (n != lengths)
    wait = np.where(n==30,age[:,29],1000)
    assert wait.max()<=1000
    stats = dict(n=len(x), cropped_rows=int(cutoff.sum()),cropped_pct=100*float(cutoff.mean()),
        original_packets=int(lengths.sum()),retained_packets=int(n.sum()),min_retained=int(n.min()),
        exactly_1000ms_packet_rows=int(((age==1000)&valid).any(1).sum()),
        thirty_available_by_deadline=int((n==30).sum()), timer_required_rows=int((n<30).sum()),
        timer_required_pct=100*float((n<30).mean()), modeled_stop_p50_ms=float(np.median(wait)),
        modeled_stop_p95_ms=float(np.quantile(wait,.95)), packets_retained_mean=float(n.mean()))
    return result,cutoff,stats


def weights(arm,seed):
    if arm == "M2": return TEACHER_FITS/f"M2_s{seed}_n200/best.pt"
    if arm == "B_oldKD": return EXP/"training/runs"/f"{arm}_s{seed}/best.pt"
    if arm == "P_publicOldKD": return EXP/"pretrained_control/runs"/f"{arm}_s{seed}/best.pt"
    return EXP/"factorized_control/runs"/f"s{seed}/D_KD.pt"


def model_for(arm,seed):
    cp=weights(arm,seed)
    if arm=="M2":
        cfg=json.loads((SCHOOL/"config.json").read_text())
        m=make_model("M2",20,seed,cfg,load_pretrained=False)
        m.load_state_dict(torch.load(cp,weights_only=True,map_location="cpu")["model"])
        return m.eval()
    if arm=="B_oldKD": return load_run(cp.parent)
    if arm=="P_publicOldKD": return load_prefix_run(cp.parent)
    return load_compact(cp)


def freeze():
    protocol_path=HERE/"protocol.json"
    if protocol_path.exists(): raise FileExistsError(protocol_path)
    # At +1,000ms a packet is retained; at +1,001ms a packet and its suffix are zeroed.
    sample=np.zeros((3,3,30),dtype="i4")
    sample[:,1,:4]=1
    sample[:,2,:4]=100
    sample[:,0,:4]=[[0,500,500,1],[0,1001,0,0],[0,0,0,0]]
    cropped,changed,stats=prefix(sample)
    assert np.array_equal((cropped[:,1]!=0).sum(1),[3,1,4])
    assert np.array_equal(changed,[True,True,False])
    assert stats["timer_required_rows"]==3
    hashes={f"{a}_s{s}":file_sha(weights(a,s)) for a in ARMS for s in SEEDS}
    write_json(protocol_path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),arms=ARMS,
        seeds=SEEDS,months=MONTHS,budget_ms=1000,code_sha256=file_sha(HERE/"replay.py"),
        source_sha256={m:file_sha(PREP/f"evaluation_{m}.npz") for m in MONTHS},
        checkpoints_sha256=hashes,
        policy="First packet at 0; keep real packets with cumulative integer IPT <=1000ms, up to 30; zero all channels thereafter, without altering retained intervals. At 30 packets emit; otherwise the timer fires at 1000ms even if the last stored packet was earlier. No flow completion oracle, refit, recalibration or model selection.",
        plan="Run 4 frozen models x 5 seeds on same official rows, general Macro-F1, uniform F1 and accuracy, compare same checkpoint full vs cropped and same cutoff M2 vs student (<=2pp gap; >=5 parameter ratio). Reuse authenticated original predictions only for unchanged input, paired same-model checks on random unchanged and changed originals; replay changed prefixes. Report model-only CPU batch-1 timing separately from simulated wait. This experiment is post hoc, not a change to school scoring."))


def locked():
    p=json.loads((HERE/"protocol.json").read_text())
    assert p["code_sha256"]==file_sha(HERE/"replay.py")
    return p


def official_pred(arm,seed,month,meta,cp_sha):
    if arm in ("M2","B_oldKD"):
        pred,rec=get_prediction(arm,seed,month,meta)
        assert cp_sha==rec["checkpt_sha256"]
        return pred
    path=EXP/("pretrained_control" if arm=="P_publicOldKD" else "factorized_control")/"predictions"/f"{arm}_s{seed}_{month}"
    r=json.loads(path.with_suffix(".json").read_text())
    keys=(("checkpoint_sha256","prediction_sha256","id_sha256","y_sha256") if arm=="P_publicOldKD" else
          ("sha256","pred_sha256","ordered_ids_sha256","ordered_labels_sha256"))
    assert cp_sha==r[keys[0]] and file_sha(path.with_suffix(".npy"))==r[keys[1]]
    assert arr_sha(meta["id"])==r[keys[2]] and arr_sha(meta["y"])==r[keys[3]]
    return np.load(path.with_suffix(".npy"))


@torch.inference_mode()
def predict_all(model,x):
    pred=np.empty(len(x),dtype=np.uint8)
    for i in range(0,len(x),96):
        z=model(torch.from_numpy(x[i:i+96]).float())
        assert torch.isfinite(z).all() and z.shape[1]==20
        pred[i:i+len(z)] = z.argmax(1).numpy()
    return pred


@torch.inference_mode()
def predict(seed):
    p=locked()
    PRED.mkdir(exist_ok=True)
    for month in MONTHS:
        meta=full_meta(month)
        source=PREP/f"evaluation_{month}.npz"
        assert file_sha(source)==p["source_sha256"][month]
        with np.load(source) as f:
            x=f["X"]
        truncated,changed,stats=prefix(x)
        ix=np.flatnonzero(changed)
        rng=np.random.default_rng(1000+seed)
        # Covers both populations without relying on other arms' official predictions.
        probe=np.r_[rng.choice(ix,256,replace=False),rng.choice(np.flatnonzero(~changed),256,replace=False)]
        for arm in ARMS:
            key=f"{arm}_s{seed}"
            cp_sha=p["checkpoints_sha256"][key]
            assert cp_sha==file_sha(weights(arm,seed))
            model=model_for(arm,seed)
            dest=PRED/f"{key}_{month}.npz"
            rec=PRED/f"{key}_{month}.json"
            if rec.exists():
                cached=json.loads(rec.read_text())
                assert file_sha(dest)==cached["prediction_sha256"] and cached["checkpoint_sha256"]==cp_sha
                continue
            start=time.monotonic()
            clipped=predict_all(model,truncated[ix])
            probe_full=predict_all(model,x[probe])
            tmp=dest.with_suffix(".tmp")
            with tmp.open("wb") as o:
                np.savez_compressed(o,changed_rows=ix,changed_prediction=clipped,
                    probe_rows=probe,probe_original_prediction=probe_full)
            tmp.replace(dest)
            write_json(rec,dict(checkpoint_sha256=cp_sha,protocol_sha256=file_sha(HERE/"protocol.json"),
                crop=stats,source_sha256=p["source_sha256"][month],full_id_sha256=arr_sha(meta["id"]),
                full_y_sha256=arr_sha(meta["y"]),prediction_sha256=file_sha(dest),
                params=sum(q.numel() for q in model.parameters()),seconds=time.monotonic()-start))
            print(key,month,len(ix),flush=True)


def summary():
    p=locked()
    rows,cohorts,kpis=[],[],[]
    for month in MONTHS:
        meta=full_meta(month)
        y=meta["y"].astype(np.int32)
        with np.load(PREP/f"evaluation_{month}.npz") as f:
            x=f["X"]
        _,changed,stats=prefix(x)
        cohorts.append(dict(month=month,**stats))
        for seed in SEEDS:
            z_by_arm={}
            for arm in ARMS:
                name=f"{arm}_s{seed}_{month}"
                dest=PRED/(name+".npz")
                rec=json.loads((PRED/(name+".json")).read_text())
                cp=p["checkpoints_sha256"][f"{arm}_s{seed}"]
                assert rec["checkpoint_sha256"]==cp and rec["source_sha256"]==p["source_sha256"][month]
                assert rec["full_id_sha256"]==arr_sha(meta["id"]) and rec["full_y_sha256"]==arr_sha(meta["y"])
                assert rec["prediction_sha256"]==file_sha(dest) and rec["crop"]==stats
                orig=official_pred(arm,seed,month,meta,cp)
                with np.load(dest) as f:
                    assert np.array_equal(f["changed_rows"],np.flatnonzero(changed))
                    probe_errors=int((orig[f["probe_rows"]] != f["probe_original_prediction"]).sum())
                    # Rare backend argmax differences should be disclosed, not silently folded into effects.
                    new=orig.copy()
                    new[f["changed_rows"]]=f["changed_prediction"]
                assert orig.shape==y.shape and new.max()<20
                full,timed=(100*scores(np.bincount(y*20+v,minlength=400).reshape(20,20)) for v in (orig,new))
                z_by_arm[arm]=float(timed[0])
                row=dict(month=month,arm=arm,seed=seed,n=len(y),cropped=int(changed.sum()),params=rec["params"],
                    probe_replay_mismatches=probe_errors,probe_n=512,prediction_switches=int((orig!=new).sum()))
                for i,k in enumerate(NAMES):
                    row.update({f"full_{k}":full[i], f"timeout_{k}":timed[i], f"loss_{k}_pp":full[i]-timed[i]})
                rows.append(row)
                if arm!="M2":
                    gap=z_by_arm["M2"]-z_by_arm[arm]
                    ratio=695593/rec["params"]
                    kpis.append(dict(month=month,arm=arm,seed=seed,M2_timeout_f1=z_by_arm["M2"],
                        student_timeout_f1=timed[0],M2_minus_student_pp=gap,param_ratio=ratio,
                        meets_both=gap<=2 and ratio>=5))
    write_csv(HERE/"cohorts.csv",cohorts)
    write_csv(HERE/"per_seed.csv",rows)
    write_csv(HERE/"operational_kpi.csv",kpis)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze",action="store_true")
    g.add_argument("--seed",type=int,choices=SEEDS)
    g.add_argument("--summarize",action="store_true")
    a=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    if a.freeze: freeze()
    elif a.seed: predict(a.seed)
    else: summary()
