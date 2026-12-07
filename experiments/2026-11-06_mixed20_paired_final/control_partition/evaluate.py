"""Evaluate the locked D_CE control against the original B_CE on identical rows."""
import argparse
import json
import sys

import numpy as np
import torch

from fit import HERE, INPUTS, evaluate, read_input, sha, write_json
from model import load_run
sys.path.insert(0, str(HERE.parent / "evaluation"))
from readout import PREP, MONTHS, SEEDS, arr_sha, full_meta, get_prediction
from summarize import NAMES, scores, write_csv

REVIEW = HERE.parent / "review/replication"
PRED = HERE / "predictions"


def lockcheck():
    frozen = sha(HERE / "protocol.json")
    validation = read_input(INPUTS / "google_included20_validation.npz")
    vx = torch.from_numpy(validation["X"]).float()
    vy = torch.from_numpy(validation["y"]).long()
    replay = []
    for s in SEEDS:
        job = HERE / "runs" / f"D_CE_s{s}"
        b = json.loads((HERE.parent / "training/runs" / f"B_CE_s{s}" / "metrics.json").read_text())
        d = json.loads((job / "metrics.json").read_text())
        assert d["protocol_sha256"] == frozen
        for key in ("initial_state_sha256", "batch_order_sha256", "steps", "parameters",
                    "train_ids_sha256", "validation_ids_sha256", "target"):
            assert d[key] == b[key], key
        hist = json.loads((job / "history.json").read_text())
        best = max(hist, key=lambda row: (row["macro_f1"],-row["ce"],-row["epoch"]))
        assert len(hist) == 50 and d["selection"] == best
        vals = evaluate(load_run(job), vx, vy)
        err = max(abs(vals[k] - best[k]) for k in vals)
        assert err < 1e-7
        replay.append(dict(seed=s, epoch=best["epoch"], val_F1=best["macro_f1"], max_error=err))
    write_json(HERE / "verification.json", {"protocol_sha256": frozen, "verified_fits": len(replay),
        "same_primary_B_init_ids_batch_order_steps_param_count": True, "selected_replay": replay})


def metadata(tag):
    if tag == "S_May":
        path = REVIEW / "S_May.npz"
        manifest = json.loads((REVIEW / "manifest.json").read_text())
        assert sha(path) == manifest["data_hashes"][tag]
        with np.load(path) as d:
            meta = {k:d[k] for k in ("id","y","day","weight")}
        return meta, path
    meta = full_meta(tag)
    return meta, PREP / f"evaluation_{tag}.npz"


@torch.inference_mode()
def predict(seed):
    assert json.loads((HERE / "verification.json").read_text())["protocol_sha256"] == sha(HERE / "protocol.json")
    PRED.mkdir(exist_ok=True)
    model_dir = HERE / "runs" / f"D_CE_s{seed}"
    m = load_run(model_dir)
    for tag in (*MONTHS,"S_May"):
        meta,path = metadata(tag)
        with np.load(path) as f:
            assert np.array_equal(f["id"],meta["id"])
            x = f["X"]
        pred = np.empty(len(x),dtype=np.uint8)
        for start in range(0,len(x),128):
            logits = m(torch.from_numpy(x[start:start+128]).float())
            assert torch.isfinite(logits).all()
            pred[start:start+len(logits)] = logits.argmax(1).numpy()
        name = f"D_CE_s{seed}_{tag}"
        dest = PRED / f"{name}.npy"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,pred,allow_pickle=False)
        tmp.replace(dest)
        write_json(PRED / f"{name}.json", {"checkpoint_sha256":sha(model_dir / "best.pt"),
              "input_file_sha256":sha(path),"id_sha256":arr_sha(meta["id"]),"pred_sha256":sha(dest)})
        print(name,len(pred),flush=True)


def summarize():
    seed_rows, contrast_rows = [], []
    for tag in (*MONTHS,"S_May"):
        meta,path = metadata(tag)
        input_sha = sha(path)
        days, di = np.unique(meta["day"],return_inverse=True)
        y = meta["y"].astype(np.int32)
        w = meta.get("weight", np.ones(len(y)))
        rng = np.random.default_rng(20261106 if tag == "S_May" else 20261106 + int(tag))
        mult = rng.multinomial(len(days), np.full(len(days),1/len(days)),2000)
        splits = {"S_May" if tag=="S_May" else "school_full": np.ones(len(y),bool)}
        if "common" in meta:
            splits["historical_common"] = meta["common"]
        for split,keep in splits.items():
            deltas, boots = [], []
            for seed in SEEDS:
                if tag == "S_May":
                    b_path = REVIEW / f"B_CE_s{seed}_pred.npz"
                    rec = json.loads((REVIEW / f"B_CE_s{seed}.json").read_text())
                    assert rec["predictions_sha256"] == sha(b_path) and rec["inputs"][tag] == input_sha
                    with np.load(b_path) as f:
                        b = f[tag]
                else:
                    b,_ = get_prediction("B_CE",seed,tag,meta)
                name = f"D_CE_s{seed}_{tag}"
                d_path = PRED / f"{name}.npy"
                rec = json.loads((PRED / f"{name}.json").read_text())
                assert rec["input_file_sha256"] == input_sha and rec["pred_sha256"] == sha(d_path)
                assert rec["id_sha256"] == arr_sha(meta["id"])
                assert rec["checkpoint_sha256"] == sha(HERE / "runs" / f"D_CE_s{seed}" / "best.pt")
                d = np.load(d_path)
                points, boot = [], []
                for preds in (b,d):
                    assert preds.shape == y.shape and preds.max() < 20
                    cm = np.bincount((di[keep]*400 + y[keep]*20 + preds[keep]), weights=w[keep],
                                     minlength=len(days)*400).reshape(len(days),20,20)
                    point = scores(cm.sum(0))*100
                    pseudo = (mult @ cm.reshape(len(days),400)).reshape(-1,20,20)
                    boot.append(scores(pseudo)*100)
                    points.append(point)
                diff = points[0] - points[1]
                boots.append(boot[0]-boot[1])
                deltas.append(diff)
                for i,metric in enumerate(NAMES):
                    seed_rows.append(dict(source=tag,split=split,seed=seed,n=int(keep.sum()),metric=metric,
                        B_CE=points[0][i],D_CE=points[1][i],B_minus_D_pp=diff[i]))
            deltas = np.stack(deltas)
            rng_seed = np.random.default_rng(20261117)
            w_seed = rng_seed.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),2000)/len(SEEDS)
            ci_seed_day = np.quantile((np.stack(boots)*w_seed.T[:,:,None]).sum(0),[.025,.975],axis=0)
            ci_day = np.quantile(np.mean(boots,axis=0),[.025,.975],axis=0)
            for j,metric in enumerate(NAMES):
                contrast_rows.append(dict(source=tag,split=split,n=int(keep.sum()),metric=metric,
                    B_minus_D_pp=deltas.mean(0)[j],positive_seeds=int((deltas[:,j]>0).sum()),
                    seed_min=deltas[:,j].min(),seed_max=deltas[:,j].max(),
                    day_only_95_low=ci_day[0,j],day_only_95_high=ci_day[1,j],
                    seed_day_95_low=ci_seed_day[0,j],seed_day_95_high=ci_seed_day[1,j]))
    write_csv(HERE / "seed_metrics.csv",seed_rows)
    write_csv(HERE / "contrasts.csv",contrast_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify",action="store_true")
    group.add_argument("--seed",type=int,choices=SEEDS)
    group.add_argument("--summarize",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    if a.verify:
        lockcheck()
    elif a.seed:
        predict(a.seed)
    else:
        summarize()
