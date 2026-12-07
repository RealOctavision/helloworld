"""Readout for the same-target, same-rank strengthened-weight ablation."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent
FACTOR = TRIAL.parent
sys.path.insert(0, str(FACTOR / "continued_teacher_swap/readout"))
import score_swap as previous
from score_swap import BASE, M2, STRONG, NEW, NEW_LONG, SEEDS, SERIES, TAGS
from score_swap import arr_sha, file_sha, forward, load_compact, population, read, scores, NAMES, write_csv, write_json
from readout import CLASSES

SOFT = previous.SUB
WEIGHTS = "I_strongWeights_KD_50"
STUDENTS = (BASE, SOFT, WEIGHTS)
ARMS = (M2, STRONG, *STUDENTS)
CONTRASTS = ((WEIGHTS, SOFT), (WEIGHTS, BASE), (SOFT, BASE),
             *((teacher, student) for teacher in (M2, STRONG) for student in STUDENTS))
PRED = HERE / "predictions"

def complete_lock():
    lock_path = TRIAL / "training_lock.json"
    lock = read(lock_path)
    assert lock["design_sha256"] == file_sha(TRIAL / "design_lock.json")
    assert lock["initial_lock_sha256"] == file_sha(TRIAL / "initial_lock.json")
    initial_lock = read(TRIAL / "initial_lock.json")
    assert initial_lock["design_sha256"] == lock["design_sha256"]
    assert initial_lock["original_source_201_parity"]["max_abs"] <= 1e-5
    design = read(TRIAL / "design_lock.json")
    assert design["arm"] == WEIGHTS and design["preserved_calibration_body"]
    assert lock["same_target_control_lock_sha256"] == file_sha(previous.SWAP / "training_lock.json")
    repo = FACTOR.parents[2]
    assert all(file_sha(repo/name) == digest for name, digest in design["files_sha256"].items())
    initials = initial_lock["outputs"]
    old = read(previous.SWAP / "training_lock.json")["outputs"]
    assert set(lock["outputs"]) == set(initials) == set(map(str, SEEDS))
    same_keys = ("seed", "steps", "epochs", "learning_rate", "warmup", "batch_indices_sha256",
                 "raw_input_sha256", "ids_sha256", "params", "target_file_sha256",
                 "target_logits_sha256", "soft_teacher_sha256")
    out = {}
    for seed in SEEDS:
        r = lock["outputs"][str(seed)]
        control = old[str(seed)]
        path = TRIAL / r["checkpoint"]
        assert path == TRIAL / "runs" / f"s{seed}" / f"{WEIGHTS}.pt"
        assert (r["seed"], r["arm"], r["sha256"]) == (seed, WEIGHTS, file_sha(path))
        assert all(r[k] == control[k] for k in same_keys), seed
        seed_dir = path.parent
        original_dir = (FACTOR/"runs" if seed <= 205 else NEW/"students") / f"s{seed}"
        cal = read(original_dir/"calibration.json")
        init = initials[str(seed)]
        d = design["seeds"][str(seed)]
        assert init["file_sha256"] == file_sha(seed_dir/"initial.json")
        init_report = read(seed_dir/"initial.json")
        assert init["new_sha256"] == r["initial_sha256"] == file_sha(seed_dir/"D0_strongFixedRanks.pt")
        assert init["old_sha256"] == control["initial_sha256"] == file_sha(original_dir/"D0.pt")
        assert init["new_state"] != init["old_state"] == control["initial_tensor_state"]
        assert r["comparison_checkpoint_sha256"] == control["sha256"] == d["ref"]
        assert r["initial_teacher_sha256"] == r["soft_teacher_sha256"] == init["strong_sha256"] == d["source"]
        assert r["calibration_index_sha256"] == init["calibration_index_sha256"] == d["cal_idx"] == cal["calibration_index_sha256"]
        assert cal["calibration_count"] == init_report["calibration_count"] == 640
        assert r["validation_ids_sha256"] == d["val_ids"] == cal["validation_ids_sha256"]
        assert r["ids_sha256"] == d["ids"] and r["target_file_sha256"] == d["target"]
        assert init["shape_dtype_names_identical"] and init_report["buffer_ipt_bins_identical"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        comp = torch.load(previous.SWAP / control["checkpoint"], map_location="cpu", weights_only=True)
        assert (state["seed"], state["arm"], state["epoch"]) == (seed, WEIGHTS, r["epoch"])
        assert state["ranks"] == comp["ranks"] == init["ranks"] == d["ranks"] == cal["ranks"]
        assert {k: v.shape for k,v in comp["model"].items()} == {k: v.shape for k,v in state["model"].items()}
        assert torch.equal(state["model"]["ipt_bins"], comp["model"]["ipt_bins"])
        n = sum(p.numel() for p in load_compact(path).parameters())
        assert n == r["params"] and 695593 / n >= 5
        out[seed] = dict(checkpoint=path, sha=r["sha256"], n_params=n)
    return out, file_sha(lock_path)

def prediction(seed, tag, z, rec, locked):
    path = PRED / f"{WEIGHTS}_s{seed}_{tag}.npy"
    r = read(path.with_suffix(".json"))
    assert r["model_sha256"] == rec["sha"] and r["lock_sha256"] == locked
    assert r["x_archive_sha256"] == z["archive"] and r["id_sha256"] == z["id_sha"] and r["y_sha256"] == z["y_sha"]
    assert r["pred_sha256"] == file_sha(path)
    return np.load(path, allow_pickle=False)

@torch.inference_mode()
def infer(seed):
    records, locked = complete_lock()
    assert read(FACTOR.parent / "review/replication/manifest.json")["classes"] == CLASSES
    rec = records[seed]
    PRED.mkdir(exist_ok=True)
    model = load_compact(rec["checkpoint"])
    for tag in TAGS:
        z = population(tag, True)
        path = PRED / f"{WEIGHTS}_s{seed}_{tag}.npy"
        if path.with_suffix(".json").exists():
            prediction(seed, tag, z, rec, locked)
            continue
        start = time.monotonic()
        p = forward(model, z["X"])
        assert p.shape == z["y"].shape and 0 <= p.min() <= p.max() < 20
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, p, allow_pickle=False)
        tmp.replace(path)
        write_json(path.with_suffix(".json"), dict(arm=WEIGHTS, seed=seed, n=len(p), model_sha256=rec["sha"],
            lock_sha256=locked, x_archive_sha256=z["archive"], id_sha256=z["id_sha"],
            y_sha256=z["y_sha"], pred_sha256=file_sha(path), seconds=time.monotonic()-start))
        print("saved", seed, tag, len(p), flush=True)

def analyze():
    from sklearn.metrics import f1_score, accuracy_score
    records, locked = complete_lock()
    soft, soft_lock = previous.swap_lock()
    historic, old_preds, initsha = previous.frozen()
    full_records = previous.full_locks()
    population_lock = read(NEW / "readout/populations.json")["sources"]
    summary, per_seed, effects, pairs, kpi, joint = [], [], [], [], [], []
    passed = {}
    checks, maxerr = 0, 0.
    for tag in TAGS:
        z = population(tag, False)
        for series, seeds in SERIES.items():
            preds = {}
            for s in seeds:
                assert soft[s]["n_params"] == records[s]["n_params"]
                for a in ARMS:
                    if a == WEIGHTS:
                        p = prediction(s, tag, z, records[s], locked)
                    elif a == SOFT:
                        p = previous.swapped_prediction(s, tag, z, soft, soft_lock)
                    elif s >= 206:
                        p = previous.new_ref(a, s, tag, z)
                    elif a == STRONG:
                        p = previous.historical_full_prediction(a, s, tag, z, full_records)
                    else:
                        p = previous.checked_prediction(a, s, tag, z, historic, old_preds, initsha)
                    assert p.shape == z["y"].shape and 0 <= p.min() <= p.max() < 20
                    preds[a,s] = p
            masks = [("full", np.ones(len(z["y"]), bool))]
            if min(seeds) == 201 and tag != "S_May":
                masks.append(("historical_common", z["common"]))
            if min(seeds) == 206:
                path = NEW / "readout" / f"clean_{tag}.npy"
                assert file_sha(path) == population_lock[tag]["mask_sha256"]
                masks.append(("fit_val_clean", np.load(path)))
            for subset, mask in masks:
                hdr = dict(series=series, source=tag, subset=subset)
                y = z["y"][mask].astype("i4")
                w = z.get("weight", np.ones(len(mask)))[mask].astype(float)
                _, day = np.unique(z["day"][mask], return_inverse=True)
                nd = day.max() + 1
                rng = np.random.default_rng(20261107 + (505 if tag == "S_May" else int(tag)))
                dw = rng.multinomial(nd, np.full(nd, 1/nd), 2000).astype(float)
                sw = rng.multinomial(5, np.full(5, .2), 2000).T[:,:,None] / 5
                point, boot = {}, {}
                for (a,s), raw in preds.items():
                    p = raw[mask]
                    mats = np.bincount(day*400 + y*20 + p, weights=w, minlength=nd*400).reshape(nd,400)
                    cm = mats.sum(0).reshape(20,20)
                    pt = 100*scores(cm)
                    point[a,s] = pt
                    boot[a,s] = 100*scores((dw @ mats).reshape(-1,20,20))
                    if a == WEIGHTS:
                        alt = 100*np.array([f1_score(y,p,average="macro",sample_weight=w),
                            f1_score(y,p,average="macro",sample_weight=w/cm.sum(1)[y]),
                            accuracy_score(y,p,sample_weight=w)])
                        error = float(abs(pt-alt).max())
                        assert error < 1e-8
                        checks += 3
                        maxerr = max(maxerr, error)
                    per_seed.append(dict(**hdr, arm=a, seed=s, n=len(y), **dict(zip(NAMES,pt))))
                for a in ARMS:
                    avg = np.mean([point[a,s] for s in seeds],axis=0)
                    summary.append(dict(**hdr, arm=a, n=len(y), **dict(zip(NAMES,avg))))
                for a,b in CONTRASTS:
                    label = f"{a} minus {b}"
                    d = np.stack([point[a,s] - point[b,s] for s in seeds])
                    r = np.stack([boot[a,s] - boot[b,s] for s in seeds])
                    fc = np.quantile(r.mean(0), [.025,.975], axis=0)
                    cc = np.quantile((r*sw).sum(0), [.025,.975], axis=0)
                    for i,name in enumerate(NAMES):
                        effects.append(dict(**hdr, contrast=label, metric=name, delta_pp=d[:,i].mean(),
                            positive=int((d[:,i]>0).sum()), date_low=fc[0,i], date_high=fc[1,i],
                            cross_low=cc[0,i], cross_high=cc[1,i], min_pp=d[:,i].min(), max_pp=d[:,i].max()))
                    for s,v in zip(seeds,d):
                        pairs.append(dict(**hdr, seed=s, contrast=label, **dict(zip(NAMES,v))))
                for ref in (M2,STRONG):
                    for a in STUDENTS:
                        rows = []
                        for s in seeds:
                            g = point[ref,s][0] - point[a,s][0]
                            n = records[s]["n_params"]
                            rat = 695593/n
                            ok = bool(g <= 2 and rat >= 5)
                            rows.append(dict(**hdr, reference=ref, student=a, seed=s, teacher_f1=point[ref,s][0],
                                student_f1=point[a,s][0], gap_pp=g, params=n, ratio=rat, joint_pass=ok))
                            if subset == "full":
                                passed[series,ref,a,s,tag] = ok
                        kpi.extend(rows)
                        avg = {k:np.mean([r[k] for r in rows]) for k in ("teacher_f1","student_f1","gap_pp")}
                        rat = min(r["ratio"] for r in rows)
                        kpi.append(dict(**hdr, reference=ref, student=a, seed="mean", **avg, params="",
                            ratio=rat, joint_pass=bool(avg["gap_pp"]<=2 and rat>=5)))
    for ser,seeds in SERIES.items():
        for ref in (M2,STRONG):
            for a in STUDENTS:
                for s in seeds:
                    apr,may,sm = [passed[ser,ref,a,s,t] for t in TAGS]
                    joint.append(dict(series=ser, reference=ref, student=a, seed=s, April_pass=apr,
                        May_pass=may, S_pass=sm, April_and_May=apr and may, all_three=apr and may and sm))
    for name,rows in (("summary",summary),("per_seed",per_seed),("effects",effects),("paired_deltas",pairs),
                      ("kpi",kpi),("joint_by_seed",joint)):
        write_csv(HERE/(name+".csv"),rows)
    assert checks == 165
    write_json(HERE/"verification.json", dict(new_checkpoints=10, new_predictions=30, sklearn_metrics=checks,
        max_abs_pp=maxerr, new_training_lock_sha256=locked, old_soft_training_lock_sha256=soft_lock,
        protocol_sha256=file_sha(HERE/"PROTOCOL.md"),readout_script_sha256=file_sha(Path(__file__))))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--seed",type=int,choices=SEEDS)
    opt.add_argument("--analyze",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    infer(args.seed) if args.seed else analyze()
