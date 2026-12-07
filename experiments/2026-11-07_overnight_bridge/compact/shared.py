"""Data, lineage and score utilities for the compact mixed20 study."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "side_experiments/2026-11-05_temporal_robustness"
DATA = SOURCE / "mixed20"
Q1 = ROOT / "side_experiments/2026-11-05_mixed_nongoogle_transfer/mixed20"
RESEARCH = ROOT / "experiments/2026-11-06_mixed20_paired_final"
TARGETS = HERE.parent / "kd/cache"
DEV = ("202407", "202411", "202503")
SEEDS = (301, 302)
C = 20
sys.path.insert(0, str(SOURCE))
import replay_core as replay


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def save_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def save_model(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def data_for_fit(seed):
    rows = [DATA / f"recent_{seed}.npz"] + [DATA / f"history_{m}.npz" for m in (202406, 202408, 202410)]
    pieces = []
    for path in rows:
        with np.load(path) as z:
            pieces.append({key: z[key] for key in ("X", "y", "id", "month")})
    train = {key: np.concatenate([r[key] for r in pieces]) for key in pieces[0]}
    with np.load(TARGETS / f"targets_s{seed}.npz") as z:
        for key in ("id", "y", "month"):
            np.testing.assert_array_equal(z[key], train[key])
        probs = z["probs"]
    np.testing.assert_allclose(probs.sum(1), 1., atol=2e-6)
    return train, torch.from_numpy(np.asarray(probs, dtype="f4"))


def dev_sets():
    values = {}
    for month in DEV:
        with np.load(DATA / f"val_{month}.npz") as z:
            values[month] = {k:z[k] for k in ("X", "id", "y")}
    return values


def blend_state(initial, new, fraction):
    if fraction == 1:
        return new
    return {key: v.lerp(new[key], fraction) if v.is_floating_point() else new[key].clone()
            for key, v in initial.items()}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def metrics(y, pred, weight=None):
    cm = np.bincount(np.asarray(y) * C + np.asarray(pred), weights=weight, minlength=C*C).reshape(C,C)
    support = cm.sum(1)
    norm = np.divide(cm, support[:,None], out=np.zeros_like(cm, dtype="f8"), where=support[:,None]>0)
    def f1(mat):
        denom = mat.sum(1) + mat.sum(0)
        return np.divide(2*mat.diagonal(), denom, out=np.zeros(C, dtype="f8"), where=denom>0)
    return dict(n=len(y), natural=100*f1(cm).mean(), uniform=100*f1(norm).mean(),
                accuracy=100*cm.trace()/cm.sum(), cm=cm.tolist())


def model_path(family, seed, mode, step, fraction):
    return HERE / "checkpoints" / f"{family}_s{seed}_{mode}_{step}_w{int(100*fraction)}.pt"
