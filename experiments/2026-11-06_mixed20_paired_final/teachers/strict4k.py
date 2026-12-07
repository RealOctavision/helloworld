"""Strict-budget frozen public TCNET readout teacher, including self-excluded KD targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "strict"
COHORT = "google_included20"
SOURCE = ROOT / "experiments/2026-11-01_student_improvements"
LEGACY = ROOT / "experiments/2026-10-30_midterm_restart"
sys.path.insert(0, str(ROOT / "experiments/2026-11-02_student_followup"))
from knn_evaluation import Representation, metrics
SEEDS = tuple(range(201, 206))


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def read_rows(path):
    with np.load(path, allow_pickle=False) as data:
        return data["id"], data["X"], data["y"]


def public_encoder():
    rep = Representation(COHORT, 201, "public448", "cpu")
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert rep.metadata["sha256"] == protocol["public_checkpoint_sha256"]
    assert not rep.metadata["downstream_labels_used_to_fit_backbone"]
    return rep


def features(rep, raw):
    return torch.cat([rep(raw[i:i + 256]) for i in range(0, len(raw), 256)])


def fit_linear(z, y):
    model = LogisticRegression(C=50.0, solver="lbfgs", max_iter=1200, tol=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(z, y)
    assert np.array_equal(model.classes_, np.arange(20))
    return model.coef_.astype("float32"), model.intercept_.astype("float32")


def linear_prediction(z, coef, bias):
    return softmax(z.numpy() @ coef.T + bias, axis=1).astype("float32")


class StrictTeacher:
    def __init__(self, support, labels, coef, bias, ids):
        # Freeze a canonical support ordering so torch.topk ties are repeatable.
        order = np.argsort(ids, kind="stable")
        self.support = torch.as_tensor(support[order], dtype=torch.float32).contiguous()
        self.labels = torch.as_tensor(labels[order], dtype=torch.long).contiguous()
        self.coef = coef
        self.bias = bias
        self.ids = np.asarray(ids)[order]
        assert len(np.unique(self.ids)) == len(self.ids) == 4000

    @classmethod
    def restore(cls, seed):
        with np.load(OUT / "weights" / f"s{seed}.npz", allow_pickle=False) as data:
            return cls(data["support"], data["y"], data["coef"], data["bias"], data["id"])

    def neighbor_prediction(self, z, source_ids=None):
        similarity = z @ self.support.T
        if source_ids is not None:
            indices = np.searchsorted(self.ids, source_ids)
            assert np.array_equal(self.ids[indices], source_ids)
            similarity[torch.arange(len(z)), torch.as_tensor(indices)] = -torch.inf
        values, neighbors = similarity.topk(8, dim=1, sorted=True)
        weights = torch.softmax((values - values[:, :1]) / 0.025, dim=1)
        mass = torch.zeros((len(z), 20), dtype=torch.float32)
        mass.scatter_add_(1, self.labels[neighbors], weights)
        return mass.numpy()

    def predict(self, z):
        return 0.75 * self.neighbor_prediction(z) + 0.25 * linear_prediction(z, self.coef, self.bias)


def validate_original(seed, ids, raw, y):
    with np.load(LEGACY / "prepared" / COHORT / f"main_seed{seed}.npz") as d:
        choose = d["rank"] < 200
        for a, b in [(d["id"][choose], ids), (d["y"][choose], y), (d["X"][choose], raw)]:
            assert np.array_equal(a, b)
    assert len(np.unique(raw.reshape(len(raw), -1), axis=0)) == len(raw)
    assert np.array_equal(np.bincount(y), np.full(20, 200))


def fit_targets():
    rep = public_encoder()
    candidate = json.loads((OUT / "protocol.json").read_text())
    old_classes = json.loads((LEGACY / "config.json").read_text())["cohorts"][COHORT]["classes"]
    source_classes = json.loads((SOURCE / "protocol.json").read_text())["cohorts"][COHORT]["classes"]
    assert source_classes == old_classes
    val_src = SOURCE / "inputs" / f"{COHORT}_validation.npz"
    val_ids, val_x, val_y = read_rows(val_src)
    vids, vx, vy = read_rows(LEGACY / "prepared" / COHORT / "validation.npz")
    assert all(np.array_equal(a, b) for a,b in [(vids, val_ids), (vx, val_x), (vy, val_y)])
    val_features = features(rep, val_x)
    provenance = {"protocol_sha256":digest(OUT / "protocol.json"), "script_sha256":digest(__file__),
                  "class_order":old_classes,"encoder":rep.metadata, "validation_source_sha256":digest(val_src),
                  "encoder_parameter_count":sum(p.numel() for p in rep.model.backbone.parameters()),
                  "where_target_train_labels_used":candidate["training_targets"],"seeds":{}}
    started = time.perf_counter()
    for seed in SEEDS:
        path = SOURCE / "inputs" / f"{COHORT}_s{seed}.npz"
        ids, raw, y = read_rows(path)
        validate_original(seed, ids, raw, y)
        assert not np.any(np.isin(ids, val_ids))
        z = features(rep, raw)
        assert bool(torch.isfinite(z).all())
        coef, bias = fit_linear(z.numpy(), y)
        teach = StrictTeacher(z.numpy(), y, coef, bias, ids)
        model_path = OUT / "weights" / f"s{seed}.npz"
        save_npz(model_path, support=z.numpy(), id=ids, y=y, coef=coef, bias=bias)
        # Each query is seen by its classmates, but cannot vote for its own ground truth.
        n_prob = np.concatenate([teach.neighbor_prediction(z[i:i+256], ids[i:i+256])
                                 for i in range(0, len(z), 256)])
        oof = np.zeros_like(n_prob)
        folds = np.full(len(z), -1, dtype=np.int8)
        for index,(train, hold) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, y)):
            cf,bf = fit_linear(z[train].numpy(), y[train])
            oof[hold] = linear_prediction(z[hold], cf,bf)
            folds[hold] = index
        assert np.all(folds >= 0)
        prob = (0.75*n_prob + 0.25*oof).astype("float32")
        assert np.all(np.isfinite(prob)) and np.all(prob > 0)
        assert np.allclose(prob.sum(axis=1), 1, atol=2e-6)
        output = HERE / f"strict_s{seed}.npz"
        save_npz(output, id=ids, y=y, prob=prob, probs=prob, log_prob=np.log(prob), linear_fold=folds,
                 class_names=np.array(old_classes))
        val_p = np.concatenate([teach.predict(val_features[i:i+256]) for i in range(0,len(val_y),256)])
        save_npz(OUT / "validation" / f"s{seed}.npz", id=val_ids, y=val_y, prob=val_p)
        provenance["seeds"][str(seed)] = dict(input_sha256=digest(path), weights_sha256=digest(model_path),
                                               targets_sha256=digest(output), n_fit=len(y),
                                               validation=metrics(val_y, val_p.argmax(1), 20))
        save_json(OUT / "fit.json", provenance)
        print("READY",seed, "val",provenance["seeds"][str(seed)]["validation"]["macro_f1"],
              "seconds",round(time.perf_counter()-started, 1), flush=True)


def test():
    assert all((HERE/f"strict_s{s}.npz").is_file() for s in SEEDS)
    provenance = json.loads((OUT / "fit.json").read_text())
    assert len(provenance["seeds"]) == 5
    for seed in SEEDS:
        assert digest(OUT/"weights"/f"s{seed}.npz") == provenance["seeds"][str(seed)]["weights_sha256"]
        assert digest(HERE/f"strict_s{seed}.npz") == provenance["seeds"][str(seed)]["targets_sha256"]
    rep = public_encoder()
    models = {seed:StrictTeacher.restore(seed) for seed in SEEDS}
    result = {"fit_manifest_sha256":digest(OUT / "fit.json"), "months":{}}
    for month in [202504,202505]:
        src = LEGACY/"prepared"/COHORT/f"evaluation_{month}.npz"
        ids,raw,y = read_rows(src)
        common = SOURCE/"evaluation_inputs"/f"{COHORT}_{month}.npz"
        with np.load(common) as sub:
            sub_ids, sub_y = sub["id"], sub["y"]
        assert len(np.unique(ids)) == len(ids)
        order = np.argsort(ids, kind="stable")
        common_idx = order[np.searchsorted(ids[order], sub_ids)]
        assert np.array_equal(ids[common_idx],sub_ids) and np.array_equal(y[common_idx], sub_y)
        pred = np.zeros((5,len(y)),dtype=np.int8)
        started = time.perf_counter()
        for i in range(0,len(y),512):
            z = features(rep,raw[i:i+512])
            for si,s in enumerate(SEEDS):
                pred[si,i:i+len(z)] = models[s].predict(z).argmax(1)
            if i % 51200 == 0:
                print("TEST", month, i, len(y), round(time.perf_counter()-started,1), flush=True)
        by_seed = {}
        for si,s in enumerate(SEEDS):
            path = OUT/"predictions"/f"{month}_s{s}.npz"
            save_npz(path, id=ids, y=y.astype(np.int8), pred=pred[si])
            by_seed[str(s)] = dict(full=metrics(y,pred[si],20),
                                   common=metrics(sub_y,pred[si,common_idx],20),
                                   prediction_sha256=digest(path))
        result["months"][str(month)] = dict(full_input_sha256=digest(src),common_input_sha256=digest(common),
                                            full_n=len(y),common_n=len(sub_y),seeds=by_seed)
        save_json(OUT/"metrics.json",result)
        print("DONE", month, round(time.perf_counter()-started,1),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["fit","test"])
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=2):
        fit_targets() if args.stage=="fit" else test()
