"""Inspect and invoke the exact specialist serving class on one CPU thread."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
ROOT = D.parents[1]
HIST = ROOT / "side_experiments/2026-11-05_temporal_robustness"
sys.path.insert(0, str(HIST))
import replay_core as rc


def weights(module):
    return sum(p.numel() for p in module.parameters())


def components(tag, teacher):
    model = teacher.old
    if tag == "google20":
        body = model.temporal
        assert model.neural is None and model.expert is None and not model.recipe["old"]
        rows = dict(public_encoder=body.extractor.pubnet, adapted_encoder=body.extractor.deep.backbone,
                    adapted_classifier=body.extractor.deep.head, temporal_head=body.net, replay_head=teacher.head)
        state = body.extractor.pub.state
        details = dict(public_score_form=state["kind"], temporal_mix=body.state["mix"], tree_count=0)
        if state["kind"] in ("mlp", "ensemble", "blend") or (state["kind"] not in ("rbf", "knn") and "network" in state):
            rows["public_MLP"] = state["network"]
        details["public_aux_shapes"] = {k:list(v.shape) for k,v in state.items() if isinstance(v,torch.Tensor)}
        if "mlp_fraction" in state: details["public_MLP_fraction"] = state["mlp_fraction"]
    else:
        body = model.base
        rows = dict(public_encoder=body.extractor.pub.backbone, adapted_encoder=body.deep.backbone,
                    adapted_classifier=body.deep.head, temporal_head=body.head, replay_head=teacher.head)
        details = dict(temporal_mix=body.mix, tree_mix=model.alpha, tree_count=0)
    assert 0 < details["temporal_mix"] <= 1 and 0 < teacher.alpha < 1
    details["replay_mix"] = teacher.alpha
    ids = [id(p) for v in rows.values() for p in v.parameters()]
    assert len(ids) == len(set(ids))
    details["nn_parts"] = {name:weights(m) for name,m in rows.items()}
    details["neural_parameter_count"] = sum(details["nn_parts"].values())
    pub = rows["public_encoder"]
    fingerprint = hashlib.sha256()
    for name, parameter in pub.named_parameters():
        fingerprint.update(name.encode()); fingerprint.update(parameter.detach().cpu().numpy().tobytes())
    details["public_encoder_weights_sha256"] = fingerprint.hexdigest()
    return details


def bench(tag, seed):
    rc.setup(); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    teach = rc.Teacher(tag,seed)
    student = rc.Student(tag,seed,"prefix3")
    info = components(tag,teach)
    if tag == "nongoogle13" and teach.old.tree is not None:
        row = rc.read(rc.MIX / tag / f"tree_{seed}.json")
        tree = rc.MIX / tag / row["file"]
        assert rc.sha(tree) == row["sha256"]
        with np.load(tree) as f:
            info["tree_count"] = len(f["root"])
            info["non_leaf_nodes"] = int(np.count_nonzero(f["feature"] >= 0))
        info["tree_bytes"] = tree.stat().st_size
    # Same row manifest as the 53-way latency study, first 64 of each development month.
    rng = np.random.default_rng(2026110713)
    batches = []
    for m in (202409, 202411):
        with np.load(D / "errors/hangouts53/data" / f"val{m}.npz") as d:
            w = d["weight"]
            ix = rng.choice(len(w), 256, replace=True, p=w/w.sum())[:64]
            batches.append(d["X"][ix].astype("f4"))
    x = np.concatenate(batches)
    timers = {"teacher":[], "student":[]}
    models = {"teacher":teach,"student":student}
    for model in models.values():
        for i in range(12): model.prob(x[i:i+1])
    for i in range(len(x)):
        order = ("teacher","student") if i%2 else ("student","teacher")
        for k in order:
            t = time.perf_counter_ns()
            result = models[k].prob(x[i:i+1])
            timers[k].append((time.perf_counter_ns()-t)/1e6)
            assert result.shape == (1, 20 if tag=="google20" else 13) and np.isfinite(result).all()
    data = {"tag":tag, "seed":seed,"teacher":info, "student_nn":weights(student.model),
            "sample_n":len(x), "input_sha":hashlib.sha256(x.tobytes()).hexdigest(),
            "single_thread":torch.get_num_threads(),
            "increment_ms":{k: {str(p):float(np.percentile(v,p)) for p in (50,95)} for k,v in timers.items()}}
    expected = next(r for r in rc.read(HIST/tag/"verification.json")["records"] if r["seed"]==seed)
    assert data["student_nn"] == expected["models"]["prefix3"]["parameters"]
    rc.dump(HERE / f"{tag}_{seed}.json",data)
    print(tag,seed,info,data["student_nn"],data["increment_ms"],flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("tag", choices=("google20","nongoogle13"))
    args.add_argument("seed", type=int)
    cfg = args.parse_args()
    with threadpool_limits(limits=1): bench(cfg.tag,cfg.seed)
