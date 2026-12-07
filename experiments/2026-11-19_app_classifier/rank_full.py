"""Score development-selected four-candidate rerankers on the established full test."""
import json
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from models import DATA, EXP, HERE, Predictor, forward_neural, setup, stats69
from full_eval import summarize
from rerank import candidates, predict, shape_features


@torch.inference_mode()
def run():
    setup(3)
    root = DATA / "test"
    x, s, extra, y, day = [np.load(root / (key + ".npy"), mmap_mode="r") for key in ("X", "s", "extra", "y", "day")]
    team = Predictor("whole_flow_with_ipt", version="new")
    v = np.load(DATA / "v2/test_logits.npy", mmap_mode="r")
    config = json.loads((DATA / "v2/frozen.json").read_text())
    vb = np.array(config["best"]["bias"], "f4")
    grid = json.loads((HERE / "runs/rerank_lock.json").read_text())
    variants = {metric: max(grid, key=lambda k: grid[k][metric][metric]) for metric in ("accuracy", "macro_f1")}
    out = HERE / "full"
    learners = {name: joblib.load(HERE / "runs" / f"rerank_{name}.joblib") for name in set(variants.values())}
    outputs = {m: np.lib.format.open_memmap(out / f"rerank_{m}.npy", mode="w+", shape=(len(x),), dtype="u1") for m in variants}
    for lo in range(0, len(x), 4096):
        sl = slice(lo, lo + 4096)
        xx, ss = np.asarray(x[sl], dtype="f4"), s[sl]
        neural = np.concatenate([forward_neural(team.cnn, torch.from_numpy(xx[i:i+512]), ss[i:i+512]).numpy() for i in range(0, len(xx), 512)])
        tree = team.tree.inplace_predict(stats69(ss, "with_ipt"), predict_type="margin")
        length = (xx[:, 1] != 0).sum(1)
        b = team.bias[np.searchsorted(team.bounds, length)]
        z = ((1-team.weight) * neural + team.weight * tree + b).astype("f4")
        n = (neural + b).astype("f4")
        vv = v[sl] + vb[np.searchsorted(config["bounds"], length)]
        features = shape_features(xx, ss, extra[sl])
        for m, name in variants.items():
            net, refs, lp, options = learners[name]
            prepared = candidates(z, vv, n, features, refs, name)
            outputs[m][sl] = predict(prepared, net, options[m]["mix"], options[m]["tilt"], lp)
        if lo % 524288 == 0:
            print(lo, len(x), flush=True)
    base = np.load(EXP / "2026-11-18_report_followup/remote/fresh_results/always.npy", mmap_mode="r")
    results = {"development_winners": variants}
    for m, p in outputs.items():
        p.flush()
        results[m] = summarize(y, day, p, base)
    (out / "rerank_scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        run()
