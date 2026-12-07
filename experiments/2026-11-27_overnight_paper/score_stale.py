"""Re-score the three frozen past-only whole-flow models (2026-11-18 matched, seeds 9511-9513) on XS March-May 2025 and
save their 53 final scores (network 0.75 + tree margin 0.25 + frozen bias), so probability-based review orders can be
tested on stale models. Weights are only read. Asserts that argmax reproduces the archived predictions.

    OMP_NUM_THREADS=1 <venv python> score_stale.py <XS.h5>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb  # noqa: F401  (import before torch, see project notes)
import tables
import torch

HERE = Path(__file__).resolve().parent
REM = HERE.parent / "2026-11-18_report_followup/remote"
sys.path.insert(0, str(REM))
from context_model import ContextClassifier  # noqa: E402
from core import setup  # noqa: E402
from features import stats69  # noqa: E402
from prepare import FIELDS, canonical  # noqa: E402

OUT = HERE / "stale_scores"
OUT.mkdir(exist_ok=True)


def read_test(path):
    xs, ss, ids = [], [], []
    with tables.open_file(path) as h:
        for node in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
            if int(node.name[1:7]) not in (202503, 202504, 202505):
                continue
            r = node.read()
            xs.append(canonical(r["PPI"]).astype("f4"))
            cols = [r[f].astype("f4") for f in FIELDS]
            ss.append(np.concatenate([v[:, None] if v.ndim == 1 else v for v in cols], 1))
            ids.append(r["ID"].astype("i8"))
    return np.concatenate(xs), np.concatenate(ss), np.concatenate(ids)


def main():
    setup(1)
    t0 = time.time()
    X, S, ids = read_test(sys.argv[1])
    want = np.load(REM / "matched/test/id.npy")
    assert np.array_equal(ids, want), "row order differs from matched/test"
    print("read", len(ids), round(time.time() - t0), flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    F = stats69(S, "with_ipt").astype("f4")
    for seed, folder in [("9511", "results"), ("9512", "results_s9512"), ("9513", "results_s9513")]:
        dst = OUT / f"{seed}.npy"
        if dst.exists():
            continue
        d = REM / f"matched/{folder}/past/whole"
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        m = ContextClassifier(ck["config"], "with_ipt")
        m.load_state_dict(ck["state"])
        m.eval().to(dev)
        tree = xgb.Booster()
        tree.load_model(str(d / "tree.ubj"))
        tree.set_param({"nthread": 1})
        bias = np.array(json.loads((d / "frozen.json").read_text())["selected"]["bias"], "f4")
        z = np.lib.format.open_memmap(HERE / f"stale_scores/{seed}.tmp.npy", "w+", "f4", (len(ids), 53))
        with torch.inference_mode():
            for lo in range(0, len(ids), 65536):
                hi = min(lo + 65536, len(ids))
                net = np.concatenate([
                    m(torch.as_tensor(X[j:min(j + 4096, hi)], device=dev),
                      torch.as_tensor(F[j:min(j + 4096, hi)], device=dev)).float().cpu().numpy()
                    for j in range(lo, hi, 4096)])
                tr = tree.inplace_predict(F[lo:hi], predict_type="margin")
                z[lo:hi] = .75 * net + .25 * tr + bias
                if lo % (65536 * 8) == 0:
                    print(seed, lo, round(time.time() - t0), flush=True)
        z.flush()
        pred = np.load(d / "predictions.npy").astype("i8")
        agree = float((np.asarray(z).argmax(1) == pred).mean())
        print(seed, "agreement with archived predictions", agree, flush=True)
        assert agree > 0.999, agree
        Path(HERE / f"stale_scores/{seed}.tmp.npy").rename(dst)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
