"""ITC mobile captures (861 flows) scored by the report's final whole-flow model and its 1.77MB distilled package.

The report's 8.4 figure (16.14%) came from a later rerank version (main-test accuracy 93.78%). This script
re-scores the same 861 flows, with fixed weights and no adaptation, using the model the report's headline
numbers come from. Identity check: the final model must reproduce the stored main-test predictions
(experiments/2026-11-18_report_followup/remote/fresh_results/always.npy) on a slice of the main test.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "2026-11-19_app_classifier"))
import xgboost  # noqa: E402,F401  (load before torch: the other order segfaults on macOS arm64)
from models import Predictor, setup  # noqa: E402
from predict import AppClassifier  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402


def scores(y, p):
    labels = np.unique(y)
    cm = np.bincount(y.astype('i8') * 53 + p.astype('i8'), minlength=2809).reshape(53, 53)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return dict(rows=int(len(y)), correct=int((y == p).sum()), accuracy=float((y == p).mean()),
                f1_supported=float(f1[labels].mean()), services=int(len(labels)))


def main():
    setup(1)  # one thread: multi-threaded OpenMP init fails in this sandbox
    final = Predictor("whole_flow_with_ipt", version="new")
    light = AppClassifier(EXP / "2026-11-19_app_classifier/deploy/accurate.quicmodel")

    # identity check on the first 20,000 main-test flows
    src = EXP / "2026-11-18_final_headtohead/test"
    n = 20000
    xx = np.asarray(np.load(src / "X.npy", mmap_mode="r")[:n])
    ss = np.asarray(np.load(src / "s.npy", mmap_mode="r")[:n])
    stored = np.asarray(np.load(EXP / "2026-11-18_report_followup/remote/fresh_results/always.npy", mmap_mode="r")[:n])
    mine = np.asarray(final.predict(xx, ss)).astype('i8')
    identity = dict(rows=n, agreement=float((mine == stored).mean()))
    print("identity check", identity, flush=True)

    with np.load(EXP / "2026-11-19_ads_drift/itc_service/cohort.npz") as z:
        d = dict(z)
    x, s, y, site = d["X"], d["s"], d["y"].astype('i8'), d["site"]
    preds = {"final_whole_flow": np.asarray(final.predict(x, s)).astype('i8'),
             "distilled_1_77MB": np.asarray(light.predict(x, s)).astype('i8')}
    parts = {"all": np.ones(len(y), bool), "new_CD": np.isin(site, ["C", "D"])}
    out = dict(identity_check=identity, note="fixed weights, no external training, 53 outputs", models={})
    for name, p in preds.items():
        out["models"][name] = {tag: scores(y[m], p[m]) for tag, m in parts.items()}
        np.save(HERE / f"{name}_pred.npy", p)
    reference = json.loads((EXP / "2026-11-19_ads_drift/itc_service/base.json").read_text())
    out["reference_rerank_version"] = {tag: {k: reference["sets"][tag][k] for k in ("rows", "correct", "accuracy", "f1_supported")}
                                       for tag in ("all", "new_CD")}
    (HERE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out["models"], indent=1))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
