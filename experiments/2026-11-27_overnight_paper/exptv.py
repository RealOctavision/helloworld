"""EXP-TV (PROTOCOL.md addendum): cancellation-aware review order. Greedy in 10 rounds on the expected reduction of
sum_c E|R_c| under a normal approximation of each service's remaining byte error.

    uv run -q --with numpy --with scipy --with scikit-learn python exptv.py fresh|stale|external
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

import review_policies as rp

HERE = Path(__file__).resolve().parent
BUDGETS = rp.BUDGETS
TOPC = 6


def eabs(mu, var):
    s = np.sqrt(np.maximum(var, 1e-18))
    return s * np.sqrt(2 / np.pi) * np.exp(-mu * mu / (2 * s * s)) + mu * (1 - 2 * ndtr(-mu / s))


def order_exptv(b, p, q, K, rounds=10):
    """Return K selected rows. b normalised by the month total; q: (n, C) probabilities."""
    n, C = q.shape
    k6 = min(TOPC, C)
    cls = np.argpartition(-q, k6 - 1, axis=1)[:, :k6] if k6 < C else np.tile(np.arange(C), (n, 1))
    has_p = (cls == p[:, None]).any(1)
    # replace the lowest-q of the six by the predicted class where it is missing
    low = np.argmin(np.take_along_axis(q, cls, 1), axis=1)
    cls[~has_p, low[~has_p]] = p[~has_p]
    qc = np.take_along_axis(q, cls, 1)
    ind = (cls == p[:, None]).astype("f8")
    m = b[:, None] * (ind - qc)                      # mean contribution of flow i to R_c
    v = (b * b)[:, None] * qc * (1 - qc)             # variance contribution
    mu = np.bincount(p, weights=b, minlength=C) - (b[:, None] * q).sum(0)  # exact over all classes
    var = (b[:, None] ** 2 * q * (1 - q)).sum(0)
    chosen = np.zeros(n, bool)
    sel = []
    left = K
    for r in range(rounds):
        take = int(np.ceil(left / (rounds - r)))
        if take <= 0:
            break
        f_now = eabs(mu, var)
        gain = (f_now[cls] - eabs(mu[cls] - m, var[cls] - v)).sum(1)
        gain[chosen] = -np.inf
        pick = np.argpartition(-gain, take - 1)[:take]
        chosen[pick] = True
        sel.append(pick)
        np.subtract.at(mu, cls[pick].ravel(), m[pick].ravel())
        np.subtract.at(var, cls[pick].ravel(), v[pick].ravel())
        left -= take
    return np.concatenate(sel)


def month_exptv(b, y, p, q, C):
    T = b.sum()
    truth = np.bincount(y, weights=b, minlength=C)
    model = np.bincount(p, weights=b, minlength=C)
    out = {}
    for k in BUDGETS:
        if 2 * k > len(y):
            continue
        ids = order_exptv(b / T, p, q, k)
        assert len(np.unique(ids)) == k
        out[str(k)] = rp.tv(model - np.bincount(p[ids], weights=b[ids], minlength=C) + np.bincount(y[ids], weights=b[ids], minlength=C), truth, T)
    return out


def softmax(z):
    z = np.asarray(z, "f8")
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fresh():
    R, EXP = rp.R, rp.EXP
    b = np.load(R / "fresh/bytes.npy").astype("f8")
    y = np.load(R / "fresh/y.npy").astype(np.int64)
    mon = np.load(R / "fresh/month.npy")
    p = np.load(EXP / "2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy").astype(np.int64)
    z = np.load(EXP / "2026-11-22_domain_cnn/scores/ens_g3/test/z.npy", mmap_mode="r")
    out = {}
    for m in np.unique(mon):
        t = np.flatnonzero(mon == m)
        out[str(m)] = month_exptv(b[t], y[t], p[t], softmax(z[t]), 53)
        print("fresh", m, out[str(m)].get("500"), flush=True)
    return out


def stale():
    R = rp.R
    ty, tm, tid = (np.load(R / f"matched/test/{k}.npy") for k in ("y", "month", "id"))
    with np.load(R / "temporal_raw_bytes.npz") as zz:
        assert np.array_equal(zz["id"], tid)
        tb = zz["bytes"].astype("f8")
    ty = ty.astype(np.int64)
    out = {}
    for seed, folder in [("9511", "results"), ("9512", "results_s9512"), ("9513", "results_s9513")]:
        tp = np.load(R / f"matched/{folder}/past/whole/predictions.npy").astype(np.int64)
        z = np.load(HERE / f"stale_scores/{seed}.npy", mmap_mode="r")
        for m in np.unique(tm):
            t = np.flatnonzero(tm == m)
            out[f"{seed}/{m}"] = month_exptv(tb[t], ty[t], tp[t], softmax(z[t]), 53)
            print("stale", seed, m, out[f"{seed}/{m}"].get("500"), flush=True)
    return out


def external():
    from sklearn.ensemble import RandomForestClassifier
    E = HERE / "ext"
    out = {}
    with np.load(E / "ucd_all.npz") as z:
        x = z["X"][:, 1] * z["X"][:, 2]
        _, y = np.unique(z["app"], return_inverse=True)
        train = z["source"] == "human"
        hold = np.flatnonzero((z["source"] == "pretrain") & ~np.isin(z["sd_hash"], z["sd_hash"][train]))
        _, keep = np.unique(z["id"][hold], return_index=True)
        hold = hold[np.sort(keep)]
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=3, class_weight="balanced_subsample", random_state=811, n_jobs=2)
    probs = model.fit(x[train], y[train]).predict_proba(x[hold])
    C = int(y.max()) + 1
    full = np.zeros((len(hold), C))
    full[:, model.classes_] = probs
    with np.load(E / "ucd.npz") as z:
        assert np.array_equal(z["y"], y[hold]) and np.array_equal(z["pred"], model.classes_[probs.argmax(1)])
        b, yy, pp, day = z["b"].astype("f8"), z["y"], z["pred"], z["day"]
    for m in np.unique(day // 100):
        t = np.flatnonzero(day // 100 == m)
        if len(t) < 100:
            continue
        out[f"ucd/{m}"] = month_exptv(b[t], yy[t], pp[t], full[t], C)
        print("ucd", m, out[f"ucd/{m}"].get("500"), flush=True)
    meta = json.loads((rp.EXP / "2026-11-18_quic_tls_comparison/tls/joint_811/metrics.json").read_text())
    logits = np.load(E / "test_logits.npy") + meta["alpha"] * np.array(meta["prior"])
    pred = np.load(E / "test_pred.npy").astype(np.int64)
    q = softmax(logits)
    with np.load(E / "tls_test.npz") as z:
        b, yy, day = z["b"].astype("f8"), z["y"].astype(np.int64), z["day"]
    C = q.shape[1]
    for m in np.unique(day // 100):
        t = np.flatnonzero(day // 100 == m)
        out[f"tls/{m}"] = month_exptv(b[t], yy[t], pred[t], q[t], C)
        print("tls", m, out[f"tls/{m}"].get("500"), flush=True)
    return out


if __name__ == "__main__":
    path = HERE / "exptv_results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in sys.argv[1:]:
        res[w] = globals()[w]()
        path.write_text(json.dumps(res, indent=1) + "\n")
