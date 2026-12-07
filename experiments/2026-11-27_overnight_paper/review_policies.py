"""Part B of PROTOCOL.md: TOP / UNC / TEAM / CAL review orders under a monthly label budget, across fresh, stale and
external cohorts. Only re-aggregates frozen scores.

    uv run -q --with numpy --with scikit-learn python review_policies.py [fresh] [stale] [external]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
R = EXP / "2026-11-18_report_followup/remote"
sys.path.insert(0, str(EXP / "2026-11-18_novelty_probe"))
from byte_audit import inclusion  # noqa: E402

BUDGETS = [50, 100, 250, 500, 1000, 2000]
OFFSETS = 20
KAPPA = 1.0


def tv(model_counts, truth_counts, total):
    return float(50 * np.abs(model_counts - truth_counts).sum() / total)


def pilots(b, k, month):
    """E12's systematic PPS pilots (k//5 rows), one per start offset."""
    n = len(b)
    perm = np.random.default_rng(3681 + month).permutation(n)
    offsets = np.random.default_rng(5501 + month).random(OFFSETS)
    m = max(1, k // 5)
    out = []
    for off in offsets:
        pi = inclusion(np.maximum(1.0, b[perm]), m)
        cum = pi.cumsum()
        cum[-1] = m
        out.append(perm[np.searchsorted(cum, np.arange(m) + off, side="right")])
    return out


def month_eval(b, y, p, conf, month, C):
    """Errors of each order for one month. conf = max probability (None -> UNC/CAL skipped)."""
    n = len(y)
    T = b.sum()
    truth = np.bincount(y, weights=b, minlength=C)
    model = np.bincount(p, weights=b, minlength=C)
    wrong = p != y

    def fixed(ids):
        return tv(model - np.bincount(p[ids], weights=b[ids], minlength=C) + np.bincount(y[ids], weights=b[ids], minlength=C), truth, T)

    perm = np.random.default_rng(87001 + month).permutation(n)
    top_order = perm[np.argsort(-b[perm], kind="stable")]
    res = {"n": int(n), "none": tv(model, truth, T)}
    if conf is not None:
        u = np.clip(1 - conf, 0, 1)
        unc_order = perm[np.argsort(-(b * u)[perm], kind="stable")]
        # byte-weighted calibration diagnostic (10 bins of confidence)
        edges = np.linspace(0, 1, 11)
        bi = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, 9)
        ece = 0.0
        for j in range(10):
            mm = bi == j
            if mm.any():
                w = b[mm].sum() / T
                ece += w * abs((~wrong[mm]).astype(float) @ b[mm] / b[mm].sum() - conf[mm] @ b[mm] / b[mm].sum())
        res["ece_bytes"] = float(ece)
        res["acc_bytes"] = float(b[~wrong].sum() / T)
        res["conf_bytes"] = float(conf @ b / T)
    for k in BUDGETS:
        if 2 * k > n:
            continue
        r = res.setdefault(str(k), {})
        r["TOP"] = fixed(top_order[:k])
        team, cal = [], []
        for pilot in pilots(b, k, month):
            m = len(pilot)
            mist = wrong[pilot].astype(float)
            overall = (mist.sum() + .5) / (m + 1)
            rates = (np.bincount(p[pilot], weights=mist, minlength=C) + 4 * overall) / (np.bincount(p[pilot], minlength=C) + 4)
            pri = b * rates[p]
            pri[pilot] = -np.inf
            team.append(fixed(np.r_[pilot, np.argpartition(-pri, k - m)[:k - m]]))
            if conf is not None:
                O, E = mist.sum(), u[pilot].sum()
                lam = (O + .5) / (E + .5)
                Oc = np.bincount(p[pilot], weights=mist, minlength=C)
                Ec = np.bincount(p[pilot], weights=u[pilot], minlength=C)
                lam_c = (Oc + KAPPA * lam) / (Ec + KAPPA)
                pri = b * np.minimum(1.0, lam_c[p] * u)
                pri[pilot] = -np.inf
                cal.append(fixed(np.r_[pilot, np.argpartition(-pri, k - m)[:k - m]]))
        r["TEAM"] = float(np.mean(team))
        if conf is not None:
            r["UNC"] = fixed(unc_order[:k])
            r["CAL"] = float(np.mean(cal))
    return res


def softmax_max(z, lo=0, step=200000):
    out = np.empty(len(z), "f8")
    for a in range(lo, len(z), step):
        zz = np.asarray(z[a:a + step], "f8")
        zz -= zz.max(1, keepdims=True)
        out[a:a + step] = 1.0 / np.exp(zz).sum(1)
    return out


def fresh():
    b = np.load(R / "fresh/bytes.npy").astype("f8")
    y = np.load(R / "fresh/y.npy").astype(np.int64)
    mon = np.load(R / "fresh/month.npy")
    p = np.load(EXP / "2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy").astype(np.int64)
    z = np.load(EXP / "2026-11-22_domain_cnn/scores/ens_g3/test/z.npy", mmap_mode="r")
    conf_soft = softmax_max(z)
    # q is the pre-reranker ensemble; where the reranker changed the label, the ensemble's confidence in the *final*
    # label is not stored, so use the ensemble's max probability as the flow's confidence (protocol: max probability).
    out = {}
    for m in np.unique(mon):
        t = np.flatnonzero(mon == m)
        out[str(m)] = month_eval(b[t], y[t], p[t], conf_soft[t], int(m), 53)
        print("fresh", m, {k: round(v, 2) for k, v in out[str(m)]["500"].items()}, flush=True)
    return out


def stale():
    ty, tm, tid = (np.load(R / f"matched/test/{k}.npy") for k in ("y", "month", "id"))
    with np.load(R / "temporal_raw_bytes.npz") as zz:
        assert np.array_equal(zz["id"], tid)
        tb = zz["bytes"].astype("f8")
    ty = ty.astype(np.int64)
    out = {}
    for seed, folder in [("9511", "results"), ("9512", "results_s9512"), ("9513", "results_s9513")]:
        tp = np.load(R / f"matched/{folder}/past/whole/predictions.npy").astype(np.int64)
        z = np.load(HERE / f"stale_scores/{seed}.npy", mmap_mode="r")
        conf = softmax_max(z)
        for m in np.unique(tm):
            t = np.flatnonzero(tm == m)
            out[f"{seed}/{m}"] = month_eval(tb[t], ty[t], tp[t], conf[t], int(m), 53)
            print("stale", seed, m, {k: round(v, 2) for k, v in out[f"{seed}/{m}"]["500"].items()}, flush=True)
    return out


def external():
    from sklearn.ensemble import RandomForestClassifier
    E = HERE / "ext"
    out = {}
    # UC Davis: identical to 2026-11-18_audit_transfer/confidence.py ucd()
    with np.load(E / "ucd_all.npz") as z:
        x = z["X"][:, 1] * z["X"][:, 2]
        _, y = np.unique(z["app"], return_inverse=True)
        train = z["source"] == "human"
        hold = np.flatnonzero((z["source"] == "pretrain") & ~np.isin(z["sd_hash"], z["sd_hash"][train]))
        _, keep = np.unique(z["id"][hold], return_index=True)
        hold = hold[np.sort(keep)]
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=3, class_weight="balanced_subsample", random_state=811, n_jobs=2)
    probs = model.fit(x[train], y[train]).predict_proba(x[hold])
    with np.load(E / "ucd.npz") as z:
        assert np.array_equal(z["y"], y[hold]) and np.array_equal(z["pred"], model.classes_[probs.argmax(1)])
        b, yy, pp, day = z["b"].astype("f8"), z["y"], z["pred"], z["day"]
    C = int(max(yy.max(), pp.max())) + 1
    for m in np.unique(day // 100):
        t = np.flatnonzero(day // 100 == m)
        if len(t) < 100:
            continue
        out[f"ucd/{m}"] = month_eval(b[t], yy[t], pp[t], probs.max(1)[t], int(m), C)
        print("ucd", m, {k: round(v, 2) for k, v in out[f"ucd/{m}"].get("500", {}).items()}, flush=True)
    # CESNET TLS joint_811 (original 24 days): identical to confidence.py tls()
    meta = json.loads((EXP / "2026-11-18_quic_tls_comparison/tls/joint_811/metrics.json").read_text())
    logits = np.load(E / "test_logits.npy") + meta["alpha"] * np.array(meta["prior"])
    pred = np.load(E / "test_pred.npy")
    assert np.array_equal(pred, logits.argmax(1))
    conf = 1 / np.exp(logits - logits.max(1, keepdims=True)).sum(1)
    with np.load(E / "tls_test.npz") as z:
        b, yy, day = z["b"].astype("f8"), z["y"].astype(np.int64), z["day"]
    pred = pred.astype(np.int64)
    C = int(max(yy.max(), pred.max())) + 1
    for m in np.unique(day // 100):
        t = np.flatnonzero(day // 100 == m)
        out[f"tls/{m}"] = month_eval(b[t], yy[t], pred[t], conf[t], int(m), C)
        print("tls", m, {k: round(v, 2) for k, v in out[f"tls/{m}"].get("500", {}).items()}, flush=True)
    return out


def main():
    which = sys.argv[1:] or ["fresh", "stale", "external"]
    t0 = time.time()
    path = HERE / "review_results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for w in which:
        res[w] = globals()[w]()
        path.write_text(json.dumps(res, indent=1) + "\n")
        print("saved", w, round(time.time() - t0), flush=True)



def classifiers():
    """Exploratory (added after the protocol): same orders across several frozen classifiers on the fresh cohort.
    Label = argmax of the cached score (bias already included), confidence = its softmax max."""
    b = np.load(R / "fresh/bytes.npy").astype("f8")
    y = np.load(R / "fresh/y.npy").astype(np.int64)
    mon = np.load(R / "fresh/month.npy")
    S = EXP / "2026-11-22_domain_cnn/scores"
    out = {}
    for name in ["full_w815", "g815", "ens_g3", "ens_g4w3"]:
        z = np.load(S / name / "test/z.npy", mmap_mode="r")
        assert np.array_equal(np.load(S / name / "test/y.npy").astype(np.int64), y)
        p = np.empty(len(y), np.int64)
        for a in range(0, len(y), 200000):
            p[a:a + 200000] = np.asarray(z[a:a + 200000]).argmax(1)
        conf = softmax_max(z)
        for m in np.unique(mon):
            t = np.flatnonzero(mon == m)
            out[f"{name}/{m}"] = month_eval(b[t], y[t], p[t], conf[t], int(m), 53)
        r = [v["500"] for k, v in out.items() if k.startswith(name + "/")]
        print(name, "acc", round(float((p == y).mean()), 4), {k: round(float(np.mean([x[k] for x in r])), 3) for k in r[0]}, flush=True)
    return out


if __name__ == "__main__":
    main()
