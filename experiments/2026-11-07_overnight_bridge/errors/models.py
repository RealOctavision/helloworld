"""Score calibration and matched target-vs-rest specialists; no test input during fitting."""
from dataclasses import dataclass
from itertools import product

from assets import CLASSES, TARGETS, floats
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

N = len(CLASSES)
OUTSIDE = np.asarray([i for i in range(N) if i not in TARGETS])
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PENALTIES = (0.003, 0.03)
MIXES = (0.25, 0.5, 0.75, 1.0)
BUFFERS = (0.0, 0.05, 0.12, 0.2)
ARMS = ("random", "hard")


def logq(q):
    return np.log(np.clip(q, 1e-8, 1.0))


def metadata_weights(y, month):
    recent = month == 202503
    pi = (np.bincount(y[recent], minlength=N) + 0.5).astype("f8")
    pi /= pi.sum()
    w = np.empty(len(y), dtype="f8")
    for m, mass in ((202407, 0.15), (202411, 0.15), (202503, 0.70)):
        sel = month == m
        counts = np.bincount(y[sel], minlength=N)
        if counts.min() == 0:
            raise ValueError("missing class in development fitting month")
        w[sel] = mass * pi[y[sel]] / counts[y[sel]]
    np.testing.assert_allclose(w.sum(), 1)
    return w, pi


def fit_residual(q, y, w, pi, penalty):
    z = logq(q).astype("f8")
    # Standardization uses development fit distributions, not test prior estimates.
    mu = w @ z
    sd = ((w @ (z - mu)**2) + 0.2**2)**0.5
    h = (z - mu) / sd
    bias0 = np.log(pi) - np.mean(np.log(pi))
    n = N*N

    def objective(x):
        coef, bias = x[:n].reshape(N, N), x[n:]
        a = z + h @ coef + bias0 + bias
        a -= a.max(axis=1, keepdims=True)
        norm = np.log(np.exp(a).sum(axis=1))
        loss = w @ (norm - a[np.arange(len(y)), y]) + 0.5*penalty*(coef**2).sum()
        p = np.exp(a - norm[:, None])
        p[np.arange(len(y)), y] -= 1
        p *= w[:, None]
        grad = np.r_[(h.T @ p + penalty*coef).ravel(), p.sum(0)]
        return loss, grad

    init = np.zeros(n + N)
    sol = minimize(objective, init, method="L-BFGS-B", jac=True,
                   options={"maxiter": 150, "ftol": 1e-9, "gtol": 1e-6, "maxls": 25})
    return {"mu": floats(mu), "sd": floats(sd), "w": floats(sol.x[:n].reshape(N, N)),
            "b": floats(sol.x[n:]+bias0), "opt": {"success": bool(sol.success),
                "iterations": int(sol.nit), "loss": float(sol.fun), "message": str(sol.message)}}


def posterior_logits(q, model):
    z = logq(q)
    return z + ((z - model["mu"]) / model["sd"]) @ model["w"] + model["b"]


def metric(cm):
    r, c = cm.sum(1), cm.sum(0)
    diag = cm.diagonal().copy()
    f1 = np.divide(2*diag, r+c, out=np.zeros(N), where=(r+c)>0)
    rec = np.divide(diag, r, out=np.zeros(N), where=r>0)
    prec = np.divide(diag, c, out=np.zeros(N), where=c>0)
    norm = cm / np.maximum(r[:, None], 1e-20)
    u = 2*norm.diagonal()/(norm.sum(0)+1)
    d = {"f1": f1.mean(), "balanced": u.mean(), "accuracy": diag.sum()/cm.sum()}
    for k in TARGETS:
        d.update({f"p{k}": prec[k], f"r{k}": rec[k], f"f{k}": f1[k],
                  f"fp{k}": c[k]-diag[k], f"tp{k}": diag[k], f"n{k}": r[k]})
    return {k: float(v) for k,v in d.items()}


def confusion(y, pred, weight=None):
    return np.bincount(y.astype("i8")*N+pred, weights=weight, minlength=N*N).reshape(N,N)


def plug_in(posterior, y, w):
    """Finite deterministic gradient updates for the macro-F1 decision rule."""
    c = confusion(y, posterior.argmax(1), w)
    for _ in range(12):
        den = c.sum(0) + c.sum(1)
        offset = c.diagonal() / den
        pred = ((posterior - offset) / den).argmax(1)
        c = 0.75*c + 0.25*confusion(y, pred, w)
    return floats(c.sum(0)+c.sum(1)), floats(c.diagonal()/(c.sum(0)+c.sum(1)))


def make_general(q, y, month):
    w, pi = metadata_weights(y, month)
    fitted = {"pi": floats(pi), "cal": {}, "cost": {}}
    for penalty in PENALTIES:
        key = f"{penalty:g}"
        cal = fit_residual(q, y, w, pi, penalty)
        fitted["cal"][key] = cal
        fitted["cost"][key] = plug_in(softmax(posterior_logits(q, cal), axis=1), y, w)
    return fitted


def general_names():
    return (["raw"] + [f"prior/{g:g}" for g in GAMMAS[1:]] +
            [f"dir/{r:g}/{g:g}" for r,g in product(PENALTIES, GAMMAS)] +
            [f"macro/{r:g}" for r in PENALTIES])


def general(q, fitted, name):
    """Return comparable per-class utilities, not calibrated posterior claims."""
    parts = name.split("/")
    if name == "raw":
        return logq(q)
    if parts[0] == "prior":
        return logq(q) + float(parts[1])*np.log(fitted["pi"])
    z = posterior_logits(q, fitted["cal"][parts[1]])
    if parts[0] == "dir":
        return z - float(parts[2])*np.log(fitted["pi"])
    assert parts[0] == "macro"
    den, offset = fitted["cost"][parts[1]]
    return (softmax(z, axis=1)-offset[None]) / den[None]


def specialist_features(q, x):
    return np.column_stack([logq(q), x])


def fit_binary(q, x, y, month, ids):
    features = specialist_features(q, x)
    bins = {}
    audits = []
    for target in TARGETS:
        for arm in ARMS:
            selected = []
            for m in np.unique(month):
                pos = np.where((month == m) & (y == target))[0]
                selected.extend(pos)
                for other in range(N):
                    if other == target:
                        continue
                    pool = np.where((month == m) & (y == other))[0]
                    # Exactly equal sizes in each month × true-negative service in both arms.
                    n = min(len(pool), max(30, int(np.ceil(len(pos)*5/(N-1)))))
                    rng = np.random.default_rng(910000 + 31*int(m)+103*target+other)
                    order = rng.permutation(pool)
                    if arm == "hard":
                        # Keep half the highest-scoring negatives, include ordinary examples too.
                        nh = n//2
                        hard = order[np.argsort(-q[order,target], kind="stable")[:nh]]
                        rest = order[~np.isin(order, hard)][:n-nh]
                        take = np.r_[hard, rest]
                    else:
                        take = order[:n]
                    selected.extend(take)
                    audits.append({"target": CLASSES[target], "arm": arm, "month": int(m),
                                   "service": CLASSES[other], "available": len(pool), "selected": n,
                                   "mean_fixed_target_p": float(q[take,target].mean()),
                                   "selected_ids_sha256": __import__("hashlib").sha256(
                                       np.sort(ids[take]).astype("<i8").tobytes()).hexdigest()})
            take = np.sort(np.asarray(selected, dtype="i8"))
            assert len(np.unique(take)) == len(take)
            # Binned tree allows logit interactions with size/time runs at fixed CPU footprint.
            model = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15, max_bins=63,
                                                   min_samples_leaf=22, l2_regularization=2.0,
                                                   learning_rate=0.06, early_stopping=False,
                                                   random_state=371)
            model.fit(features[take], y[take]==target)
            bins[(target, arm)] = model
    return bins, audits


def binary_scores(q, x, bins):
    h = specialist_features(q, x)
    return {arm: np.column_stack([bins[(k, arm)].decision_function(h) for k in TARGETS]).astype("f4")
            for arm in ARMS}


def margins(utility):
    outside = utility[:, OUTSIDE]
    max_outside = outside.max(1)
    return utility[:, TARGETS]-max_outside[:,None], OUTSIDE[outside.argmax(1)]


def mixed_margins(base_margin, low, high, s, alpha):
    # Relative units standardized on an earlier target-specific threshold split.
    return (1-alpha)*(base_margin-low[0])/high[0] + alpha*(s-low[1])/high[1]


def threshold_setup(utility, s, q, y, alpha, buffer):
    prev = q.argmax(1)
    m, _ = margins(utility)
    low = floats([np.median(m, axis=0), np.median(s,axis=0)])
    high = floats([np.maximum(np.subtract(*np.percentile(m,[75,25],axis=0)), 0.25),
                   np.maximum(np.subtract(*np.percentile(s,[75,25],axis=0)),0.25)])
    z = mixed_margins(m, low, high, s, alpha)
    thresholds = []
    for j,k in enumerate(TARGETS):
        true = y == k
        required = min(int(true.sum()), int(np.ceil(np.sum(prev[true]==k)+buffer*true.sum())))
        if required == 0:
            cutoff = np.max(z[:,j]) + 1
        else:
            cutoff = np.sort(z[true,j])[-required]
        thresholds.append(float(cutoff))
    return {"low": low, "high": high, "cut": floats(thresholds)}


def target_rule(util, s, q, alpha, fixed, union=False):
    m, other = margins(util)
    z = mixed_margins(m, fixed["low"], fixed["high"], s, alpha) - fixed["cut"]
    winner = z.argmax(1)
    selected = z[np.arange(len(z)), winner]>=0
    pred = np.array(other)
    pred[selected] = np.array(TARGETS)[winner[selected]]
    if union:
        original = q.argmax(1)
        protect = np.isin(original, TARGETS)
        pred[protect] = original[protect]
    return pred
