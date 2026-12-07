"""Feasibility check: design-based service byte-share estimation vs review orderings (see PROTOCOL.md).

    uv run -q --with numpy python estimate.py toy   # implementation checks only
    uv run -q --with numpy python estimate.py       # checks, then both cohorts -> results.json
Only re-aggregates saved, frozen predictions. No model is trained or tuned here.
"""
import itertools
import json
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
R = EXP / "2026-11-18_report_followup/remote"
ZDIR = EXP / "2026-11-22_domain_cnn/scores/ens_g3/test"
RERANK = EXP / "2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy"
sys.path.insert(0, str(EXP / "2026-11-18_novelty_probe"))
from byte_audit import inclusion  # noqa: E402  same PPS helper as E12 / the report's review simulation

C53 = 53
BUDGETS = [50, 100, 250, 500, 1000, 2000]
REPS = 200
TEAM_OFFSETS = 20
Z95 = NormalDist().inv_cdf(0.975)
ZBON = NormalDist().inv_cdf(1 - 0.05 / (2 * C53))


# ----------------------------------------------------------------------------------------------------------------- helpers
def project(v):
    """Euclidean projection onto the probability simplex."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1), 0.0)


def tv_pp(est, truth):
    return float(50.0 * np.abs(est - truth).sum())


def allocate(N, S, n, lo=2):
    """Neyman allocation n_h ∝ N_h S_h with lo <= n_h <= N_h (fix violators, re-allocate), then integerise."""
    N = np.asarray(N, float)
    S = np.asarray(S, float)
    if n >= N.sum():
        return N.astype(int)
    w = N * S
    if not w.sum() > 0:
        w = N.copy()
    lo_h = np.minimum(lo, N)
    assert lo_h.sum() <= n, (lo_h.sum(), n)
    alloc = np.zeros(len(N))
    free = np.ones(len(N), bool)
    while free.any():
        left = n - alloc[~free].sum()
        ww = w[free] if w[free].sum() > 0 else N[free]
        raw = left * ww / ww.sum()
        fi = np.flatnonzero(free)
        hi_v, lo_v = raw > N[fi], raw < lo_h[fi]
        if hi_v.any():
            alloc[fi[hi_v]] = N[fi[hi_v]]
            free[fi[hi_v]] = False
        elif lo_v.any():
            alloc[fi[lo_v]] = lo_h[fi[lo_v]]
            free[fi[lo_v]] = False
        else:
            alloc[fi] = raw
            break
    base = np.floor(alloc + 1e-9).astype(int)
    rem = n - base.sum()
    order = np.argsort(-(alloc - base), kind="stable")
    i = 0
    while rem > 0:
        h = order[i % len(order)]
        if base[h] < N[h]:
            base[h] += 1
            rem -= 1
        i += 1
    assert base.sum() == n and (base <= N).all() and (base >= lo_h).all()
    return base


def bins(key, H):
    """Equal-width bins of `key` (left-closed, last closed); drop empty, merge bins with < 2 rows. Positions into key."""
    lo, hi = float(key.min()), float(key.max())
    if H <= 1 or hi <= lo:
        return [np.arange(len(key))]
    edges = np.linspace(lo, hi, H + 1)
    lab = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, H - 1)
    out = []
    for g in (np.flatnonzero(lab == h) for h in range(H)):
        if not len(g):
            continue
        if out and len(out[-1]) < 2:
            out[-1] = np.r_[out[-1], g]
        else:
            out.append(g)
    if len(out) > 1 and len(out[-1]) < 2:
        out[-2] = np.r_[out[-2], out.pop()]
    return out


# ------------------------------------------------------------------------------------------------------------- designs
EMPTY = np.array([], dtype=np.int64)


def design_srs(N, K):
    return (np.arange(N), []) if K >= N else (EMPTY, [(np.arange(N), K)])


def design_strat(key, K, H=4):
    N = len(key)
    if K >= N:
        return np.arange(N), []
    groups = bins(key, min(H, K // 2))
    n = allocate([len(g) for g in groups], np.ones(len(groups)), K)
    return EMPTY, list(zip(groups, n))


def design_b8(take_order, strat_key, sigma, K, H=4):
    """Take-all the first floor(0.2K) of take_order, Neyman over equal-width bins of strat_key on the rest."""
    N = len(take_order)
    if K >= N:
        return np.arange(N), []
    L = K // 5
    A, rest = take_order[:L], np.sort(take_order[L:])
    m = K - L
    groups = [rest[g] for g in bins(strat_key[rest], min(H, m // 2))]
    S = [float(np.sqrt(np.mean(sigma[g] ** 2))) for g in groups]
    n = allocate([len(g) for g in groups], S, m)
    return A, list(zip(groups, n))


# ----------------------------------------------------------------------------------------------------------- estimator
class Pred:
    """Fixed auxiliary prediction q_i: 'soft' (probability rows), 'hard' (one-hot of a label) or 'zero' (no classifier)."""

    def __init__(self, kind, b, y, C, q=None, p=None):
        self.kind, self.b, self.y, self.C, self.q, self.p = kind, b, y, C, q, p

    def total(self, idx):
        if self.kind == "soft":
            return self.b[idx] @ self.q[idx]
        if self.kind == "hard":
            return np.bincount(self.p[idx], weights=self.b[idx], minlength=self.C)
        return np.zeros(self.C)

    def residual(self, s):
        bs = self.b[s]
        if self.kind == "soft":
            r = -bs[:, None] * self.q[s]
        else:
            r = np.zeros((len(s), self.C))
            if self.kind == "hard":
                r[np.arange(len(s)), self.p[s]] -= bs
        r[np.arange(len(s)), self.y[s]] += bs
        return r


def prepare(design, pred):
    """Attach the fixed prediction totals of each sampled stratum; take-all strata join the exact set."""
    A, strata = design
    exact, rows = [A], []
    for idx, n in strata:
        if n >= len(idx):
            exact.append(idx)
        else:
            rows.append((idx, int(n), pred.total(idx)))
    return np.concatenate(exact) if exact else EMPTY, rows


def estimate_from(prepared, pred, samples, T):
    """Conditional (on the exact set and the fixed design) unbiased share estimate and its standard error."""
    A, rows = prepared
    tot = np.bincount(pred.y[A], weights=pred.b[A], minlength=pred.C).astype(float)
    var = np.zeros(pred.C)
    for (idx, n, ptot), s in zip(rows, samples):
        Nh = len(idx)
        r = pred.residual(s)
        tot += ptot + Nh * r.mean(0)
        var += Nh * Nh * (1 - n / Nh) * r.var(0, ddof=1) / n
    return tot / T, np.sqrt(np.maximum(var, 0.0)) / T


def draw(prepared, rng):
    return [idx[rng.choice(len(idx), n, replace=False)] for idx, n, _ in prepared[1]]


# ------------------------------------------------------------------------------------------------------- toy checks
def toy_checks():
    rng = np.random.default_rng(7)
    N, C = 10, 3
    b = rng.lognormal(3, 2, N)
    y = rng.integers(0, C, N)
    q = rng.dirichlet(np.ones(C), N)
    T = b.sum()
    truth = np.bincount(y, weights=b, minlength=C) / T
    pred = Pred("soft", b, y, C, q=q)
    # 1) SRS enumeration: unbiased mean and unbiased variance estimate
    prep = prepare(design_srs(N, 3), pred)
    ests, vars_ = [], []
    for comb in itertools.combinations(range(N), 3):
        e, se = estimate_from(prep, pred, [np.array(comb)], T)
        ests.append(e)
        vars_.append(se ** 2)
    ests, vars_ = np.array(ests), np.array(vars_)
    assert np.allclose(ests.mean(0), truth, atol=1e-12), "SRS not unbiased"
    assert np.allclose(vars_.mean(0), ests.var(0), rtol=1e-9, atol=1e-15), "SRS variance estimate biased"
    # 2) stratified enumeration (strata 0..4 n=2, 5..9 n=3)
    prep = prepare((EMPTY, [(np.arange(5), 2), (np.arange(5, 10), 3)]), pred)
    ests, vars_ = [], []
    for c1 in itertools.combinations(range(5), 2):
        for c2 in itertools.combinations(range(5, 10), 3):
            e, se = estimate_from(prep, pred, [np.array(c1), np.array(c2)], T)
            ests.append(e)
            vars_.append(se ** 2)
    ests, vars_ = np.array(ests), np.array(vars_)
    assert np.allclose(ests.mean(0), truth, atol=1e-12), "stratified not unbiased"
    assert np.allclose(vars_.mean(0), ests.var(0), rtol=1e-9, atol=1e-15), "stratified variance estimate biased"
    # 3) K >= N gives the exact answer with zero variance
    sig = b * np.sqrt(1 - (q ** 2).sum(1))
    prep = prepare(design_b8(np.argsort(-b), np.log1p(b), sig, N), pred)
    e, se = estimate_from(prep, pred, draw(prep, rng), T)
    assert np.allclose(e, truth) and np.all(se == 0), "census not exact"
    # 4) perfect one-hot q: zero error, zero variance
    perfect = Pred("hard", b, y, C, p=y)
    prep = prepare(design_srs(N, 4), perfect)
    e, se = estimate_from(prep, perfect, draw(prep, rng), T)
    assert np.allclose(e, truth) and np.allclose(se, 0), "perfect prediction not exact"
    # 5) projection
    v = np.array([0.7, 0.5, -0.2])
    pv = project(v)
    assert abs(pv.sum() - 1) < 1e-12 and (pv >= 0).all()
    assert np.allclose(project(truth), truth)
    # 6) allocation bounds and Monte-Carlo variance on a bigger heavy-tailed population
    N2 = 2000
    b2 = rng.pareto(1.2, N2) * 1e3 + 1e3
    y2 = rng.integers(0, C, N2)
    q2 = rng.dirichlet(np.ones(C) * .5, N2)
    p2 = Pred("soft", b2, y2, C, q=q2)
    T2 = b2.sum()
    t2 = np.bincount(y2, weights=b2, minlength=C) / T2
    s2 = b2 * np.sqrt(1 - (q2 ** 2).sum(1))
    prep = prepare(design_b8(np.argsort(-b2), np.log1p(b2), s2, 100), p2)
    es, ses = [], []
    for _ in range(4000):
        e, se = estimate_from(prep, p2, draw(prep, rng), T2)
        es.append(e)
        ses.append(se)
    es, ses = np.array(es), np.array(ses)
    mc_se = es.std(0) / np.sqrt(len(es))
    assert np.all(np.abs(es.mean(0) - t2) < 4 * mc_se + 1e-12), "B8 Monte-Carlo bias"
    ratio = (ses ** 2).mean(0) / es.var(0)
    assert np.all((ratio > .85) & (ratio < 1.15)), ratio
    print("toy checks passed (enumeration unbiased, variance estimate unbiased, census, perfect q, projection, MC)")


# ------------------------------------------------------------------------------------------------------------- cohorts
def label_fix(b, y, p, ids, C):
    return np.bincount(y[ids], weights=b[ids], minlength=C) - np.bincount(p[ids], weights=b[ids], minlength=C)


def team_ids(b, y, p, k, month, C):
    """E12's team procedure (verbatim logic): systematic PPS pilot of k//5, then bytes x smoothed error rate."""
    n = len(y)
    perm = np.random.default_rng(3681 + month).permutation(n)
    offsets = np.random.default_rng(5501 + month).random(TEAM_OFFSETS)
    wrong = p != y
    m = max(1, k // 5)
    out = []
    for off in offsets:
        pi = inclusion(np.maximum(1.0, b[perm]), m)
        cum = pi.cumsum()
        cum[-1] = m
        pilot = perm[np.searchsorted(cum, np.arange(m) + off, side="right")]
        mist = wrong[pilot].astype(float)
        overall = (mist.sum() + .5) / (len(pilot) + 1)
        rates = (np.bincount(p[pilot], weights=mist, minlength=C) + 4 * overall) / (np.bincount(p[pilot], minlength=C) + 4)
        pri = b * rates[p]
        pri[pilot] = -np.inf
        out.append(np.r_[pilot, np.argpartition(-pri, k - m)[:k - m]])
    return out


def ci_methods(b, y, p, q, month):
    """Design-based methods for one month: name -> (Pred, design builder(K))."""
    C = C53
    N = len(y)
    perm = np.random.default_rng(87001 + month).permutation(N)
    top_order = perm[np.argsort(-b[perm], kind="stable")]
    lb = np.log1p(b)
    hard = Pred("hard", b, y, C, p=p)
    meths = {
        "HT_SRS": (Pred("zero", b, y, C), lambda K: design_srs(N, K)),
        "DIFF_SRS_hard": (hard, lambda K: design_srs(N, K)),
        "B8A_hard": (hard, lambda K: design_b8(top_order, lb, b, K)),
    }
    if q is not None:
        soft = Pred("soft", b, y, C, q=q)
        sig = b * np.sqrt(np.maximum(0.0, 1 - (q ** 2).sum(1)))
        sig_order = perm[np.argsort(-sig[perm], kind="stable")]
        lsig = np.log(np.maximum(sig, 1e-6))
        meths.update({
            "DIFF_SRS_soft": (soft, lambda K: design_srs(N, K)),
            "DIFF_STRAT_soft": (soft, lambda K: design_strat(lb, K)),
            "B8A_soft": (soft, lambda K: design_b8(top_order, lb, sig, K)),
            "B8B_soft": (soft, lambda K: design_b8(sig_order, lsig, sig, K)),
        })
    return meths, top_order


def run_month(b, y, p, q, month, seed_base):
    C = C53
    N, T = len(y), float(b.sum())
    truth = np.bincount(y, weights=b, minlength=C) / T
    model = np.bincount(p, weights=b, minlength=C) / T
    major, present = truth >= .01, truth > 0
    meths, top_order = ci_methods(b, y, p, q, month)
    res = {"N": N, "none_hard": tv_pp(model, truth)}
    if q is not None:
        res["none_soft"] = tv_pp((b @ q) / T, truth)
        unc = b * (1 - q.max(1))
        perm = np.random.default_rng(87001 + month).permutation(N)
        unc_order = perm[np.argsort(-unc[perm], kind="stable")]
    for K in BUDGETS:
        if K >= N:
            continue
        r = res.setdefault(str(K), {})
        r["TOP"] = tv_pp(model + label_fix(b, y, p, top_order[:K], C) / T, truth)
        r["TEAM"] = float(np.mean([tv_pp(model + label_fix(b, y, p, ids, C) / T, truth)
                                   for ids in team_ids(b, y, p, K, month, C)]))
        if q is not None:
            r["UNC"] = tv_pp(model + label_fix(b, y, p, unc_order[:K], C) / T, truth)
        for mi, (name, (pred, build)) in enumerate(sorted(meths.items())):
            prep = prepare(build(K), pred)
            rng = np.random.default_rng([seed_base, month, K, mi])
            raw, proj, cm, cp, sim, simb, wid, ests = [], [], [], [], [], [], [], []
            for _ in range(REPS):
                e, se = estimate_from(prep, pred, draw(prep, rng), T)
                ests.append(e)
                raw.append(tv_pp(e, truth))
                proj.append(tv_pp(project(e), truth))
                cov = np.abs(e - truth) <= Z95 * se
                cm.append(cov[major].mean())
                cp.append(cov[present].mean())
                sim.append(cov.all())
                simb.append((np.abs(e - truth) <= ZBON * se).all())
                wid.append(100 * 2 * Z95 * se[major].mean())
            ests = np.array(ests)
            bias = np.abs(ests.mean(0) - truth)
            mcse = ests.std(0) / np.sqrt(REPS)
            r[name] = dict(tv_raw=float(np.mean(raw)), tv=float(np.mean(proj)), tv_p90=float(np.percentile(proj, 90)),
                           cov_major=float(np.mean(cm)), cov_present=float(np.mean(cp)), simul=float(np.mean(sim)),
                           simul_bonf=float(np.mean(simb)), width_major_pp=float(np.mean(wid)),
                           max_bias_pp=float(100 * bias.max()), max_bias_in_mcse=float((bias / np.maximum(mcse, 1e-15)).max()),
                           n_exact=int(len(prep[0])), n_strata=len(prep[1]))
    return res


def summarise(months):
    """Mean over months (and seeds) for every method x budget."""
    first = next(iter(months.values()))
    out = {"none_hard": float(np.mean([m["none_hard"] for m in months.values()]))}
    if "none_soft" in first:
        out["none_soft"] = float(np.mean([m["none_soft"] for m in months.values()]))
    for K in BUDGETS:
        rows = [m[str(K)] for m in months.values() if str(K) in m]
        if not rows:
            continue
        out[str(K)] = {}
        for name in rows[0]:
            if isinstance(rows[0][name], dict):
                out[str(K)][name] = {k: float(np.mean([r[name][k] for r in rows])) for k in rows[0][name]}
            else:
                out[str(K)][name] = float(np.mean([r[name] for r in rows]))
    return out


def softmax(z):
    z = np.asarray(z, "f8")
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    toy_checks()
    if sys.argv[1:] == ["toy"]:
        return
    t0 = time.time()
    out = {"protocol": "PROTOCOL.md", "budgets": BUDGETS, "reps": REPS}
    # accurate cohort: representative model
    b = np.load(R / "fresh/bytes.npy").astype("f8")
    y = np.load(R / "fresh/y.npy").astype(np.int64)
    mon = np.load(R / "fresh/month.npy")
    p = np.load(RERANK).astype(np.int64)
    assert np.array_equal(np.load(ZDIR / "ix.npy"), np.arange(len(y)))
    assert np.array_equal(np.load(ZDIR / "y.npy").astype(np.int64), y)
    z = np.load(ZDIR / "z.npy", mmap_mode="r")
    acc = {}
    for m in np.unique(mon):
        t = np.flatnonzero(mon == m)
        acc[str(m)] = run_month(b[t], y[t], p[t], softmax(z[t]), int(m), 1)
        r = acc[str(m)]
        print(f"accurate {m} N={r['N']} none={r['none_hard']:.2f} TOP500={r['500']['TOP']:.2f} "
              f"B8A500={r['500']['B8A_soft']['tv']:.2f} cov={r['500']['B8A_soft']['cov_major']:.2f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
    out["accurate"] = dict(months=acc, mean=summarise(acc))
    # stale cohort: past-only models, labels only
    test = R / "matched/test"
    ty, tm, tid = (np.load(test / f"{k}.npy") for k in ("y", "month", "id"))
    with np.load(R / "temporal_raw_bytes.npz") as zz:
        assert np.array_equal(zz["id"], tid)
        tb = zz["bytes"].astype("f8")
    ty = ty.astype(np.int64)
    stale = {}
    for seed, folder in [("9511", "results"), ("9512", "results_s9512"), ("9513", "results_s9513")]:
        tp = np.load(R / f"matched/{folder}/past/whole/predictions.npy").astype(np.int64)
        for m in np.unique(tm):
            t = np.flatnonzero(tm == m)
            stale[f"{seed}/{m}"] = run_month(tb[t], ty[t], tp[t], None, int(m), int(seed))
            r = stale[f"{seed}/{m}"]
            print(f"stale {seed} {m} none={r['none_hard']:.2f} TOP500={r['500']['TOP']:.2f} TEAM500={r['500']['TEAM']:.2f} "
                  f"B8A500={r['500']['B8A_hard']['tv']:.2f} cov={r['500']['B8A_hard']['cov_major']:.2f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    out["stale"] = dict(months=stale, mean=summarise(stale))
    out["elapsed_s"] = round(time.time() - t0, 1)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("done", out["elapsed_s"])


if __name__ == "__main__":
    main()
