"""Review-budget curves, scale check and a correction estimator with intervals (see PROTOCOL.md).

    uv run -q --with numpy python analyze.py
Only re-aggregates saved, frozen predictions. No model is trained or tuned here.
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
from byte_audit import inclusion  # noqa: E402  same PPS helper as the report's review simulation

BUDGETS = [10, 25, 50, 100, 200, 500, 1000, 2000]
OFFSETS = 20
BOOT = 200


def err(est, truth, total):
    return float(50 * np.abs(est - truth).sum() / total)


def pps(order, size, budget, offset):
    """Systematic PPS sample of `budget` rows from `order` (rows listed in a fixed random order)."""
    pi = inclusion(np.maximum(1.0, size[order]), budget)
    cum = pi.cumsum()
    cum[-1] = budget
    pos = np.searchsorted(cum, np.arange(budget) + offset, side="right")
    assert len(np.unique(pos)) == budget
    return order[pos], pi[pos]


def month_curves(b, y, p, month, C, want_ci):
    n, total = len(y), b.sum()
    count = lambda lab, idx: np.bincount(lab[idx], weights=b[idx], minlength=C)
    truth = np.bincount(y, weights=b, minlength=C)
    model = np.bincount(p, weights=b, minlength=C)
    wrong = p != y
    perm = np.random.default_rng(3681 + month).permutation(n)
    top_perm = np.random.default_rng(87001 + month).permutation(n)
    top_order = top_perm[np.argsort(-b[top_perm], kind="stable")]
    offsets = np.random.default_rng(5501 + month).random(OFFSETS)
    out = {"none": err(model, truth, total)}
    ci = {}
    for k in BUDGETS:
        if 2 * k > n:
            continue
        # largest bytes
        ids = top_order[:k]
        out[f"top/{k}"] = err(model - count(p, ids) + count(y, ids), truth, total)
        # team procedure
        m = max(1, k // 5)
        team = []
        for off in offsets:
            pilot, _ = pps(perm, b, m, off)
            mist = wrong[pilot].astype(float)
            overall = (mist.sum() + .5) / (len(pilot) + 1)
            rates = (np.bincount(p[pilot], weights=mist, minlength=C) + 4 * overall) / (np.bincount(p[pilot], minlength=C) + 4)
            pri = b * rates[p]
            pri[pilot] = -np.inf
            rest = np.argpartition(-pri, k - m)[:k - m]
            ids = np.r_[pilot, rest]
            team.append(err(model - count(p, ids) + count(y, ids), truth, total))
        out[f"team/{k}"] = float(np.mean(team))
        # correction estimator: k/2 largest + k/2 PPS from the rest, unreviewed bytes redistributed
        h = k // 2
        top = top_order[:h]
        mask = np.ones(n, bool)
        mask[top] = False
        rest_order = perm[mask[perm]]
        fix_only, corr = [], []
        for j, off in enumerate(offsets):
            s, pi = pps(rest_order, b, k - h, off)
            w = b[s] / pi
            rev = np.r_[top, s]
            reviewed_true = count(y, rev)
            umask = mask.copy()
            umask[s] = False
            U = np.bincount(p[umask], weights=b[umask], minlength=C)
            fix_only.append(err(model - count(p, rev) + reviewed_true, truth, total))

            def estimate(ss, ww):
                M = np.zeros((C, C))
                np.add.at(M, (p[ss], y[ss]), ww)
                rows = M.sum(1)
                M[np.diag_indices(C)] += np.where(rows > 0, ww.mean(), 1.0)
                q = M / M.sum(1, keepdims=True)
                return reviewed_true + U @ q
            corr.append(err(estimate(s, w), truth, total))
            if want_ci and j == 0:
                rng = np.random.default_rng(9901 + month + k)
                boots = []
                for _ in range(BOOT):
                    r = rng.integers(0, len(s), len(s))
                    boots.append(estimate(s[r], w[r]) / total)
                lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
                share = truth / total
                big = share >= .01
                ci[k] = dict(covered=int(((share >= lo) & (share <= hi))[big].sum()), classes=int(big.sum()),
                             mean_width_pp=float(100 * (hi - lo)[big].mean()))
        out[f"split_fix/{k}"] = float(np.mean(fix_only))
        out[f"split_corr/{k}"] = float(np.mean(corr))
    return out, ci


def cohort(name, b, y, p, months, want_ci=True):
    C = int(max(y.max(), p.max())) + 1
    rows, cis = {}, {}
    for m in np.unique(months):
        t = months == m
        res, ci = month_curves(b[t].astype(float), y[t], p[t], int(m), C, want_ci)
        rows[str(m)] = res
        cis[str(m)] = ci
        print(name, m, f"none={res['none']:.2f} top100={res.get('top/100', float('nan')):.2f} "
              f"team100={res.get('team/100', float('nan')):.2f} corr100={res.get('split_corr/100', float('nan')):.2f}", flush=True)
    keys = rows[next(iter(rows))].keys()
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
    return dict(months=rows, mean=mean, ci=cis)


def scale(b, y, p):
    C = int(max(y.max(), p.max())) + 1
    sizes = [25_000, 50_000, 100_000, 170_000, 400_000, 1_000_000, len(y)]
    fracs = [1e-4, 5e-4, 1e-3, 5e-3]
    rng = np.random.default_rng(424242)
    table = {}
    for n in sizes:
        draws = 1 if n == len(y) else 10
        acc = []
        for _ in range(draws):
            idx = np.arange(len(y)) if n == len(y) else rng.choice(len(y), n, replace=False)
            bb, yy, pp = b[idx].astype(float), y[idx], p[idx]
            total = bb.sum()
            truth = np.bincount(yy, weights=bb, minlength=C)
            model = np.bincount(pp, weights=bb, minlength=C)
            order = np.argsort(-bb, kind="stable")
            row = dict(none=err(model, truth, total), max_flow_pct=float(100 * bb.max() / total),
                       top1pct_bytes_pct=float(100 * bb[order[:max(1, n // 100)]].sum() / total))
            fix = lambda ids: err(model - np.bincount(pp[ids], weights=bb[ids], minlength=C)
                                  + np.bincount(yy[ids], weights=bb[ids], minlength=C), truth, total)
            row["fixed100"] = fix(order[:100])
            for f in fracs:
                row[f"frac{f:g}"] = fix(order[:max(1, int(round(n * f)))])
            acc.append(row)
        table[str(n)] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        print("scale", n, {k: round(v, 3) for k, v in table[str(n)].items()}, flush=True)
    return table


def main():
    t0 = time.time()
    fb = np.load(R / "fresh/bytes.npy")
    fy = np.load(R / "fresh/y.npy")
    fm = np.load(R / "fresh/month.npy")
    fp = np.load(R / "fresh_results/always.npy")
    assert len(fb) == len(fy) == len(fm) == len(fp) == 2_371_448
    out = {"protocol": "PROTOCOL.md", "budgets": BUDGETS, "offsets": OFFSETS, "bootstrap": BOOT}
    out["accurate_main_test"] = cohort("accurate", fb, fy, fp, fm)
    test = R / "matched/test"
    ty, tm, tid = (np.load(test / f"{k}.npy") for k in ("y", "month", "id"))
    with np.load(R / "temporal_raw_bytes.npz") as z:
        assert np.array_equal(z["id"], tid)
        tb = z["bytes"]
    stale = {}
    for seed, folder in [("9511", "results"), ("9512", "results_s9512"), ("9513", "results_s9513")]:
        tp = np.load(R / f"matched/{folder}/past/whole/predictions.npy")
        stale[seed] = cohort(f"stale{seed}", tb, ty, tp, tm)
    keys = stale["9511"]["mean"].keys()
    out["stale_past_models"] = dict(seeds=stale, mean={k: float(np.mean([stale[s]["mean"][k] for s in stale])) for k in keys})
    out["scale_accurate_main_test"] = scale(fb, fy, fp)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("done", out["elapsed_s"])


if __name__ == "__main__":
    main()
