"""RQ4 cheap updates of the past-only runs on the XS evaluation sample (target = XS Mar-May 2025, population-weighted):
  frozen   : saved model + its frozen bias (calibrated on XS Jan)
  em       : label-free prior adaptation (Saerens EM) per target month; source prior = mean posterior on XS Jan
  recal_*  : refit the additive class bias (fit_bias.fit, same coordinate sweeps) on k labelled natural XS rows from
             post = Feb 17-28 (after the Google shift) or pre = Feb 1-16; k in {500, 2000, all}
Output: rq4_cheap.json"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H)); sys.path.insert(0, str(H.parent / 'code'))
from common import L, XS, cm, load, macro_f1, weights  # noqa: E402
from predict import lengths  # noqa: E402
import core  # noqa: E402
import fit_bias  # noqa: E402
core.C = fit_bias.C = 53

y, month, day, nat, X = (np.asarray(a) for a in load('y', 'month', 'day', 'natural', 'X', base=XS)); w = weights(XS)
lg = lengths(X)
tree = np.asarray(np.load(L / 'xs_code_tree.npy'), 'f4')
tgt = month >= 202503
out = json.loads((H / 'rq4_cheap.json').read_text()) if (H / 'rq4_cheap.json').exists() else {}


def f1(z, k=tgt):
    return macro_f1(cm(y[k], z[k].argmax(1), w[k]))


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


for run in ['pw815', 'pg815', 'pw816', 'pg816', 'pw817', 'pg817']:
    if run in out:
        continue
    b = np.array(json.loads((H.parent / f'code/{run}/frozen.json').read_text())['bias'], 'f4')
    z = .75 * np.asarray(np.load(L / f'xs_{run}.npy'), 'f4') + .25 * tree + b[lg]
    res = dict(frozen=f1(z))
    # EM
    jan = month == 202501
    ps = np.average(softmax(z[jan]), 0, w[jan])
    ze = z.copy()
    for m in (202503, 202504, 202505):
        k = month == m; p = softmax(z[k]); pt = ps.copy()
        for _ in range(100):
            q = p * (pt / ps); q /= q.sum(1, keepdims=True); new = np.average(q, 0, w[k])
            if np.abs(new - pt).max() < 1e-6:
                break
            pt = new
        ze[k] = z[k] + np.log(np.maximum(pt, 1e-12) / ps)
    res['em'] = f1(ze)
    rng = np.random.default_rng(0)
    for name, (lo, hi) in (('post', (20250217, 20250228)), ('pre', (20250201, 20250216))):
        pool = np.flatnonzero((day >= lo) & (day <= hi) & nat & (month == 202502))
        for k in (500, 2000, len(pool)):
            idx = rng.choice(pool, min(k, len(pool)), replace=False)
            b2, _ = fit_bias.fit(z[idx], y[idx].astype('i8'), np.zeros(53, 'f4'))
            res[f'recal_{name}_{"all" if k == len(pool) else k}'] = f1(z + b2)
        res[f'n_{name}'] = int(len(pool))
    out[run] = res
    print(run, {k: round(v, 2) for k, v in res.items()}, flush=True)
    (H / 'rq4_cheap.json').write_text(json.dumps(out, indent=1) + '\n')
