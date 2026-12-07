"""Paired comparison of reranker variants against the reproduced ens3 reranker (runs/base), on test and blind.
Day bootstrap (1,000 resamples) of the Macro-F1 difference; the same resamples for every variant.
usage: python compare.py VARIANT [VARIANT ...]"""
import json, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent; C = 53
ENS = E / '2026-11-22_widehead_macro95/seeds/ens3/cache'

def cms(y, p, day, D):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)

def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)

out = {}
for part in ('test', 'blind'):
    y = np.load(ENS / part / 'y.npy').astype('i8'); day = np.load(ENS / part / 'day.npy')
    _, day = np.unique(day, return_inverse=True); D = day.max() + 1
    rng = np.random.default_rng(0); B = rng.integers(0, D, (1000, D))
    base = cms(y, np.load(H / f'runs/base/{part}_pred.npy').astype('i8'), day, D)
    for v in sys.argv[1:]:
        cm = cms(y, np.load(H / f'runs/{v}/{part}_pred.npy').astype('i8'), day, D)
        diff = 100 * (f1(cm.sum(0)) - f1(base.sum(0)))
        boot = 100 * np.array([f1(cm[b].sum(0)) - f1(base[b].sum(0)) for b in B])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[f'{v}/{part}'] = dict(macro_f1=100 * f1(cm.sum(0)), base=100 * f1(base.sum(0)), diff=diff, ci=[lo, hi])
        print(f'{part:5s} {v:12s} {100*f1(base.sum(0)):.2f} -> {100*f1(cm.sum(0)):.2f}  diff {diff:+.2f}  day CI {lo:+.2f} ~ {hi:+.2f}  (days {D})', flush=True)
(H / 'compare.json').write_text(json.dumps(out, indent=1) + '\n')
