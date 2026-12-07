"""PROTOCOL.md part A verdict: paired day-bootstrap Macro-F1 differences between the MPS runs
g815m (domain groups), r815m (within-service shuffled groups) and w815m (wide head), main test, before the reranker."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; E = H.parent.parent; C = 53
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
D = day.max() + 1; B = np.random.default_rng(0).integers(0, D, (1000, D))
def cms(p):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
runs = {'g815m': H / 'mps_g/g815m', 'r815m': H / 'mps_r/r815m', 'w815m': H / 'mps_g/w815m'}
cm = {k: cms(np.load(v / 'test_pred.npy').astype('i8')) for k, v in runs.items() if (v / 'test_pred.npy').exists()}
out = {k: 100 * f1(v.sum(0)) for k, v in cm.items()}
print({k: round(v, 3) for k, v in out.items()})
def diff(a, b):
    d = 100 * (f1(cm[a].sum(0)) - f1(cm[b].sum(0))); bt = 100 * np.array([f1(cm[a][k].sum(0)) - f1(cm[b][k].sum(0)) for k in B])
    lo, hi = np.percentile(bt, [2.5, 97.5]); print(f'{a} - {b}: {d:+.2f} ({lo:+.2f} ~ {hi:+.2f})'); return dict(diff=float(d), ci=[float(lo), float(hi)])
res = {'macro_f1': out}
for a, b in [('g815m', 'r815m'), ('r815m', 'w815m'), ('g815m', 'w815m')]:
    if a in cm and b in cm: res[f'{a}-{b}'] = diff(a, b)
if 'g815m-r815m' in res:
    g = res['g815m-r815m']
    verdict = 'domain meaning' if g['diff'] >= .2 and g['ci'][0] > 0 else ('capacity' if 'r815m-w815m' in res and res['r815m-w815m']['diff'] >= .3 and g['ci'][0] <= 0 <= g['ci'][1] else 'unclear')
    res['verdict'] = verdict; print('verdict:', verdict)
(H / 'trackA_result.json').write_text(json.dumps(res, indent=1) + '\n')
