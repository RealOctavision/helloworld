"""Time-shift confirmation: wide (pw), domain (pg), random sub-labels (pr) for each available seed on XS Mar-May 2025.
Reports per-run Macro-F1/accuracy/monthly, paired day-bootstrap CIs for domain-wide and domain-random (per seed and seed-averaged)."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parent / '2026-11-18_report_followup/remote/matched/test'; C = 53
y = np.load(R / 'y.npy').astype('i8'); mon = np.load(R / 'month.npy')
day = np.unique(np.load(R / 'day.npy'), return_inverse=True)[1]; D = day.max() + 1
B = np.random.default_rng(0).integers(0, D, (1000, D))
def cms(p): cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
runs = {k: np.load(H / f'code/{k}/test_pred.npy').astype('i8') for k in
        [f'{a}{s}' for s in (815, 816, 817) for a in ('pw', 'pg', 'pr')] if (H / f'code/{k}/test_pred.npy').exists()}
cm = {k: cms(p) for k, p in runs.items()}
out = {'runs': {k: dict(macro_f1=100 * f1(cm[k].sum(0)), accuracy=100 * float((p == y).mean()),
                        by_month={str(m): 100 * f1(np.bincount(y[mon == m] * C + p[mon == m], minlength=C * C).reshape(C, C)) for m in np.unique(mon)})
               for k, p in runs.items()}}
def boot(pairs):  # mean over seeds of (a - b), bootstrap days jointly
    d = np.mean([f1(cm[a].sum(0)) - f1(cm[b].sum(0)) for a, b in pairs])
    bt = np.array([np.mean([f1(cm[a][k].sum(0)) - f1(cm[b][k].sum(0)) for a, b in pairs]) for k in B])
    return dict(diff=100 * d, ci=(100 * np.percentile(bt, [2.5, 97.5])).tolist(), seeds=[a[2:] for a, b in pairs])
for name, a, b in [('domain_minus_wide', 'pg', 'pw'), ('domain_minus_random', 'pg', 'pr'), ('random_minus_wide', 'pr', 'pw')]:
    pairs = [(a + s, b + s) for s in ('815', '816', '817') if a + s in runs and b + s in runs]
    if pairs:
        out[name] = {p[0][2:]: boot([p]) for p in pairs} | {'mean': boot(pairs)}
print(json.dumps(out, indent=1, default=float)); (H / 'result_all.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
