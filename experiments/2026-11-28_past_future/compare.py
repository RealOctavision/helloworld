"""Past-only wide (pw815) vs domain (pg815) on XS Mar-May 2025: overall, monthly, paired day bootstrap."""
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
P = {k: np.load(H / f'code/{k}/test_pred.npy').astype('i8') for k in ['pw815', 'pg815']}
out = {}
for k, p in P.items():
    out[k] = dict(macro_f1=100 * f1(cms(p).sum(0)), accuracy=100 * float((p == y).mean()),
                  by_month={str(m): 100 * f1(np.bincount(y[mon == m] * C + p[mon == m], minlength=C * C).reshape(C, C)) for m in np.unique(mon)})
a, b = cms(P['pg815']), cms(P['pw815'])
bt = 100 * np.array([f1(a[k].sum(0)) - f1(b[k].sum(0)) for k in B])
out['domain_minus_wide'] = dict(diff=out['pg815']['macro_f1'] - out['pw815']['macro_f1'], ci=np.percentile(bt, [2.5, 97.5]).tolist())
fa = f1(np.bincount(y * C + P['pg815'], minlength=C * C).reshape(1, C, C))[0]
per = lambda p: (lambda cm: 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1))(np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(float))
d = 100 * (per(P['pg815']) - per(P['pw815'])); out['services_up'] = int((d > 0).sum())
print(json.dumps(out, indent=1, default=float)); (H / 'result.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
