"""Time-split windows (PROTOCOL_v2.md E2), seed 815: Macro-F1 of wide/domain per training window on the same XS Mar-May 2025
test rows; domain-wide with day-bootstrap 95% CI; monthly gains. Output: result_windows.json"""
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
W = {'w0': ('2025-03..05', 0, 'code_w0', '815w0'), 'w3': ('2024-12..2025-02', 3, 'code_w3', '815w3'), 'w6': ('2024-09..11', 6, 'code_w6', '815w6'),
     'w9': ('2024-06..08', 9, 'code_w9', '815w9'), 'main': ('2024-06..12', 6, 'code', '815')}
out = {}
for k, (months, gap, code, tag) in W.items():
    pw = np.load(H / code / f'pw{tag}/test_pred.npy').astype('i8'); pg = np.load(H / code / f'pg{tag}/test_pred.npy').astype('i8')
    a, b = cms(pg), cms(pw); bt = 100 * np.array([f1(a[i].sum(0)) - f1(b[i].sum(0)) for i in B])
    rows = json.loads((H / code / 'protocol.json').read_text())['splits']['train']['rows']
    out[k] = dict(train_months=months, gap_months_mid=gap, train_rows=rows, wide=100 * f1(b.sum(0)), domain=100 * f1(a.sum(0)),
                  gain=100 * (f1(a.sum(0)) - f1(b.sum(0))), ci=np.percentile(bt, [2.5, 97.5]).tolist(),
                  acc_wide=100 * float((pw == y).mean()), acc_domain=100 * float((pg == y).mean()),
                  monthly_gain={str(m): 100 * (f1(np.bincount(y[mon == m] * C + pg[mon == m], minlength=C * C).reshape(C, C)) -
                                               f1(np.bincount(y[mon == m] * C + pw[mon == m], minlength=C * C).reshape(C, C))) for m in np.unique(mon)})
    print(k, months, rows, round(out[k]['wide'], 2), round(out[k]['domain'], 2), round(out[k]['gain'], 2), [round(x, 2) for x in out[k]['ci']],
          {m: round(v, 2) for m, v in out[k]['monthly_gain'].items()}, flush=True)
(H / 'result_windows.json').write_text(json.dumps(out, indent=1) + '\n')
