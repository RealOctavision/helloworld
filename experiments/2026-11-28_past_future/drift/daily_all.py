"""Daily accuracy and Macro-F1 of every saved model on the XS sample (all 360 days), for change-point plots. Output: daily_all.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, XS, cm, load, macro_f1, pred, weights  # noqa: E402
y, d = (np.asarray(a) for a in load('y', 'day', base=XS)); w = weights(XS)
days = np.unique(d); out = dict(days=days.tolist(), models={})
for run, win in [('pw815', 'past'), ('pg815', 'past'), ('pw815w9', 'w9'), ('pg815w9', 'w9'), ('pw815w6', 'w6'), ('pg815w6', 'w6'),
                 ('pw815w3', 'w3'), ('pg815w3', 'w3'), ('pw815w0', 'w0'), ('pg815w0', 'w0')]:
    p = pred(run, win, 'xs'); ok = (p == y)
    acc = np.bincount(np.searchsorted(days, d), weights=w * ok) / np.bincount(np.searchsorted(days, d), weights=w)
    f1 = [macro_f1(cm(y[d == x], p[d == x], w[d == x])) for x in days]
    out['models'][run] = dict(window=win, acc=(100 * acc).tolist(), f1=f1)
(H / 'daily_all.json').write_text(json.dumps(out) + '\n')
# biggest day-over-day accuracy steps (7-day mean before vs after) per model
for run, v in out['models'].items():
    a = np.array(v['acc']); s = np.array([a[i:i + 7].mean() - a[max(0, i - 7):i].mean() for i in range(7, len(a) - 7)])
    top = np.argsort(-np.abs(s))[:6]
    print(run, [(int(days[i + 7]), round(float(s[i]), 1)) for i in sorted(top)])
