"""RQ1: Macro-F1 of each saved model on every month of the 360-day sample (rows of that model's own training set excluded),
reweighted to the full monthly M population (common.weights). Output: decay.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, L, MONTHS, cm, load, macro_f1, pred, weights  # noqa: E402

y, month = (np.asarray(a) for a in load('y', 'month'))
w = weights()
models = [(f'p{a}{s}', 'past') for s in (815, 816, 817) for a in 'wg'] + [(f'p{a}815{x}', x) for x in ('w0', 'w3', 'w6', 'w9') for a in 'wg']
out = json.loads((H / 'decay.json').read_text()) if (H / 'decay.json').exists() else {}
for run, win in models:
    if run in out or not (L / f'months_{run}.npy').exists():
        continue
    p = pred(run, win)
    intrain = np.load(f'<project>/tmp/drift/months/intrain_{win}.npy')
    res = {}
    for m in MONTHS:
        k = (month == m) & ~intrain
        res[str(m)] = macro_f1(cm(y[k], p[k], w[k]))
    out[run] = dict(window=win, by_month=res, acc_by_month={str(m): float(100 * np.average(p[(month == m) & ~intrain] == y[(month == m) & ~intrain], weights=w[(month == m) & ~intrain])) for m in MONTHS})
    print(run, {k: round(v, 2) for k, v in res.items()}, flush=True)
    (H / 'decay.json').write_text(json.dumps(out, indent=1) + '\n')
