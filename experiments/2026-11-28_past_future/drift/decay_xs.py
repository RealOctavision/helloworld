"""RQ1 on the XS evaluation sample (no XS row is a training row of any saved model): Macro-F1 and accuracy of each saved model
for every month, population-weighted. XS Jan / Feb are the calibration / selection months of every model (bias fitted there).
Output: decay_xs.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, L, MONTHS, XS, cm, load, macro_f1, pred, weights  # noqa: E402
y, month = (np.asarray(a) for a in load('y', 'month', base=XS)); w = weights(XS)
models = [(f'p{a}{s}', 'past') for s in (815, 816, 817) for a in 'wgr'] + [(f'p{a}815{x}', x) for x in ('w0', 'w3', 'w6', 'w9') for a in 'wg'] + [(f'p{a}{s}w9', 'w9') for s in (816, 817) for a in 'wg']
out = json.loads((H / 'decay_xs.json').read_text()) if (H / 'decay_xs.json').exists() else {}
for run, win in models:
    if run in out or not (L / f'xs_{run}.npy').exists() or not (L / f'xs_code{"" if win == "past" else "_" + win}_tree.npy').exists():
        continue
    p = pred(run, win, 'xs'); res, acc = {}, {}
    for m in MONTHS:
        k = month == m; res[str(m)] = macro_f1(cm(y[k], p[k], w[k])); acc[str(m)] = float(100 * np.average(p[k] == y[k], weights=w[k]))
    out[run] = dict(window=win, by_month=res, acc_by_month=acc)
    print(run, ' '.join(f'{v:.1f}' for v in res.values()), flush=True)
    (H / 'decay_xs.json').write_text(json.dumps(out, indent=1) + '\n')
