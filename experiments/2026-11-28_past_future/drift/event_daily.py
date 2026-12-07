"""Pinpoint the Feb-2025 shift: daily client-stack shares (M sample, natural rows, weighted) and daily accuracy / Macro-F1 of the
past-only models on XS (Jan 1 - Mar 31 2025). Output: event_daily.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, XS, cm, load, macro_f1, pred, weights  # noqa: E402
T = {41: 'psk', 65037: 'ech', 17513: 'alps_old', 42: 'early_data', 18: 'sct'}
y, day, nat, et = (np.asarray(a) for a in load('y', 'day', 'natural', 'ext_type')); w = weights()
out = dict(m_shares={}, xs={})
for d in np.unique(day):
    if not 20250101 <= d <= 20250331: continue
    k = (day == d) & nat
    out['m_shares'][str(d)] = {v: float(np.average((et[k] == t).any(1), weights=w[k])) for t, v in T.items()}
yx, dx, etx = (np.asarray(a) for a in load('y', 'day', 'ext_type', base=XS)); wx = weights(XS)
P = {r: pred(r, 'past', 'xs') for r in ('pw815', 'pg815')}
for d in np.unique(dx):
    if not 20250101 <= d <= 20250331: continue
    k = dx == d
    out['xs'][str(d)] = dict(ech=float(np.average((etx[k] == 65037).any(1), weights=wx[k])),
                            **{f'acc_{r}': float(100 * np.average(p[k] == yx[k], weights=wx[k])) for r, p in P.items()},
                            **{f'f1_{r}': macro_f1(cm(yx[k], p[k], wx[k])) for r, p in P.items()})
(H / 'event_daily.json').write_text(json.dumps(out, indent=1) + '\n')
for d, v in out['xs'].items():
    s = out['m_shares'].get(d, {})
    print(d, ' '.join(f'{k}={x:.2f}' for k, x in s.items()), '| xs', ' '.join(f'{k}={x:.2f}' for k, x in v.items()))
