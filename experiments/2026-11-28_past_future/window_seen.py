"""Per window: share of test flows whose SNI is one of the window's named domain groups ('seen'), and macro recall gain
(domain - wide, seed 815) on seen vs rare/new flows. Usage: <venv python> window_seen.py w0 w9 main ..."""
import json
import sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; C = 53
R = H.parent / '2026-11-18_report_followup/remote/matched/test'
y = np.load(R / 'y.npy').astype('i8'); sni = np.load(H / 'test_sni.npy').astype('S')
def per_rec(ok, m):
    num = np.bincount(y[m], weights=ok[m], minlength=C); den = np.bincount(y[m], minlength=C); v = den > 0
    return 100 * (num[v] / den[v]).mean()
def f1(p):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C); return 100 * (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()
out = {}
for w in sys.argv[1:]:
    code = H / ('code' if w == 'main' else f'code_{w}'); G = json.loads((code / 'groups.json').read_text())
    owner, names = np.array(G['owner']), G['names']
    seen = np.zeros(len(y), bool)
    for c in range(C):
        rows = np.flatnonzero(y == c); top = {names[g].encode() for g in np.flatnonzero(owner == c) if names[g] != '*other*'}
        seen[rows] = [s in top for s in sni[rows]]
    tag = '815' if w == 'main' else f'815{w}'
    pw = np.load(code / f'pw{tag}/test_pred.npy').astype('i8'); pg = np.load(code / f'pg{tag}/test_pred.npy').astype('i8')
    out[w] = dict(seen_share=float(seen.mean()), wide=f1(pw), domain=f1(pg), gain=f1(pg) - f1(pw),
                  seen_gain=per_rec(pg == y, seen) - per_rec(pw == y, seen), new_gain=per_rec(pg == y, ~seen) - per_rec(pw == y, ~seen),
                  wide_seen=per_rec(pw == y, seen), wide_new=per_rec(pw == y, ~seen))
    print(w, {k: round(v, 3) for k, v in out[w].items()}, flush=True)
(H / 'window_seen.json').write_text(json.dumps(out, indent=1) + '\n')
