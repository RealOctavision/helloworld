"""Why does domain supervision help more under time shift? Per service: how much its domain (SNI group) mix shifted between
the past training base rows and the XS Mar-May 2025 test rows, vs the domain-minus-wide F1 gain (mean over available seeds).
    <venv python> mechanism.py
Output: mechanism.json"""
import json
from pathlib import Path
import numpy as np
import tables
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; C = 53
R = H.parent / '2026-11-18_report_followup/remote/matched/test'
XS = '<project>/tmp/overnight_1127/XS.h5'
G = json.loads((H / 'code/groups.json').read_text()); owner = np.array(G['owner']); names = G['names']; counts = np.array(G['counts'], float)
y = np.load(R / 'y.npy').astype('i8'); ids = np.load(R / 'id.npy')
cache = H / 'test_sni.npy'
if not cache.exists():
    sni, got = [], []
    with tables.open_file(XS) as h:
        for n in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
            if int(n.name[1:7]) in (202503, 202504, 202505):
                sni.append(n.read(field='QUIC_SNI')); got.append(n.read(field='ID').astype('i8'))
    sni, got = np.concatenate(sni), np.concatenate(got)
    assert np.array_equal(got, ids)
    np.save(cache, sni)
sni = np.load(cache).astype('S')
# map test rows to their service's past-only groups (exact SNI match among the service's top groups, else *other*)
tg = np.full(len(y), -1)
for c in range(C):
    gs = np.flatnonzero(owner == c); rows = np.flatnonzero(y == c)
    lut = {names[g].encode(): g for g in gs if names[g] != '*other*'}
    other = [g for g in gs if names[g] == '*other*'][0]
    tg[rows] = [lut.get(s, other) for s in sni[rows]]
def js(p, q):
    m = (p + q) / 2; f = lambda a: np.sum(np.where(a > 0, a * np.log2(np.maximum(a, 1e-300) / np.maximum(m, 1e-300)), 0))
    return (f(p) + f(q)) / 2
per = lambda p: (lambda cm: 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1))(np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(float))
seeds = [s for s in ('815', '816', '817') if (H / f'code/pg{s}/test_pred.npy').exists() and (H / f'code/pw{s}/test_pred.npy').exists()]
gain = 100 * np.mean([per(np.load(H / f'code/pg{s}/test_pred.npy').astype('i8')) - per(np.load(H / f'code/pw{s}/test_pred.npy').astype('i8')) for s in seeds], 0)
wide = 100 * np.mean([per(np.load(H / f'code/pw{s}/test_pred.npy').astype('i8')) for s in seeds], 0)
rows = []
for c in range(C):
    gs = np.flatnonzero(owner == c); other = [g for g in gs if names[g] == '*other*'][0]
    p = counts[gs] / counts[gs].sum(); q = np.bincount(tg[y == c], minlength=len(owner))[gs].astype(float); n = q.sum(); q = q / max(n, 1)
    k = list(gs).index(other)
    rows.append(dict(service=c, test_rows=int(n), groups=int(len(gs) - 1), js=float(js(p, q)), other_train=float(p[k]), other_test=float(q[k]),
                     other_rise=float(q[k] - p[k]), gain=float(gain[c]), wide_f1=float(wide[c])))
out = dict(seeds=seeds, services=rows, correlations={})
for key in ('js', 'other_test', 'other_rise', 'groups', 'wide_f1'):
    v = np.array([r[key] for r in rows]); rho, pv = spearmanr(v, gain)
    bt = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        i = rng.integers(0, C, C); bt.append(spearmanr(v[i], gain[i])[0])
    out['correlations'][key] = dict(spearman=float(rho), p=float(pv), ci=np.nanpercentile(bt, [2.5, 97.5]).tolist())
js_v = np.array([r['js'] for r in rows]); hi = js_v >= np.median(js_v)
out['split_by_js_median'] = dict(high_shift_gain=float(gain[hi].mean()), low_shift_gain=float(gain[~hi].mean()), median_js=float(np.median(js_v)))
print(json.dumps({k: v for k, v in out.items() if k != 'services'}, indent=1))
(H / 'mechanism.json').write_text(json.dumps(out, indent=1) + '\n')
