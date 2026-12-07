"""Flow-level view: recall of wide vs domain heads on test flows whose SNI is one of the service's past top groups ('seen')
vs flows whose SNI fell into the service's '*other*' bucket ('rare/new'), per seed, with day-bootstrap CIs on the gain.
Output: mechanism_flow.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; C = 53
R = H.parent / '2026-11-18_report_followup/remote/matched/test'
G = json.loads((H / 'code/groups.json').read_text()); owner = np.array(G['owner']); names = G['names']
y = np.load(R / 'y.npy').astype('i8'); day = np.unique(np.load(R / 'day.npy'), return_inverse=True)[1]; D = day.max() + 1
sni = np.load(H / 'test_sni.npy').astype('S')
seen = np.zeros(len(y), bool)
for c in range(C):
    rows = np.flatnonzero(y == c); top = {names[g].encode() for g in np.flatnonzero(owner == c) if names[g] != '*other*'}
    seen[rows] = [s in top for s in sni[rows]]
B = np.random.default_rng(0).integers(0, D, (1000, D))
seeds = [s for s in ('815', '816', '817') if (H / f'code/pg{s}/test_pred.npy').exists() and (H / f'code/pw{s}/test_pred.npy').exists()]
out = dict(seeds=seeds, seen_share=float(seen.mean()), groups={})
for name, m in (('seen', seen), ('rare_new', ~seen)):
    # macro recall over services (each service weighted equally), so big services don't dominate
    def mrec(ok, mask, dsel=None):
        num = np.zeros((D, C)); den = np.zeros((D, C))
        np.add.at(num, (day[mask], y[mask]), ok[mask]); np.add.at(den, (day[mask], y[mask]), 1)
        return num, den
    res = {}
    for arm in ('pw', 'pg'):
        ok = np.mean([np.load(H / f'code/{arm}{s}/test_pred.npy').astype('i8') == y for s in seeds], 0)
        res[arm] = mrec(ok, m)
    def score(k):
        nw, dw = res['pw']; ng, dg = res['pg']
        if k is None: sl = slice(None)
        else: sl = k
        a, b, d = ng[sl].sum(0), nw[sl].sum(0), dg[sl].sum(0); v = d > 0
        return 100 * (a[v] / d[v]).mean(), 100 * (b[v] / d[v]).mean()
    g, w = score(None); bt = [np.subtract(*score(k)) for k in B]
    out['groups'][name] = dict(flows=int(m.sum()), services=int((np.bincount(y[m], minlength=C) > 0).sum()), wide_macro_recall=w, domain_macro_recall=g,
                               gain=g - w, ci=np.percentile(bt, [2.5, 97.5]).tolist())
print(json.dumps(out, indent=1)); (H / 'mechanism_flow.json').write_text(json.dumps(out, indent=1) + '\n')
