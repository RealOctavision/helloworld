"""Group-level view (seen domains only): for each past top group with >=200 test flows, recall gain (domain - wide, mean over
seeds) vs the group's share of its service in training (minority vs majority) and the change of that share in the test months.
Output: mechanism_group.json"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; C = 53
R = H.parent / '2026-11-18_report_followup/remote/matched/test'
G = json.loads((H / 'code/groups.json').read_text()); owner = np.array(G['owner']); names = G['names']; counts = np.array(G['counts'], float)
y = np.load(R / 'y.npy').astype('i8'); sni = np.load(H / 'test_sni.npy').astype('S')
seeds = [s for s in ('815', '816', '817') if (H / f'code/pg{s}/test_pred.npy').exists() and (H / f'code/pw{s}/test_pred.npy').exists()]
okw = np.mean([np.load(H / f'code/pw{s}/test_pred.npy').astype('i8') == y for s in seeds], 0)
okg = np.mean([np.load(H / f'code/pg{s}/test_pred.npy').astype('i8') == y for s in seeds], 0)
rows = []
for c in range(C):
    gs = np.flatnonzero(owner == c); tr_tot = counts[gs].sum(); idx = np.flatnonzero(y == c); te_tot = len(idx)
    if len(gs) < 3: continue  # need at least two named groups to talk about minority/majority
    for g in gs:
        if names[g] == '*other*': continue
        m = idx[sni[idx] == names[g].encode()]
        if len(m) < 200: continue
        rows.append(dict(service=c, group=names[g], test_flows=int(len(m)), train_share=counts[g] / tr_tot, test_share=len(m) / te_tot,
                         wide=100 * okw[m].mean(), domain=100 * okg[m].mean()))
for r in rows:
    r['gain'] = r['domain'] - r['wide']; r['share_ratio'] = float(np.log(r['test_share'] / r['train_share']))
v = lambda k: np.array([r[k] for r in rows])
out = dict(seeds=seeds, n_groups=len(rows), services=len({r['service'] for r in rows}), corr={})
for k in ('train_share', 'share_ratio', 'wide'):
    rho, p = spearmanr(v(k), v('gain')); out['corr'][k] = dict(spearman=float(rho), p=float(p))
ts = v('train_share'); q = np.quantile(ts, [1 / 3, 2 / 3])
out['by_train_share_tercile'] = [dict(range=[float(a), float(b)], mean_gain=float(v('gain')[(ts >= a) & (ts <= b)].mean()), groups=int(((ts >= a) & (ts <= b)).sum()))
                                 for a, b in ((0, q[0]), (q[0], q[1]), (q[1], 1))]
sr = v('share_ratio')
out['by_share_change'] = dict(grew=float(v('gain')[sr > 0.2].mean()), stable=float(v('gain')[np.abs(sr) <= 0.2].mean()), shrank=float(v('gain')[sr < -0.2].mean()),
                              counts=[int((sr > 0.2).sum()), int((np.abs(sr) <= 0.2).sum()), int((sr < -0.2).sum())])
print(json.dumps(out, indent=1)); (H / 'mechanism_group.json').write_text(json.dumps(dict(out, rows=rows), indent=1, default=float) + '\n')
