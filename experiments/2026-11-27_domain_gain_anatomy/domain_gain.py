import json, sys, numpy as np
from pathlib import Path
E = Path(sys.argv[1]); C = 53
H = E / '2026-11-22_domain_cnn'; W = E / '2026-11-21_widehead_final/results'
g = json.loads((H / 'groups.json').read_text())
owner = np.asarray(g['owner']); counts = np.asarray(g['counts'], float)
print('groups', len(owner), 'keys top/min_rows', type(g['top']), g['min_rows'])
ngroups = np.bincount(owner, minlength=C)
# domain diversity: entropy (exp) of group count distribution within service, excluding 'other' handled as a group
div = np.zeros(C)
for c in range(C):
    w = counts[owner == c]; w = w[w > 0]; p = w / w.sum() if w.sum() else np.array([1.])
    div[c] = np.exp(-(p * np.log(p)).sum())
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
def stats(p):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C).astype(float)
    tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(cm.sum(0) + cm.sum(1) > 0, 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1), 0)
    return f1, prec, rec, cm
D = []; P = []; Rr = []; CMd = np.zeros((C, C))
for gs, w in [('g815', W / 'all53'), ('g816', W / 'w816'), ('g817', W / 'w817')]:
    a = stats(np.load(w / 'test_pred.npy').astype('i8')); b = stats(np.load(H / 'results' / gs / 'test_pred.npy').astype('i8'))
    D.append(100 * (b[0] - a[0])); P.append(100 * (b[1] - a[1])); Rr.append(100 * (b[2] - a[2])); CMd += (b[3] - a[3]) / 3
d = np.mean(D, 0); dp = np.mean(P, 0); dr = np.mean(Rr, 0)
n_true = np.bincount(y, minlength=C)
names = json.loads((E / '2026-11-18_final_headtohead/test/../classes.json').read_text()) if (E / '2026-11-18_final_headtohead/classes.json').exists() else None
print('mean dF1 %.3f, positive in all 3 seeds: %d/53' % (d.mean(), (np.min(D, 0) > 0).sum()))
def corr(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return np.corrcoef(ra, rb)[0, 1]
print('Spearman dF1 vs #groups %.2f, vs diversity %.2f, vs log class size %.2f' % (corr(d, ngroups), corr(d, div), corr(d, np.log(n_true))))
# split by diversity
for lab, m in [('diversity<=2', div <= 2), ('2<div<=5', (div > 2) & (div <= 5)), ('div>5', div > 5)]:
    print(f'{lab}: n={m.sum()} mean dF1 {d[m].mean():+.2f}  dPrec {dp[m].mean():+.2f}  dRec {dr[m].mean():+.2f}')
order = np.argsort(-d)
print('top gains:', [(int(c), round(d[c], 2), int(ngroups[c]), round(div[c], 1), int(n_true[c])) for c in order[:8]])
print('worst:', [(int(c), round(d[c], 2), int(ngroups[c]), round(div[c], 1), int(n_true[c])) for c in order[-5:]])
# which confusion cells shrank most (off-diagonal, averaged over seeds)
off = CMd.copy(); np.fill_diagonal(off, 0)
idx = np.dstack(np.unravel_index(np.argsort(off.ravel()), off.shape))[0][:8]
print('largest error reductions (true->pred, delta count):', [(int(i), int(j), round(off[i, j])) for i, j in idx])
print('total off-diag change', round(off.sum()))
