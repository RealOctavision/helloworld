"""3-seed paired comparison of whole-flow models (before the reranker): domain-group CNN (g815/g816/g817) vs the wide-head
CNN with the same seed (2026-11-21_widehead_final/results/{all53,w816,w817}). Main test (day bootstrap, 1,000, same resamples
for every seed) and XS test (point values). Rule: effect = mean >= +0.30pp, 3/3 seeds positive, CI low > 0."""
import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent; C = 53; W = E / '2026-11-21_widehead_final/results'
def cms(y, p, g, D):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (g, y * C + p), 1); return cm.reshape(D, C, C)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8'); day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
D = day.max() + 1; B = np.random.default_rng(0).integers(0, D, (1000, D))
pairs = [('g815', W / 'all53'), ('g816', W / 'w816'), ('g817', W / 'w817')]
diffs, boots, out = [], [], {}
for g, w in pairs:
    a = cms(y, np.load(w / 'test_pred.npy').astype('i8'), day, D); b = cms(y, np.load(H / 'results' / g / 'test_pred.npy').astype('i8'), day, D)
    d = 100 * (f1(b.sum(0)) - f1(a.sum(0))); bt = 100 * np.array([f1(b[k].sum(0)) - f1(a[k].sum(0)) for k in B])
    xs = 100 * (json.load(open(H / 'results' / g / 'xs_test.json'))['overall']['macro_f1'] - json.load(open(w / 'xs_test.json'))['overall']['macro_f1'])
    diffs.append(d); boots.append(bt); out[g] = dict(wide=100 * f1(a.sum(0)), domain=100 * f1(b.sum(0)), diff=d, ci=np.percentile(bt, [2.5, 97.5]).tolist(), xs_diff=xs)
    print(f'{g}: wide {100*f1(a.sum(0)):.2f} -> domain {100*f1(b.sum(0)):.2f}  diff {d:+.2f}  CI {np.percentile(bt,2.5):+.2f} ~ {np.percentile(bt,97.5):+.2f}   XS diff {xs:+.2f}')
m = np.mean(diffs); mb = np.mean(boots, 0); lo, hi = np.percentile(mb, [2.5, 97.5])
verdict = 'effect' if m >= .30 and all(d > 0 for d in diffs) and lo > 0 else 'no effect'
print(f'mean {m:+.2f}  CI {lo:+.2f} ~ {hi:+.2f}  -> {verdict}'); out['mean'] = dict(diff=m, ci=[lo, hi], verdict=verdict)
(H / 'seeds_cnn.json').write_text(json.dumps(out, indent=1) + '\n')
