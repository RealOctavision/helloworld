"""Domain vs within-service shuffled sub-labels over the MPS seed pairs (815, 816): per-seed and mean paired differences
with the same day bootstrap as compare_trackA.py."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; E = H.parent.parent; C = 53
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
D = day.max() + 1; B = np.random.default_rng(0).integers(0, D, (1000, D))
def cms(path):
    p = np.load(path).astype('i8'); cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
out = {}; boots = []; diffs = []
for s in ['815', '816']:
    g, r = cms(H / f'mps_g/g{s}m/test_pred.npy'), cms(H / f'mps_r/r{s}m/test_pred.npy')
    d = 100 * (f1(g.sum(0)) - f1(r.sum(0))); bt = 100 * np.array([f1(g[k].sum(0)) - f1(r[k].sum(0)) for k in B])
    out[s] = dict(domain=100 * f1(g.sum(0)), random=100 * f1(r.sum(0)), diff=d, ci=np.percentile(bt, [2.5, 97.5]).tolist())
    diffs.append(d); boots.append(bt); print(s, {k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in out[s].items()})
mb = np.mean(boots, 0); out['mean'] = dict(diff=float(np.mean(diffs)), ci=np.percentile(mb, [2.5, 97.5]).tolist(), both_positive=bool(all(d > 0 for d in diffs)))
print('mean', out['mean']); (H / 'trackA_seeds.json').write_text(json.dumps(out, indent=1) + '\n')
