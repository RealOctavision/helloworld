"""Paired comparison of whole-flow models (before any reranker) against the wide-head seed-815 model
(2026-11-21_widehead_final/results/all53): main test and XS test, day bootstrap (1,000) on the main test, month on XS.
usage: python compare_cnn.py RUN [RUN ...]   (RUN = folder in results/)"""
import json, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent; C = 53; W = E / '2026-11-21_widehead_final/results/all53'
def cms(y, p, g, D):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (g, y * C + p), 1); return cm.reshape(D, C, C)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
out = {}
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8'); day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
base = np.load(W / 'test_pred.npy').astype('i8'); assert abs(100 * f1(cms(y, base, np.zeros_like(y), 1).sum(0)) - 100 * json.load(open(W / 'test.json'))['overall']['macro_f1']) < 1e-6, 'row order'
D = day.max() + 1; B = np.random.default_rng(0).integers(0, D, (1000, D)); cb = cms(y, base, day, D)
for r in sys.argv[1:]:
    p = np.load(H / 'results' / r / 'test_pred.npy').astype('i8'); cm = cms(y, p, day, D)
    d = 100 * (f1(cm.sum(0)) - f1(cb.sum(0))); bt = 100 * np.array([f1(cm[b].sum(0)) - f1(cb[b].sum(0)) for b in B]); lo, hi = np.percentile(bt, [2.5, 97.5])
    fb, fr = f1(cb.sum(0)[None])[0], f1(cm.sum(0)[None])[0]
    per = 100 * (np.diagonal(cm.sum(0)) * 2 / np.maximum(cm.sum(0).sum(0) + cm.sum(0).sum(1), 1) - np.diagonal(cb.sum(0)) * 2 / np.maximum(cb.sum(0).sum(0) + cb.sum(0).sum(1), 1))
    names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']; o = np.argsort(per)
    print(f'{r:7s} test {100*fb:.2f} -> {100*fr:.2f}  diff {d:+.2f}  day CI {lo:+.2f} ~ {hi:+.2f}  up {int((per>0).sum())}/53')
    print('   most up  ', ', '.join(f'{names[i]} {per[i]:+.1f}' for i in o[::-1][:6])); print('   most down', ', '.join(f'{names[i]} {per[i]:+.1f}' for i in o[:4]))
    out[r] = dict(test=100 * fr, base=100 * fb, diff=d, ci=[lo, hi], per_service=dict(zip(names, per.tolist())))
(H / 'compare_cnn.json').write_text(json.dumps(out, indent=1) + '\n')
