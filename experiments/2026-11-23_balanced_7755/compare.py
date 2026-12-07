"""Balanced-data control vs the wide-head seed-815 model (2026-11-21_widehead_final/results/all53), same structure, same seed.
Main test (2,371,448 flows), day bootstrap (1,000) for the Macro-F1 difference, per-service F1 / precision / recall and the
number of training rows each service had in the joint stage (original) vs here (7,755).
usage: python compare.py [RUN]   (RUN = folder in this directory, default bal815) -> compare.json"""
import json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent; E = H.parent; C = 53
RUN = H / (sys.argv[1] if len(sys.argv) > 1 else 'bal815')
W = E / '2026-11-21_widehead_final/results/all53'
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
orig_rows = json.loads((E / '2026-11-22_domain_cnn/protocol.json').read_text())['splits']['train']['support']
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
D = day.max() + 1


def cms(p):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)


def per_class(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); pred = cm.sum(-2); true = cm.sum(-1)
    f1 = np.where(pred + true > 0, 2 * tp / np.maximum(pred + true, 1), 0)
    return f1, tp / np.maximum(pred, 1), tp / np.maximum(true, 1)


base = np.load(W / 'test_pred.npy').astype('i8'); new = np.load(RUN / 'test_pred.npy').astype('i8')
cb, cn = cms(base), cms(new)
fb, pb, rb = per_class(cb.sum(0)); fn, pn, rn = per_class(cn.sum(0))
assert abs(100 * fb.mean() - 100 * json.loads((W / 'test.json').read_text())['overall']['macro_f1']) < 1e-6, 'row order'
assert abs(100 * fn.mean() - 100 * json.loads((RUN / 'test.json').read_text())['overall']['macro_f1']) < 1e-6, 'row order'
B = np.random.default_rng(0).integers(0, D, (1000, D))
boot = 100 * np.array([per_class(cn[b].sum(0))[0].mean() - per_class(cb[b].sum(0))[0].mean() for b in B])
lo, hi = np.percentile(boot, [2.5, 97.5])
acc_b, acc_n = (base == y).mean(), (new == y).mean()
print(f'test Macro-F1 {100*fb.mean():.2f} -> {100*fn.mean():.2f}  diff {100*(fn.mean()-fb.mean()):+.2f}  day CI {lo:+.2f} ~ {hi:+.2f}')
print(f'accuracy {100*acc_b:.2f} -> {100*acc_n:.2f}   services up {int((fn>fb).sum())}/53')
sel = {k: json.loads((p / 'frozen.json').read_text())['selection_macro_f1'] for k, p in [('base', W), ('new', RUN)]}
print(f"selection {100*sel['base']:.2f} -> {100*sel['new']:.2f}")
o = np.argsort(np.array(orig_rows))
print(f"{'service':24s} {'rows':>8s} {'F1 base':>8s} {'F1 bal':>8s} {'diff':>6s} {'P base':>7s} {'P bal':>7s} {'R base':>7s} {'R bal':>7s}")
for i in o:
    print(f'{names[i]:24s} {orig_rows[i]:8d} {100*fb[i]:8.2f} {100*fn[i]:8.2f} {100*(fn[i]-fb[i]):+6.2f} {100*pb[i]:7.2f} {100*pn[i]:7.2f} {100*rb[i]:7.2f} {100*rn[i]:7.2f}')
groups = {'rows<=36818 (9 smallest)': [i for i in range(C) if orig_rows[i] <= 36818],
          '36818<rows<100000': [i for i in range(C) if 36818 < orig_rows[i] < 100000],
          'rows=100000': [i for i in range(C) if orig_rows[i] == 100000],
          'rows=200000 (backgrounds)': [i for i in range(C) if orig_rows[i] == 200000]}
for g, ix in groups.items():
    print(f'{g:28s} n={len(ix):2d}  F1 {100*fb[ix].mean():.2f} -> {100*fn[ix].mean():.2f}  ({100*(fn[ix].mean()-fb[ix].mean()):+.2f})')
out = dict(run=RUN.name, base=100 * fb.mean(), new=100 * fn.mean(), diff=100 * (fn.mean() - fb.mean()), ci=[lo, hi],
           accuracy=[100 * acc_b, 100 * acc_n], selection=[100 * sel['base'], 100 * sel['new']],
           groups={g: [100 * fb[ix].mean(), 100 * fn[ix].mean(), len(ix)] for g, ix in groups.items()},
           per_service={names[i]: dict(train_rows_original=orig_rows[i], train_rows_balanced=7755, f1=[100 * fb[i], 100 * fn[i]],
                                       precision=[100 * pb[i], 100 * pn[i]], recall=[100 * rb[i], 100 * rn[i]]) for i in range(C)})
(H / 'compare.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
