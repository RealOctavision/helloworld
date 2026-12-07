"""Oversampling grid summary (2026-11-23): data cap {7,755 (bal815), 30k, full} x oversampling strength alpha {0, 0.5, 1},
plus the current recipe (wide-head seed 815: base equal per service on 3.39M M rows, joint sqrt of natural frequency).
Main test Macro-F1 / accuracy / selection, F1 by original train-size group, key services, and a day bootstrap (1,000)
difference against the current recipe. usage: python compare_grid.py -> compare_grid.json"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent; E = H.parent; C = 53
W = E / '2026-11-21_widehead_final/results/all53'
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
orig_rows = np.array(json.loads((E / '2026-11-22_domain_cnn/protocol.json').read_text())['splits']['train']['support'])
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]
D = day.max() + 1
B = np.random.default_rng(0).integers(0, D, (1000, D))
RUNS = [('current', W), ('cap7755', H / 'bal815')] + [(f'{c}_a{a}', H / f'a{a.replace(".", "")}_{c}') for c in ['30k', 'full'] for a in ['0', '0.5', '1']]
KEY = ['usercentrics', 'facebook-messenger', 'dm-de', 'joinhoney', 'connectad', 'google-drive', 'google-imasdk',
       'google-translate', 'google-docs', 'google-fonts', 'default-background', 'google-background']
GROUPS = {'rare9': orig_rows <= 36818, 'mid4': (orig_rows > 36818) & (orig_rows < 100000), 'k100_37': orig_rows == 100000, 'bg3': orig_rows == 200000}


def cms(p):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)


def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)


out = {}
ref = None
for tag, run in RUNS:
    if not (run / 'test_pred.npy').exists():
        print(f'{tag:12s} missing'); continue
    p = np.load(run / 'test_pred.npy').astype('i8'); cm = cms(p); per = f1(cm.sum(0))
    assert abs(per.mean() - json.loads((run / 'test.json').read_text())['overall']['macro_f1']) < 1e-9, tag
    row = dict(test=100 * per.mean(), accuracy=100 * (p == y).mean(),
               selection=100 * json.loads((run / 'frozen.json').read_text())['selection_macro_f1'],
               groups={g: 100 * per[m].mean() for g, m in GROUPS.items()}, key={k: 100 * per[names.index(k)] for k in KEY})
    if ref is None:
        ref = cm
    else:
        bt = 100 * np.array([f1(cm[b].sum(0)).mean() - f1(ref[b].sum(0)).mean() for b in B])
        row['diff_vs_current'] = 100 * (per.mean() - f1(ref.sum(0)).mean()); row['ci'] = np.percentile(bt, [2.5, 97.5]).tolist()
    out[tag] = row
print(f"{'setting':12s} {'test':>6s} {'diff (95% CI)':>22s} {'acc':>6s} {'sel':>6s} {'rare9':>6s} {'mid4':>6s} {'100k':>6s} {'bg3':>6s}")
for tag, r in out.items():
    d = f"{r['diff_vs_current']:+.2f} ({r['ci'][0]:+.2f}~{r['ci'][1]:+.2f})" if 'ci' in r else '-'
    g = r['groups']
    print(f"{tag:12s} {r['test']:6.2f} {d:>22s} {r['accuracy']:6.2f} {r['selection']:6.2f} {g['rare9']:6.2f} {g['mid4']:6.2f} {g['k100_37']:6.2f} {g['bg3']:6.2f}")
print()
print(f"{'service':20s} " + ' '.join(f'{t:>9s}' for t in out))
for k in KEY:
    print(f'{k:20s} ' + ' '.join(f"{out[t]['key'][k]:9.2f}" for t in out))
(H / 'compare_grid.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
