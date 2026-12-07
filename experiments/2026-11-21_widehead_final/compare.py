"""Compare the wide-head recipe run with the original-head reproduction (same seed, same batch order).
python compare.py PACK_DIR   (PACK_DIR holds pack_test_*.npz and pack_xs_test_*.npz from prepare.py)
Writes results/compare.json. Month-cluster bootstrap (12 months, 2,000 resamples) for the test difference."""
import json, sys, zipfile
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
ORIG = H.parent / '2026-11-21_final_recipe_cohorts' / 'results' / 'all53'
NEW = H / 'results' / 'all53'
C = 53


def labels(pack_dir, split):
    P = json.loads((H / 'protocol.json').read_text())
    ys, ms = [], []
    for part in (p for p in P['parts'] if p['split'] == split):
        with np.load(Path(pack_dir) / part['name']) as z:
            ys.append(z['y'].astype('i8')); ms.append(z['month'].astype('i8'))
    return np.concatenate(ys), np.concatenate(ms)


def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)


def confusion(y, p, g, G):
    cm = np.zeros((G, C * C), 'i8'); np.add.at(cm, (g, y * C + p), 1); return cm.reshape(G, C, C)


def main():
    pack_dir = sys.argv[1]; out = {}
    names = json.loads((H / 'protocol.json').read_text())['cohorts']['all53']['classes']
    for split in ['test', 'xs_test']:
        y, m = labels(pack_dir, split)
        a = np.load(ORIG / f'{split}_pred.npy').astype('i8'); b = np.load(NEW / f'{split}_pred.npy').astype('i8')
        assert len(a) == len(b) == len(y)
        G = m.max() + 1
        ca, cb = confusion(y, a, m, G), confusion(y, b, m, G)
        fa, fb = f1(ca.sum(0)), f1(cb.sum(0))
        rng = np.random.default_rng(20261122)
        W = rng.multinomial(G, np.full(G, 1 / G), size=2000).astype('f8')
        bd = f1(np.einsum('bg,gij->bij', W, cb)).mean(1) - f1(np.einsum('bg,gij->bij', W, ca)).mean(1)
        lo, hi = np.percentile(100 * bd, [2.5, 97.5])
        month = [100 * float(f1(cb[g]).mean() - f1(ca[g]).mean()) for g in range(G)]
        order = np.argsort(fb - fa)
        out[split] = dict(rows=len(y), original_macro_f1=100 * float(fa.mean()), wide_macro_f1=100 * float(fb.mean()),
                          diff=100 * float(fb.mean() - fa.mean()), month_bootstrap_ci95=[float(lo), float(hi)],
                          original_accuracy=100 * float((a == y).mean()), wide_accuracy=100 * float((b == y).mean()),
                          months_improved=int(sum(d > 0 for d in month)), month_diffs=month,
                          services_up=int((fb > fa + 1e-12).sum()), services_down=int((fb < fa - 1e-12).sum()),
                          fixed=int(((a != y) & (b == y)).sum()), broken=int(((a == y) & (b != y)).sum()),
                          agreement=100 * float((a == b).mean()),
                          biggest_gains=[(names[i], round(100 * fa[i], 2), round(100 * fb[i], 2)) for i in order[::-1][:6]],
                          biggest_losses=[(names[i], round(100 * fa[i], 2), round(100 * fb[i], 2)) for i in order[:6]])
    fo, fn = (json.loads((d / 'frozen.json').read_text()) for d in (ORIG, NEW))
    bo, bn = (json.loads((d / 'base.json').read_text()) for d in (ORIG, NEW))
    out['selection'] = dict(original=100 * fo['selection_macro_f1'], wide=100 * fn['selection_macro_f1'],
                            diff=100 * (fn['selection_macro_f1'] - fo['selection_macro_f1']))
    out['base_valid_history'] = dict(original=[round(100 * h['macro_f1'], 3) for h in bo['history']],
                                     wide=[round(100 * h['macro_f1'], 3) for h in bn['history']])
    (H / 'results').mkdir(exist_ok=True)
    (H / 'results' / 'compare.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    for k in ['test', 'xs_test']:
        r = out[k]
        print(k, f"{r['original_macro_f1']:.3f} -> {r['wide_macro_f1']:.3f} diff {r['diff']:+.3f} CI [{r['month_bootstrap_ci95'][0]:+.2f},{r['month_bootstrap_ci95'][1]:+.2f}]",
              f"acc {r['original_accuracy']:.2f}->{r['wide_accuracy']:.2f} months+ {r['months_improved']}/{len(r['month_diffs'])} svc +{r['services_up']}/-{r['services_down']}")
    print('selection', out['selection']); print('valid', out['base_valid_history'])


if __name__ == '__main__':
    main()
