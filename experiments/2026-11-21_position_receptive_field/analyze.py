"""Summarise runs: python analyze.py [reference_arm=base] [pred_file=selection_pred.npy]
Pred files starting with test_ are scored on the XS test split; runs without the file are skipped.
Per arm: mean/SD over seeds, seed-paired difference vs reference, day-bootstrap 95% CI of the mean difference,
and the protocol verdict (effect / harmful / no difference)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from model import BASE  # noqa: F401  (sets sys.path)
from core import DATA, C, dump

HERE = Path(__file__).resolve().parent
B = 2000


def f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8')
    denom = cm.sum(-1) + cm.sum(-2)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0).mean(-1)


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else 'base'
    pfile = sys.argv[2] if len(sys.argv) > 2 else 'selection_pred.npy'
    selix = np.load(DATA / ('test_indices.npy' if pfile.startswith('test') else 'selection_indices.npy'))
    y = np.load(DATA / 'y.npy', mmap_mode='r')[selix].astype('i8')
    day = np.load(DATA / 'day.npy', mmap_mode='r')[selix]
    days, dix = np.unique(day, return_inverse=True); D = len(days)
    runs = defaultdict(dict); meta = {}
    for r in sorted((HERE / 'runs').glob('*/result.json')):
        res = json.loads(r.read_text()); name = r.parent.name
        if name.startswith('smoke') or '_s' not in name or not (r.parent / pfile).exists(): continue
        arm, seed = name.rsplit('_s', 1)
        pred = np.load(r.parent / pfile).astype('i8')
        cm = np.zeros((D, C * C), dtype='i8'); np.add.at(cm, (dix, y * C + pred), 1)
        runs[arm][int(seed)] = cm.reshape(D, C, C)
        meta[arm] = dict(spec=res['spec'], parameters=res['parameters'], receptive_field=res['receptive_field'])
    rng = np.random.default_rng(20261121)
    W = rng.multinomial(D, np.full(D, 1 / D), size=B).astype('f8')  # same day resample for every run
    point = {a: {s: float(f1_from_cm(cm.sum(0))) for s, cm in v.items()} for a, v in runs.items()}
    boot = {a: {s: f1_from_cm(np.einsum('bd,dij->bij', W, cm)) for s, cm in v.items()} for a, v in runs.items()}
    out = {}
    for arm in sorted(runs, key=lambda a: (a != ref, a)):
        seeds = sorted(set(runs[arm]) & set(runs.get(ref, {})))
        vals = [point[arm][s] for s in sorted(runs[arm])]
        row = dict(**meta[arm], seeds=sorted(runs[arm]), macro_f1=[100 * v for v in vals],
                   mean=100 * float(np.mean(vals)), sd=100 * float(np.std(vals, ddof=1)) if len(vals) > 1 else None)
        if arm != ref and seeds:
            diffs = [100 * (point[arm][s] - point[ref][s]) for s in seeds]
            bd = 100 * np.mean([boot[arm][s] - boot[ref][s] for s in seeds], axis=0)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            mean = float(np.mean(diffs))
            full = len(seeds) == 3
            if full and mean >= .30 and all(d > 0 for d in diffs) and lo > 0: verdict = 'effect'
            elif full and mean <= -.30 and all(d < 0 for d in diffs): verdict = 'harmful'
            elif full: verdict = 'no difference'
            else: verdict = f'incomplete ({len(seeds)}/3 seeds)'
            row.update(paired_seeds=seeds, diff_per_seed=diffs, diff_mean=mean, diff_ci95=[float(lo), float(hi)], verdict=verdict)
        out[arm] = row
    dump(HERE / 'results' / (f'summary_vs_{ref}.json' if pfile == 'selection_pred.npy' else f'summary_vs_{ref}_{pfile[:-4]}.json'), out)
    print(f'{"arm":12s} {"params":>9s} {"rf":>3s} {"mean":>7s} {"sd":>5s} {"diff":>6s} {"95% CI":>16s}  per-seed  verdict')
    for a, r in out.items():
        sd = f"{r['sd']:.2f}" if r['sd'] is not None else '  -'
        if 'diff_mean' in r:
            ci = f"[{r['diff_ci95'][0]:+.2f},{r['diff_ci95'][1]:+.2f}]"
            print(f"{a:12s} {r['parameters']:9d} {r['receptive_field']:3d} {r['mean']:7.3f} {sd:>5s} {r['diff_mean']:+6.2f} {ci:>16s}  {' '.join(f'{d:+.2f}' for d in r['diff_per_seed'])}  {r['verdict']}")
        else:
            print(f"{a:12s} {r['parameters']:9d} {r['receptive_field']:3d} {r['mean']:7.3f} {sd:>5s}  (reference) seeds {r['seeds']}")


if __name__ == '__main__':
    main()
