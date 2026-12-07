"""3-seed paired comparison: original head (256) vs wide head (2048), before and after the macro95 reranker.

Seed 815: wide = 2026-11-21_widehead_final/results/all53 (+ reranker in this folder),
          original = 2026-11-21_final_recipe_cohorts/results/all53 (+ reranker in seeds/o815).
Seeds 816/817: 2026-11-21_widehead_final/results/{w,o}81x (+ rerankers in seeds/{w,o}81x).
Day bootstrap (1,000 resamples, same resample for every seed) of the mean paired difference.
Verdict rule as in 2026-11-21_position_receptive_field: effect = mean >= +0.30pp, 3/3 seeds positive, CI low > 0.
"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
E = H.parent
WF = E / '2026-11-21_widehead_final/results'
OLDCACHE = E / '2026-11-19_ads_drift/cache'
SOURCE = E / '2026-11-18_final_headtohead'
C = 53
SEEDS = [815, 816, 817]


def whole(arm, seed, split):
    d = (E / '2026-11-21_final_recipe_cohorts/results/all53') if (arm, seed) == ('o', 815) else (WF / 'all53' if seed == 815 else WF / f'{arm}{seed}')
    return np.load(d / f'{split}_pred.npy').astype('i8')


def rerank(arm, seed, split):
    d = H if (arm, seed) == ('w', 815) else H / 'seeds' / f'{arm}{seed}'
    return np.load(d / f'{split}_pred.npy').astype('i8')


def cms(y, p, day, D):
    cm = np.zeros((D, C * C), 'i8'); np.add.at(cm, (day, y * C + p), 1); return cm.reshape(D, C, C)


def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)


def compare(get, y, day, rng_seed=20261122):
    days, dix = np.unique(day, return_inverse=True); D = len(days)
    W = np.random.default_rng(rng_seed).multinomial(D, np.full(D, 1 / D), size=1000).astype('f8')
    point, boot = {}, {}
    for arm in 'ow':
        for s in SEEDS:
            cm = cms(y, get(arm, s), dix, D)
            point[arm, s] = 100 * float(f1(cm.sum(0))); boot[arm, s] = 100 * f1(np.einsum('bd,dij->bij', W, cm))
    diffs = [point['w', s] - point['o', s] for s in SEEDS]
    bd = np.mean([boot['w', s] - boot['o', s] for s in SEEDS], axis=0); lo, hi = np.percentile(bd, [2.5, 97.5])
    mean = float(np.mean(diffs))
    verdict = 'effect' if mean >= .3 and all(d > 0 for d in diffs) and lo > 0 else ('harmful' if mean <= -.3 and all(d < 0 for d in diffs) else 'no difference')
    return dict(original=[point['o', s] for s in SEEDS], wide=[point['w', s] for s in SEEDS],
                original_mean=float(np.mean([point['o', s] for s in SEEDS])), wide_mean=float(np.mean([point['w', s] for s in SEEDS])),
                original_sd=float(np.std([point['o', s] for s in SEEDS], ddof=1)), wide_sd=float(np.std([point['w', s] for s in SEEDS], ddof=1)),
                diff_per_seed=diffs, diff_mean=mean, ci95=[float(lo), float(hi)], verdict=verdict)


def main():
    yt = np.load(OLDCACHE / 'test/y.npy').astype('i8'); dt = np.load(SOURCE / 'test/day.npy')
    yb = np.load(OLDCACHE / 'blind/y.npy').astype('i8'); db = np.load(OLDCACHE / 'blind/day.npy')
    out = {'whole_flow_test': compare(lambda a, s: whole(a, s, 'test'), yt, dt),
           'reranked_test': compare(lambda a, s: rerank(a, s, 'test'), yt, dt),
           'reranked_blind': compare(lambda a, s: rerank(a, s, 'blind'), yb, db)}
    (H / 'seeds_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    for k, r in out.items():
        print(f"{k:18s} orig {r['original_mean']:.3f}±{r['original_sd']:.2f}  wide {r['wide_mean']:.3f}±{r['wide_sd']:.2f}  diff {r['diff_mean']:+.3f} "
              f"[{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] per-seed {' '.join(f'{d:+.2f}' for d in r['diff_per_seed'])}  {r['verdict']}")
        print('   orig', [round(v, 3) for v in r['original']], 'wide', [round(v, 3) for v in r['wide']])


if __name__ == '__main__':
    main()
