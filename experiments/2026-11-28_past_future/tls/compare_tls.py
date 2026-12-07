"""TLS-Year22: per-arm Macro-F1 (3 seeds) on Sep-Dec 2022 (time shift) and held-out Jan-Jun days (in period); seed-averaged
paired differences with day-bootstrap 95% CIs. Output: result_tls.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = Path('<project>/tmp/second_dataset/tls_split')
c = len(json.loads((D / 'classes.json').read_text())); seeds = (811, 812, 813)
def f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype('f8'); d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(-1)
out = {}
for split in ('test', 'in_period'):
    z = np.load(D / f'{split}.npz'); y = z['y'].astype('i8'); day = np.unique(z['day'], return_inverse=True)[1]; nd = day.max() + 1
    B = np.random.default_rng(0).integers(0, nd, (1000, nd))
    cms = {}
    for arm in ('wide', 'domain', 'random'):
        for s in seeds:
            p = np.load(H / f'runs/{arm}_{s}/{split}_pred.npy').astype('i8')
            cm = np.zeros((nd, c * c), 'i8'); np.add.at(cm, (day, y * c + p), 1); cms[arm, s] = cm.reshape(nd, c, c)
    r = {arm: dict(by_seed=[100 * f1(cms[arm, s].sum(0)) for s in seeds]) for arm in ('wide', 'domain', 'random')}
    for arm in r: r[arm]['mean'] = float(np.mean(r[arm]['by_seed']))
    for a, b in (('domain', 'wide'), ('domain', 'random'), ('random', 'wide')):
        d = np.mean([f1(cms[a, s].sum(0)) - f1(cms[b, s].sum(0)) for s in seeds])
        bt = [np.mean([f1(cms[a, s][k].sum(0)) - f1(cms[b, s][k].sum(0)) for s in seeds]) for k in B]
        r[f'{a}_minus_{b}'] = dict(diff=100 * d, ci=(100 * np.percentile(bt, [2.5, 97.5])).tolist(),
                                   by_seed=[100 * (f1(cms[a, s].sum(0)) - f1(cms[b, s].sum(0))) for s in seeds])
    out[split] = r
print(json.dumps(out, indent=1, default=float)); (H / 'result_tls.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
