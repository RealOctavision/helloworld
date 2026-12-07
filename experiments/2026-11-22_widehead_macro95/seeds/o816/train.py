"""Train 53 independent residual experts on frozen whole-flow predictions.

The feature contract is the first 30 packets, whole-flow statistics, and the
scores of the 89.81% whole-flow model, without headers or server history.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
EXPERIMENTS = next(p for p in HERE.parents if p.name == 'experiments')  # also works from seeds/<run>/
CACHE = HERE / 'cache'  # wide-head whole-flow scores (score_wide.py); y/ix/X/s symlinked from 2026-11-19_ads_drift/cache
SOURCE = EXPERIMENTS / '2026-11-18_final_headtohead'
LABELS = json.loads((EXPERIMENTS / '2026-11-21_final_recipe_cohorts/protocol.json').read_text())['cohorts']['all53']['classes']
K = 6
SEED = 211195


def read(folder, name):
    return np.load(folder / (name + '.npy'), mmap_mode='r')


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


class Inputs:
    def __init__(self, x, stats, scores, index=None):
        self.x, self.s, self.z = x, stats, scores
        self.index = np.arange(len(scores)) if index is None else index
        self.top = np.empty((len(self.z), K), 'u1')
        self.odds = np.empty((len(self.z), K), 'f4')
        for start in range(0, len(self.z), 24000):
            sl = slice(start, start+24000)
            z = self.z[sl]
            idx = np.argsort(-z, axis=1, kind='stable')[:, :K]
            p = np.take_along_axis(z, idx, axis=1) - logsumexp(z, axis=1, keepdims=True)
            self.top[sl] = idx
            self.odds[sl] = np.clip(p - np.log(-np.expm1(np.minimum(p, -1e-7))), -16, 16)

    def features(self, rows):
        relative = self.z[rows]
        relative -= relative.max(1, keepdims=True)
        ix = self.index[rows]
        xx, stats = self.x[ix], self.s[ix]
        size, direction = xx[:, 2], xx[:, 1]
        cols = [relative, size*direction, np.log1p(xx[:, 0]), np.log1p(np.maximum(stats, 0))]
        for sign in (1,-1):
            for threshold in (0, 95, 383):
                active = (direction == sign) & (size > threshold)
                order = np.argsort(~active, axis=1, kind='stable')[:, :10]
                aligned = np.take_along_axis(np.where(active, size, -1), order, axis=1)
                cols.append(aligned)
            keep = direction == sign
            count = keep.sum(1)
            total = (size*keep).sum(1)
            j = 0 if sign == 1 else 1
            cols.extend([np.log1p(np.maximum(stats[:, j]-total, 0))[:,None],
                         np.log1p(np.maximum(stats[:, j+2]-count, 0))[:,None]])
        return np.column_stack(cols).astype('f4')


class Rows(Inputs):
    def __init__(self, name):
        root = CACHE / name
        data = root if name in ('blind', 'spare') else SOURCE / ('test' if name == 'test' else 'selection')
        self.y = read(root, 'y')
        index = np.arange(len(self.y)) if name in ('blind', 'spare') else read(root, 'ix')
        assert np.array_equal(self.y, read(data, 'y')[index])
        super().__init__(read(data, 'X'), read(data, 's'), read(root, 'z'), index)


def train():
    sources = [Rows(k) for k in ('train','trainplus')]
    valid_ix = read(CACHE/'valid', 'ix')
    parts = [s.index for s in sources]
    assert not len(np.intersect1d(*parts))
    assert all(not np.intersect1d(ix,valid_ix).size for ix in parts)
    rng = np.random.default_rng(SEED)
    records = []
    for c, label in enumerate(LABELS):
        features, odds, labels, weights = [],[],[],[]
        counts = np.zeros(2, dtype='i8')
        for source in sources:
            row, rank = np.where(source.top == c)
            y = source.y[row] == c
            for positive, cap in ((False,14000),(True,11000)):
                pool = np.flatnonzero(y == positive)
                if not len(pool):
                    continue
                take = np.sort(rng.choice(pool, min(cap,len(pool)), replace=False))
                features.append(source.features(row[take]))
                odds.append(source.odds[row[take],rank[take]])
                labels.append(y[take])
                weights.append(np.full(len(take), len(pool)/len(take)))
                counts[int(positive)] += len(pool)
        target = np.concatenate(labels)
        w = np.concatenate(weights)
        # Preserve the natural odds inside each shortlist while bounding CPU cost.
        data = lgb.Dataset(np.concatenate(features),label=target.astype('i4'),
                           init_score=np.concatenate(odds).astype('f8'),weight=w/w.mean())
        leaf = min(80,max(15,int(target.sum()**.5)))
        model = lgb.train(dict(objective='binary',num_leaves=31,min_data_in_leaf=leaf,
                               max_bin=95,num_threads=3,learning_rate=.065,feature_fraction=.82,
                               bagging_fraction=.9,bagging_freq=1,lambda_l2=4.,verbosity=-1,
                               seed=SEED,deterministic=True,force_col_wise=True),data,num_boost_round=110)
        model.save_model(str(HERE/'models'/f'{c:02}.txt'))
        records.append(dict(service=label,eligible_positive=int(counts[1]),eligible_negative=int(counts[0]),
                            sampled_positive=int(target.sum()),sampled_negative=int((~target).sum())))
        if c % 10 == 0:
            print('Trained',c+1,'/ 53',flush=True)
    dump('training.json',dict(source_rows=sum(len(s.y) for s in sources),services=records))


def load_experts():
    return [lgb.Booster(model_file=str(HERE/'models'/f'{k:02}.txt')) for k in range(53)]


def corrections(source, models=None):
    models = load_experts() if models is None else models
    delta = np.empty_like(source.odds)
    for start in range(0,len(source.z),30000):
        rows = np.arange(start,min(start+30000,len(source.z)))
        x = source.features(rows)
        top = source.top[rows]
        for c, model in enumerate(models):
            row, rank = np.where(top==c)
            if len(row):
                delta[start+row,rank] = model.predict(x[row],raw_score=True,num_threads=3)
    return delta


def metric(y,p):
    cm = np.bincount(y.astype('i8')*53+p, minlength=53**2).reshape(53,53)
    den = cm.sum(1)+cm.sum(0)
    f1 = np.divide(2*cm.diagonal(),den,out=np.zeros(53),where=den>0)
    return dict(macro_f1=float(f1.mean()),accuracy=float(cm.trace()/cm.sum()),f1=f1.tolist(),
                support=cm.sum(1).tolist(),recall=(cm.diagonal()/np.maximum(cm.sum(1),1)).tolist(),
                predicted=cm.sum(0).tolist())


def decide(data,d,rule,reference):
    w, utility = rule
    ix = data.top
    q = expit(data.odds + w*d)
    if utility:
        f = np.array(reference['f1'])[ix]
        den = (np.array(reference['predicted']) + reference['support']) / sum(reference['support'])
        score = (q-f/2)/(den[ix]**utility)
    else:
        score = data.odds + w*d
    return ix[np.arange(len(ix)),score.argmax(1)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['train'])
    parser.parse_args()
    train()
