"""Train 53 independent residual experts on frozen whole-flow predictions (reranker v2, copy of widehead_macro95/train.py).

Env flags (both off = the original reranker, bit for bit):
  ENRICH=1  add fresh rare-service flows (cache/fresh, never used anywhere) as expert positives for the services whose
            current positives are scarce, and give those services' positives their natural weight (M-file frequency).
  ENRICH=2  fresh rows are a third source for every expert (positives and negatives). Every row of a service that has fresh
            rows is reweighted so the service's total weight equals its natural M-file frequency (importance weighting).
  FEATS=1   add 25 direction-run (burst) features and visible QUIC header fields (QUIC packet types, versions, token
            length, 0-RTT count, connection-ID lengths, TLS extension allowlist; QUIC_MULTIPLEXED excluded because the
            exporter derives it from server names). No names, addresses, user agents or TLS extension lengths.
"""
import os
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import expit, logsumexp

HERE = Path(__file__).resolve().parent
EXPERIMENTS = next(p for p in HERE.parents if p.name == 'experiments')  # also works from seeds/<run>/
CACHE = HERE / 'cache'  # wide-head whole-flow scores (score_wide.py); y/ix/X/s symlinked from 2026-11-19_ads_drift/cache
OLD = EXPERIMENTS / '2026-11-19_ads_drift/cache'  # header/events/tls_type aligned with each cache's rows
FRESH = EXPERIMENTS / '2026-11-22_reranker_v2/cache' / os.environ.get('FRESH_DIR', 'fresh')
ENRICH = os.environ.get('ENRICH') == '1'
POOLED = os.environ.get('ENRICH') == '2'  # fresh rows join every expert (as positives and negatives); rows of enriched services reweighted to natural frequency
FEATS = os.environ.get('FEATS') == '1'
HCOLS = [0, 1, 2, 3, 5, 6, 7, 8]  # header columns without QUIC_MULTIPLEXED (index 4)
SOURCE = EXPERIMENTS / '2026-11-18_final_headtohead'
LABELS = json.loads((EXPERIMENTS / '2026-11-21_final_recipe_cohorts/protocol.json').read_text())['cohorts']['all53']['classes']
K = 6
SEED = 211195


def read(folder, name):
    return np.load(folder / (name + '.npy'), mmap_mode='r')


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def burst25(xx):
    d = xx[:, 1].astype('f4'); sz = xx[:, 2].astype('f4'); valid = d != 0
    ch = np.ones_like(valid); ch[:, 1:] = d[:, 1:] != d[:, :-1]; ch &= valid
    rid = np.cumsum(ch, 1) - 1; rid[~valid] = -1; pos = np.arange(30)[None]; cols = []
    for k in range(8):
        mk = rid == k; n = mk.sum(1); b = (sz * mk).sum(1); sg = (d * mk).sum(1) / np.maximum(n, 1)
        last = np.where(mk, pos, -1).max(1); tail = np.where(last >= 0, sz[np.arange(len(sz)), np.maximum(last, 0)], 0)
        cols += [sg * b, n, tail]
    cols.append(rid.max(1) + 1)
    return np.stack(cols, 1)


class Inputs:
    def __init__(self, x, stats, scores, index=None, visible=None):
        self.x, self.s, self.z = x, stats, scores
        self.visible = visible  # (header, events, tls_type), aligned with the score rows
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
        if FEATS:
            h, e, t = (np.asarray(v[rows]) for v in self.visible)
            cols.extend([burst25(xx), h[:, HCOLS].astype('f4'), e.astype('f4'), t.astype('f4')])
        return np.column_stack(cols).astype('f4')


class Rows(Inputs):
    def __init__(self, name):
        if name == 'fresh':
            self.y = read(FRESH, 'y'); index = np.arange(len(self.y))
            super().__init__(read(FRESH, 'X'), read(FRESH, 's'), read(Path(os.environ['FRESH_Z']) if os.environ.get('FRESH_Z') else FRESH, 'z'), index, tuple(read(FRESH, k) for k in ('header', 'events', 'tls_type')))
            return
        root = CACHE / name
        data = root if name in ('blind', 'spare') else SOURCE / ('test' if name == 'test' else 'selection')
        self.y = read(root, 'y')
        index = np.arange(len(self.y)) if name in ('blind', 'spare') else read(root, 'ix')
        assert np.array_equal(self.y, read(data, 'y')[index])
        vis = tuple(read(OLD / name, k) for k in ('header', 'events', 'tls_type')) if FEATS else None
        if vis: assert all(len(v) == len(self.y) for v in vis)
        super().__init__(read(data, 'X'), read(data, 's'), read(root, 'z'), index, vis)


def train():
    sources = [Rows(k) for k in ('train','trainplus')]
    fresh = Rows('fresh') if ENRICH else None
    natural = json.loads((EXPERIMENTS / '2026-11-22_reranker_v2/natural.json').read_text())['frequency'] if ENRICH else None
    n_src = sum(len(s.y) for s in sources)
    factor = np.ones(53)
    if POOLED:
        fresh = Rows('fresh'); natural = np.array(json.loads((EXPERIMENTS / '2026-11-22_reranker_v2/natural.json').read_text())['frequency'])
        nat = sum(np.bincount(np.asarray(s.y), minlength=53) for s in sources); fr = np.bincount(np.asarray(fresh.y), minlength=53); en = fr > 0
        factor[en] = natural[en] * n_src / (nat + fr)[en]
    valid_ix = read(CACHE/'valid', 'ix')
    parts = [s.index for s in sources]
    assert not len(np.intersect1d(*parts))
    assert all(not np.intersect1d(ix,valid_ix).size for ix in parts)
    if POOLED: sources = sources + [fresh]  # fresh rows are outside the selection file, so they cannot overlap valid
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
                weights.append(np.full(len(take), len(pool)/len(take)) * factor[np.asarray(source.y)[row[take]]])
                counts[int(positive)] += len(pool)
        if ENRICH and (fresh.y == c).any():
            # pool every positive (natural rows + fresh rows) and give them their natural total weight
            keep = [i for i, l in enumerate(labels) if not l.all()]
            pos_parts = [(s, *np.where(s.top == c)) for s in sources + [fresh]]
            feats, odd = [], []
            for s, row, rank in pos_parts:
                m = s.y[row] == c
                if m.any(): feats.append(s.features(row[m])); odd.append(s.odds[row[m], rank[m]])
            npos = sum(len(o) for o in odd)
            total = natural[c] * n_src * npos / max(int((fresh.y == c).sum()) + int(counts[1]), 1)
            features = [features[i] for i in keep] + feats; odds = [odds[i] for i in keep] + odd
            labels = [labels[i] for i in keep] + [np.ones(len(o), bool) for o in odd]
            weights = [weights[i] for i in keep] + [np.full(len(o), total / npos) for o in odd]
            counts[1] = npos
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
