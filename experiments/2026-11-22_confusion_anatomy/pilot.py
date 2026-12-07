"""Pilot of two candidate ideas on the confused pairs, with tree models only (no CNN, no current-model scores).
  sub  : train on SNI-domain sub-labels (top domains of each service as their own classes), score = P(A sub-labels).
  burst: add direction-run ('burst') features from the 30 packets: bytes, packet count and tail packet size of the first 8 runs.
Train: 2026-11-18_final_headtohead/train rows whose flow ID is in CESNET-QUICEXT-25-M (domain known), up to 60k per service.
Eval : selection rows of the two services (out-of-sample), ROC AUC for A vs B; minority-service F1 with threshold fitted on one half, scored on the other."""
import json, os, sys, time, numpy as np, lightgbm as lgb
from collections import Counter
from pathlib import Path
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; E = H.parent; SRC = E / '2026-11-18_final_headtohead'
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
PAIRS = [('google-imasdk', 'google-background'), ('google-imasdk', 'google-fonts'), ('google-fonts', 'google-gstatic'), ('google-translate', 'google-background'),
         ('google-drive', 'google-background'), ('google-docs', 'google-background'), ('usercentrics', 'default-background'), ('connectad', 'default-background'),
         ('facebook-messenger', 'facebook-web')]
rng = np.random.default_rng(7)
CONTROL = os.environ.get('CONTROL') == '1'  # capacity control: shuffle sub-labels within each service (same group sizes)
if CONTROL: PAIRS = [PAIRS[i] for i in (1, 2, 3, 8)]

def feats(X, S, rows, burst):
    x = np.asarray(X[rows]).astype('f4'); s = np.asarray(S[rows]).astype('f4'); d, sz = x[:, 1], x[:, 2]
    cols = [d * sz, np.log1p(x[:, 0]), np.log1p(np.maximum(s, 0))]
    if burst:
        valid = d != 0; ch = np.ones_like(valid); ch[:, 1:] = (d[:, 1:] != d[:, :-1]); ch &= valid
        rid = np.cumsum(ch, 1) - 1; rid[~valid] = -1; pos = np.arange(30)[None]
        for k in range(8):
            mk = rid == k; n = mk.sum(1); b = (sz * mk).sum(1); sg = (d * mk).sum(1) / np.maximum(n, 1)
            last = np.where(mk, pos, -1).max(1); tail = np.where(last >= 0, sz[np.arange(len(sz)), np.maximum(last, 0)], 0)
            cols += [(sg * b)[:, None], n[:, None], tail[:, None]]
        cols.append(rid.max(1)[:, None] + 1)
    return np.column_stack(cols).astype('f4')

def main():
    Xt, St, yt = np.load(SRC / 'train/X.npy', mmap_mode='r'), np.load(SRC / 'train/s.npy', mmap_mode='r'), np.load(SRC / 'train/y.npy').astype('i8')
    Rt = np.load(H / 'raw_train.npz'); mt, sni = Rt['matched'], Rt['QUIC_SNI']
    Xs, Ss, ys = np.load(SRC / 'selection/X.npy', mmap_mode='r'), np.load(SRC / 'selection/s.npy', mmap_mode='r'), np.load(SRC / 'selection/y.npy').astype('i8')
    out = []
    for A, B in PAIRS:
        a, b = names.index(A), names.index(B); t0 = time.time()
        tr = np.concatenate([np.sort(rng.choice(np.flatnonzero((yt == c) & mt), min(60000, ((yt == c) & mt).sum()), replace=False)) for c in (a, b)])
        ev = np.flatnonzero((ys == a) | (ys == b)); half = rng.random(len(ev)) < .5
        lab = (yt[tr] == a).astype('i4'); w = np.where(lab == 1, .5 / lab.mean(), .5 / (1 - lab.mean()))
        dom = np.array([s.decode(errors='replace') for s in sni[tr]]); sub = np.empty(len(tr), 'i4'); groups = []
        for cls in (1, 0):
            cnt = Counter(dom[lab == cls]); top = [k for k, v in cnt.most_common(25) if v >= 150]
            for k in top: sub[(lab == cls) & (dom == k)] = len(groups); groups.append((cls, k))
            sub[(lab == cls) & ~np.isin(dom, top)] = len(groups); groups.append((cls, '*other*'))
        isA = np.array([g[0] == 1 for g in groups])
        res = dict(pair=[A, B], train=[int(lab.sum()), int((1 - lab).sum())], subgroups=[int(isA.sum()), int((~isA).sum())], eval=[int((ys[ev] == a).sum()), int((ys[ev] == b).sum())])
        P = dict(learning_rate=.1, num_leaves=31, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.9, bagging_freq=1, lambda_l2=4., num_threads=8, verbosity=-1, seed=3, deterministic=True)
        te = (ys[ev] == a).astype('i4')
        if CONTROL:
            ctl = sub.copy()
            for cls in (0, 1):
                k = np.flatnonzero(lab == cls); ctl[k] = np.random.default_rng(11).permutation(sub[k])
        for burst in ((True,) if CONTROL else (False, True)):
            F = feats(Xt, St, tr, burst); Fe = feats(Xs, Ss, ev, burst)
            for mode in (('bin', 'sub', 'rand') if CONTROL else ('bin', 'sub')):
                if mode == 'bin':
                    m = lgb.train(dict(P, objective='binary'), lgb.Dataset(F, lab, weight=w), 200); sc = m.predict(Fe, raw_score=True)
                else:
                    m = lgb.train(dict(P, objective='multiclass', num_class=len(groups)), lgb.Dataset(F, ctl if mode == 'rand' else sub, weight=w), 200)
                    pr = m.predict(Fe); sc = np.log(pr[:, isA].sum(1) + 1e-9) - np.log(pr[:, ~isA].sum(1) + 1e-9)
                minority = 1 if te.mean() < .5 else 0
                qs = np.unique(np.quantile(sc[half], np.linspace(.005, .995, 300)))
                def f1(th, msk):
                    pa = sc[msk] > th; g = te[msk] == 1
                    if minority == 0: pa, g = ~pa, ~g
                    return 2 * (pa & g).sum() / max(pa.sum() + g.sum(), 1)
                th = qs[int(np.argmax([f1(q, half) for q in qs]))]
                key = f"{mode}{'+burst' if burst else ''}"; res[key] = dict(auc=float(roc_auc_score(te, sc)), f1_minority=float(f1(th, ~half)))
        out.append(res)
        print(f"{A:18s} vs {B:18s} " + '  '.join(f"{k}: AUC {res[k]['auc']:.4f} F1 {100*res[k]['f1_minority']:.1f}" for k in res if isinstance(res[k], dict)) + f"  ({round(time.time()-t0)}s)", flush=True)
        (H / ('pilot_control.json' if CONTROL else 'pilot.json')).write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')

if __name__ == '__main__':
    main()
