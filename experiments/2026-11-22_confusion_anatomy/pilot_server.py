"""Which server-side field carries the gain on the non-Google pairs? base+hdr, then + ASN only, + ASN+country, + subnet only, + all server fields.
Same protocol and rows as pilot_fields.py."""
import json, time, numpy as np, lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
from pilot import feats, names, H, SRC
from pilot_fields import block, coder
PAIRS = [('usercentrics', 'default-background'), ('connectad', 'default-background'), ('facebook-messenger', 'facebook-web')]
rng = np.random.default_rng(7)
Xt, St, yt = np.load(SRC / 'train/X.npy', mmap_mode='r'), np.load(SRC / 'train/s.npy', mmap_mode='r'), np.load(SRC / 'train/y.npy').astype('i8')
Xs, Ss, ys = np.load(SRC / 'selection/X.npy', mmap_mode='r'), np.load(SRC / 'selection/s.npy', mmap_mode='r'), np.load(SRC / 'selection/y.npy').astype('i8')
Ft, Fs = dict(np.load(H / 'fields_train.npz')), dict(np.load(H / 'fields_selection.npz')); mt = Ft['matched']; out = []
P = dict(learning_rate=.1, num_leaves=31, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.9, bagging_freq=1, lambda_l2=4., num_threads=8, verbosity=-1, seed=3, deterministic=True, max_cat_to_onehot=8, cat_smooth=20)
for A, B in PAIRS:
    a, b = names.index(A), names.index(B); t0 = time.time()
    tr = np.concatenate([np.sort(rng.choice(np.flatnonzero((yt == c) & mt), min(60000, ((yt == c) & mt).sum()), replace=False)) for c in (a, b)])
    ev = np.flatnonzero((ys == a) | (ys == b)); half = rng.random(len(ev)) < .5
    lab = (yt[tr] == a).astype('i4'); w = np.where(lab == 1, .5 / lab.mean(), .5 / (1 - lab.mean())); te = (ys[ev] == a).astype('i4')
    keep = {'ASN': coder(Ft['num'][tr][:, 0]), **{c: coder(Ft[c][tr]) for c in ('DST_IP_SUBNET', 'DST_COUNTRY', 'QUIC_USER_AGENT')}}
    base = [np.hstack([feats(X, S, r, True), block(F, r, 'hdr', keep)[0]]) for X, S, F, r in ((Xt, St, Ft, tr), (Xs, Ss, Fs, ev))]
    srv = [block(F, r, 'server', keep)[0] for F, r in ((Ft, tr), (Fs, ev))]  # columns: ASN, subnet, country, port
    res = dict(pair=[A, B]); o = base[0].shape[1]
    for key, cols in [('base+hdr', []), ('+ASN', [0]), ('+ASN+country', [0, 2]), ('+subnet', [1]), ('+all server', [0, 1, 2, 3])]:
        F = np.hstack([base[0], srv[0][:, cols]]); Fe = np.hstack([base[1], srv[1][:, cols]]); cats = [o + i for i, c in enumerate(cols) if c != 3]
        m = lgb.train(dict(P, objective='binary'), lgb.Dataset(F, lab, weight=w, categorical_feature=cats), 200); sc = m.predict(Fe, raw_score=True)
        qs = np.unique(np.quantile(sc[half], np.linspace(.005, .995, 300)))
        f1 = lambda th, msk: 2 * ((sc[msk] > th) & (te[msk] == 1)).sum() / max((sc[msk] > th).sum() + (te[msk] == 1).sum(), 1)
        th = qs[int(np.argmax([f1(q, half) for q in qs]))]; res[key] = dict(auc=float(roc_auc_score(te, sc)), f1_minority=float(f1(th, ~half)))
    out.append(res)
    print(f"{A:18s} vs {B:18s} " + '  '.join(f"{k}: {100*res[k]['f1_minority']:.1f}" for k in res if isinstance(res[k], dict)) + f"  ({round(time.time()-t0)}s)", flush=True)
(H / 'pilot_server.json').write_text(json.dumps(out, indent=1) + '\n')
