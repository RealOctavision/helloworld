"""Do fields the current model never sees separate the confused pairs? Same protocol as pilot.py (train rows -> selection rows).
  base : 30 packets + flow stats + burst features (what we have now, tree version)
  +hdr    : QUIC header (packet types, versions, token length, 0-RTT count, connection-ID lengths) + TLS extension allowlist presence
           (the fields an earlier protocol already allowed; QUIC_MULTIPLEXED is excluded because the exporter derives it from server names)
  +ua     : + user-agent code (earlier protocol kept it out of the classifier input)
  +server : destination ASN, IP subnet code, country code, port (earlier protocol kept addresses out)
  +all, and +all with domain-decomposed sub-labels."""
import json, time, numpy as np, lightgbm as lgb
from collections import Counter
from pathlib import Path
from sklearn.metrics import roc_auc_score
from pilot import feats, PAIRS, names, H, SRC
rng = np.random.default_rng(7)

def block(Fd, rows, kind, keep):
    if kind == 'hdr':  # num columns: ASN, PORT, VERSION, CLIENT_VERSION, TOKEN_LENGTH, MULTIPLEXED (dropped), ZERO_RTT
        return np.column_stack([Fd['qpk'][rows], Fd['num'][rows][:, [2, 3, 4, 6]], Fd['cid'][rows], Fd['tls'][rows]]).astype('f4'), []
    if kind == 'ua':
        return keep['QUIC_USER_AGENT'](Fd['QUIC_USER_AGENT'][rows])[:, None].astype('f4'), [0]
    return np.column_stack([keep['ASN'](Fd['num'][rows][:, 0]), keep['DST_IP_SUBNET'](Fd['DST_IP_SUBNET'][rows]), keep['DST_COUNTRY'](Fd['DST_COUNTRY'][rows]), Fd['num'][rows][:, 1]]).astype('f4'), [0, 1, 2]

def coder(values, minc=30):  # frequent values -> dense category ids (1..), everything else -> 0
    v, c = np.unique(values, return_counts=True); v = v[c >= minc]
    return lambda q: np.where(np.isin(q, v), np.searchsorted(v, q) + 1, 0)

def main():
    Xt, St, yt = np.load(SRC / 'train/X.npy', mmap_mode='r'), np.load(SRC / 'train/s.npy', mmap_mode='r'), np.load(SRC / 'train/y.npy').astype('i8')
    Xs, Ss, ys = np.load(SRC / 'selection/X.npy', mmap_mode='r'), np.load(SRC / 'selection/s.npy', mmap_mode='r'), np.load(SRC / 'selection/y.npy').astype('i8')
    Ft, Fs = dict(np.load(H / 'fields_train.npz')), dict(np.load(H / 'fields_selection.npz'))
    sni = np.load(H / 'raw_train.npz')['QUIC_SNI']; mt = Ft['matched']
    out = []
    for A, B in PAIRS:
        a, b = names.index(A), names.index(B); t0 = time.time()
        tr = np.concatenate([np.sort(rng.choice(np.flatnonzero((yt == c) & mt), min(60000, ((yt == c) & mt).sum()), replace=False)) for c in (a, b)])
        ev = np.flatnonzero((ys == a) | (ys == b)); half = rng.random(len(ev)) < .5
        lab = (yt[tr] == a).astype('i4'); w = np.where(lab == 1, .5 / lab.mean(), .5 / (1 - lab.mean())); te = (ys[ev] == a).astype('i4')
        keep = {'ASN': coder(Ft['num'][tr][:, 0]), **{c: coder(Ft[c][tr]) for c in ('DST_IP_SUBNET', 'DST_COUNTRY', 'QUIC_USER_AGENT')}}
        dom = np.array([s.decode(errors='replace') for s in sni[tr]]); sub = np.empty(len(tr), 'i4'); groups = []
        for cls in (1, 0):
            cnt = Counter(dom[lab == cls]); top = [k for k, v in cnt.most_common(25) if v >= 150]
            for k in top: sub[(lab == cls) & (dom == k)] = len(groups); groups.append((cls, k))
            sub[(lab == cls) & ~np.isin(dom, top)] = len(groups); groups.append((cls, '*other*'))
        isA = np.array([g[0] == 1 for g in groups])
        B0, B0e = feats(Xt, St, tr, True), feats(Xs, Ss, ev, True)
        blk = {k: (block(Ft, tr, k, keep), block(Fs, ev, k, keep)) for k in ('hdr', 'ua', 'server')}
        res = dict(pair=[A, B], eval=[int(te.sum()), int((1 - te).sum())])
        P = dict(learning_rate=.1, num_leaves=31, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.9, bagging_freq=1, lambda_l2=4.,
                 num_threads=8, verbosity=-1, seed=3, deterministic=True, max_cat_to_onehot=8, cat_smooth=20)
        for key, parts, mode in [('base', [], 'bin'), ('+hdr', ['hdr'], 'bin'), ('+hdr+ua', ['hdr', 'ua'], 'bin'), ('+server', ['server'], 'bin'), ('+all', ['hdr', 'ua', 'server'], 'bin'), ('+all sub', ['hdr', 'ua', 'server'], 'sub')]:
            F, Fe, cats, o = [B0], [B0e], [], B0.shape[1]
            for p in parts:
                (bt, ci), (be, _) = blk[p]; F.append(bt); Fe.append(be); cats += [o + c for c in ci]; o += bt.shape[1]
            F, Fe = np.hstack(F), np.hstack(Fe)
            if mode == 'bin':
                m = lgb.train(dict(P, objective='binary'), lgb.Dataset(F, lab, weight=w, categorical_feature=cats), 200); sc = m.predict(Fe, raw_score=True)
            else:
                m = lgb.train(dict(P, objective='multiclass', num_class=len(groups)), lgb.Dataset(F, sub, weight=w, categorical_feature=cats), 200)
                pr = m.predict(Fe); sc = np.log(pr[:, isA].sum(1) + 1e-9) - np.log(pr[:, ~isA].sum(1) + 1e-9)
            minority = 1 if te.mean() < .5 else 0
            qs = np.unique(np.quantile(sc[half], np.linspace(.005, .995, 300)))
            def f1(th, msk):
                pa = sc[msk] > th; g = te[msk] == 1
                if minority == 0: pa, g = ~pa, ~g
                return 2 * (pa & g).sum() / max(pa.sum() + g.sum(), 1)
            th = qs[int(np.argmax([f1(q, half) for q in qs]))]
            res[key] = dict(auc=float(roc_auc_score(te, sc)), f1_minority=float(f1(th, ~half)))
        out.append(res)
        print(f"{A:18s} vs {B:18s} " + '  '.join(f"{k}: {100*res[k]['f1_minority']:.1f} (AUC {res[k]['auc']:.4f})" for k in res if isinstance(res[k], dict)) + f"  ({round(time.time()-t0)}s)", flush=True)
        (H / 'pilot_fields.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')

if __name__ == '__main__':
    main()
