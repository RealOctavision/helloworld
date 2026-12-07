"""Information-limit diagnosis for the most-confused service pairs (no change to any model).

(a) Exact-input overlap on the 3.99M selection rows (test not used):
    key1 = 30-packet size x direction sequence; key2 = key1 + 30 inter-packet times + whole-flow bytes/packets per direction.
    share_A = fraction of A rows whose exact key also occurs among B rows (and vice versa).
(b) Pair specialist: one LightGBM per pair (A vs B) trained on reranker-train rows (train + trainplus) of the two classes,
    far larger than the macro95 experts (up to 150k rows per class, 127 leaves, 600 rounds), same feature contract.
    Compared with the current wide-head score margin z_A - z_B on test rows whose label is A or B:
    ROC AUC (threshold-free separability) and minority-class F1 inside the pair at the threshold chosen on valid.
"""
import json, sys
from pathlib import Path
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; E = H.parent
sys.path.insert(0, str(E / '2026-11-22_widehead_macro95'))
from train import Rows, LABELS  # wide-head seed-815 scores in 2026-11-22_widehead_macro95/cache
SRC = E / '2026-11-18_final_headtohead'
PAIRS = [('google-gstatic', 'google-fonts'), ('google-ads', 'default-background'), ('google-background', 'youtube'),
         ('google-background', 'google-ads'), ('usercentrics', 'default-background'), ('facebook-messenger', 'facebook-web'),
         ('google-imasdk', 'google-fonts'), ('google-translate', 'google-background'), ('connectad', 'default-background'),
         ('google-drive', 'google-background')]
rng = np.random.default_rng(20261122)


def keys(X, S, rows, strong):
    x = np.asarray(X[rows]); seq = (x[:, 1] * x[:, 2]).astype('i4')
    parts = [seq] + ([x[:, 0].astype('i4'), np.asarray(S[rows][:, :4]).astype('i8').astype('i4')] if strong else [])
    a = np.ascontiguousarray(np.concatenate(parts, 1))
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).ravel()


def overlap(X, S, y, a, b, strong):
    ra, rb = np.flatnonzero(y == a), np.flatnonzero(y == b)
    ka, kb = keys(X, S, ra, strong), keys(X, S, rb, strong)
    return float(np.isin(ka, kb).mean()), float(np.isin(kb, ka).mean()), len(ra), len(rb)


def pair_rows(src, a, b, cap):
    out = []
    for c in (a, b):
        pool = np.flatnonzero(np.asarray(src.y) == c)
        out.append(np.sort(rng.choice(pool, min(cap, len(pool)), replace=False)) if cap else pool)
    return np.concatenate(out)


def best_threshold(score, t, minority):
    qs = np.unique(np.quantile(score, np.linspace(.01, .99, 197)))
    f = [f1_min(score > q, t, minority) for q in qs]
    return qs[int(np.argmax(f))]


def f1_min(pred_a, t, minority):  # F1 of the minority class within the pair; t: 1 if label == A
    p, g = (pred_a, t == 1) if minority == 'a' else (~pred_a, t == 0)
    tp = (p & g).sum(); return 2 * tp / max(p.sum() + g.sum(), 1)


def main():
    X, S, ysel = (np.load(SRC / 'selection' / f'{n}.npy', mmap_mode='r') for n in ('X', 's', 'y')); ysel = np.asarray(ysel)
    tr = [Rows('train'), Rows('trainplus')]; va, te = Rows('valid'), Rows('test')
    out = []
    for A, B in PAIRS:
        a, b = LABELS.index(A), LABELS.index(B)
        s1 = overlap(X, S, ysel, a, b, False); s2 = overlap(X, S, ysel, a, b, True)
        feats, lab = [], []
        for src in tr:
            r = pair_rows(src, a, b, 150000); feats.append(src.features(r)); lab.append(np.asarray(src.y)[r] == a)
        Xt, yt = np.concatenate(feats), np.concatenate(lab)
        w = np.where(yt, .5 / yt.mean(), .5 / (1 - yt.mean()))
        m = lgb.train(dict(objective='binary', num_leaves=127, min_data_in_leaf=40, learning_rate=.05, feature_fraction=.8,
                           bagging_fraction=.9, bagging_freq=1, lambda_l2=4., max_bin=255, num_threads=3, verbosity=-1, seed=1, deterministic=True),
                      lgb.Dataset(Xt, yt.astype('i4'), weight=w), num_boost_round=600)
        res = {}
        minority = 'a' if (np.asarray(te.y) == a).sum() <= (np.asarray(te.y) == b).sum() else 'b'
        thr = {}
        for split, src in (('valid', va), ('test', te)):
            r = pair_rows(src, a, b, 0); t = (np.asarray(src.y)[r] == a).astype('i4')
            base = np.asarray(src.z[r][:, a] - src.z[r][:, b], 'f8'); spec = m.predict(src.features(r), raw_score=True)
            if split == 'valid':
                thr = dict(base=best_threshold(base, t, minority), spec=best_threshold(spec, t, minority))
            res[split] = dict(rows_a=int(t.sum()), rows_b=int((1 - t).sum()),
                              auc_current=float(roc_auc_score(t, base)), auc_specialist=float(roc_auc_score(t, spec)),
                              f1_minority_current=float(f1_min(base > thr['base'], t, minority)),
                              f1_minority_specialist=float(f1_min(spec > thr['spec'], t, minority)))
        rec = dict(pair=[A, B], minority=A if minority == 'a' else B, selection_rows=[s1[2], s1[3]],
                   seq_share=[s1[0], s1[1]], seq_ipt_bytes_share=[s2[0], s2[1]], train_rows=[int(yt.sum()), int((~yt).sum())], **res)
        out.append(rec); te_ = res['test']
        print(f"{A} vs {B}: seq share {100*s1[0]:.1f}%/{100*s1[1]:.1f}%  +ipt+bytes {100*s2[0]:.2f}%/{100*s2[1]:.2f}%  "
              f"test AUC {te_['auc_current']:.4f} -> {te_['auc_specialist']:.4f}  minority F1 {100*te_['f1_minority_current']:.2f} -> {100*te_['f1_minority_specialist']:.2f}", flush=True)
    (H / 'diag.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
