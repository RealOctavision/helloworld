"""Which feature group carries the Feb-17 change? Period discriminator (XGBoost, 70/30 split) for Google-service flows,
Oct-Dec 2024 vs Feb 17-Mar 14 2025 (and Jan 2025 vs Oct-Dec as a no-event reference), per feature group:
client sizes, server sizes, inter-packet times (first 30 packets), flow statistics (37 fields). M sample.
Output: event_features.json"""
import json, sys
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, load  # noqa: E402
names = json.loads((H.parent / 'code/protocol.json').read_text())['cohorts']['all53']['classes']
goog = np.array([n.startswith('google') or n == 'youtube' for n in names])
y, d, X, s = (np.asarray(a) for a in load('y', 'day', 'X', 's'))
sg = X[:, 1] * X[:, 2]
G = {'client_sizes': np.where(sg > 0, sg, 0), 'server_sizes': np.where(sg < 0, -sg, 0), 'ipt': X[:, 0], 'flow_stats': np.log1p(np.abs(s)),
     'all': np.c_[sg, X[:, 0], np.log1p(np.abs(s))]}
ref = (d >= 20241001) & (d <= 20241231)
out = {}
for lab, per in (('jan_no_event', (d >= 20250101) & (d <= 20250130)), ('post_event', (d >= 20250217) & (d <= 20250314))):
    for gname, F in G.items():
        r = {}
        for nm, sel in (('google', goog[y]), ('other', ~goog[y])):
            a, b = ref & sel, per & sel
            Z = np.r_[F[a], F[b]]; t = np.r_[np.zeros(a.sum()), np.ones(b.sum())]
            idx = np.random.default_rng(0).permutation(len(t)); tr, te = idx[:len(t) * 7 // 10], idx[len(t) * 7 // 10:]
            m = xgb.train(dict(objective='binary:logistic', max_depth=4, eta=.2, nthread=8), xgb.DMatrix(Z[tr], t[tr]), 100)
            r[nm] = float(roc_auc_score(t[te], m.predict(xgb.DMatrix(Z[te]))))
        out.setdefault(lab, {})[gname] = r
        print(lab, gname, {k: round(v, 3) for k, v in r.items()}, flush=True)
(H / 'event_features.json').write_text(json.dumps(out, indent=1) + '\n')
