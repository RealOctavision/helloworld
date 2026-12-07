"""Within-domain feature drift: for each past top group (>=200 test flows, service with >=2 named groups), standardized shift of
the group's mean features (signed sizes of the first 10 packets, log1p of 37 flow statistics) from training base rows to
test rows, vs recall gain (mechanism_group.json). Output: mechanism_drift.json"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; C = 53; DATA = Path('<project>/tmp/past_future/data')
G = json.loads((H / 'code/groups.json').read_text()); owner = np.array(G['owner']); names = G['names']; base_n = G['base_n']
rows = json.loads((H / 'mechanism_group.json').read_text())['rows']
sub = np.load(H / 'code/sub_train.npy')[:base_n]
def feats(split, idx):
    X = np.load(DATA / split / 'X.npy', mmap_mode='r'); s = np.load(DATA / split / 's.npy', mmap_mode='r')
    idx = np.sort(idx); x = np.asarray(X[idx]); return np.c_[x[:, 1, :10] * x[:, 2, :10], np.log1p(np.abs(np.asarray(s[idx])))]
R = H.parent / '2026-11-18_report_followup/remote/matched/test'
yt = np.load(R / 'y.npy'); sni = np.load(H / 'test_sni.npy').astype('S')
rng = np.random.default_rng(0); out = []
gid = {(owner[g], names[g]): g for g in range(len(owner))}
for r in rows:
    g = gid[(r['service'], r['group'])]
    tr = np.flatnonzero(sub == g); te = np.flatnonzero((yt == r['service']) & (sni == r['group'].encode()))
    tr = rng.choice(tr, min(len(tr), 5000), replace=False); te = rng.choice(te, min(len(te), 5000), replace=False)
    a, b = feats('train', tr), feats('test', te)
    sd = np.sqrt((a.var(0) + b.var(0)) / 2) + 1e-3
    out.append(dict(r, drift=float(np.sqrt(np.mean(((a.mean(0) - b.mean(0)) / sd) ** 2)))))
d = np.array([o['drift'] for o in out]); g_ = np.array([o['gain'] for o in out]); w = np.array([o['wide'] for o in out])
rho, p = spearmanr(d, g_); rw, pw = spearmanr(d, w)
q = np.quantile(d, [1 / 3, 2 / 3]); terc = [float(g_[(d >= a) & (d <= b)].mean()) for a, b in ((0, q[0]), (q[0], q[1]), (q[1], 99))]
res = dict(n=len(out), drift_vs_gain=dict(spearman=float(rho), p=float(p)), drift_vs_wide_recall=dict(spearman=float(rw), p=float(pw)),
           gain_by_drift_tercile=terc, drift_terciles=q.tolist())
print(json.dumps(res, indent=1)); (H / 'mechanism_drift.json').write_text(json.dumps(dict(res, rows=out), indent=1, default=float) + '\n')
