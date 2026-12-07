"""Descriptive: what UNC selects vs TOP at K=500 on the fresh model (overlap, bytes, errors caught, misattributed bytes removed)."""
import json
from pathlib import Path
import numpy as np
import review_policies as rp
H = Path(__file__).resolve().parent
b = np.load(rp.R / 'fresh/bytes.npy').astype('f8'); y = np.load(rp.R / 'fresh/y.npy').astype(np.int64); mon = np.load(rp.R / 'fresh/month.npy')
p = np.load(rp.EXP / '2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy').astype(np.int64)
conf = rp.softmax_max(np.load(rp.EXP / '2026-11-22_domain_cnn/scores/ens_g3/test/z.npy', mmap_mode='r'))
rows = []
for m in np.unique(mon):
    t = np.flatnonzero(mon == m); bb, yy, pp, cc = b[t], y[t], p[t], conf[t]; T = bb.sum(); n = len(t); K = 500
    perm = np.random.default_rng(87001 + int(m)).permutation(n)
    top = perm[np.argsort(-bb[perm], kind='stable')][:K]; unc = perm[np.argsort(-(bb * (1 - cc))[perm], kind='stable')][:K]
    wrong = pp != yy
    rows.append(dict(overlap=len(np.intersect1d(top, unc)) / K, top_errors=int(wrong[top].sum()), unc_errors=int(wrong[unc].sum()),
                     top_mis_removed=float(bb[top][wrong[top]].sum() / bb[wrong].sum()), unc_mis_removed=float(bb[unc][wrong[unc]].sum() / bb[wrong].sum()),
                     top_median_rank=float(np.median(np.argsort(np.argsort(-bb))[top])), unc_median_rank=float(np.median(np.argsort(np.argsort(-bb))[unc]))))
a = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
print(json.dumps(a, indent=1)); (H / 'selection_anatomy.json').write_text(json.dumps(dict(mean=a, months=rows), indent=1) + '\n')
