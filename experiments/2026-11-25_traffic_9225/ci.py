"""Day bootstrap (1,000, seed 0, 361 collection days) of the pooled byte-share error difference: final 92.25 vs 89.81.
usage: uv run -q --with numpy python ci.py -> ci.json"""
import json
from pathlib import Path
import numpy as np
E = Path(__file__).resolve().parent.parent; C = 53; F = E / '2026-11-18_report_followup/remote'
y = np.load(F / 'fresh/y.npy').astype('i8'); w = np.load(F / 'fresh/bytes.npy').astype('f8')
day = np.unique(np.load(E / '2026-11-18_final_headtohead/test/day.npy'), return_inverse=True)[1]; D = day.max() + 1
def per_day(lbl): m = np.zeros(D * C); np.add.at(m, day * C + lbl, w); return m.reshape(D, C)
T = per_day(y)
P = {k: per_day(np.load(p).astype('i8')) for k, p in [('old', F / 'fresh_results/always.npy'),
     ('new', E / '2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy')]}
def e(t, p): return 50 * np.abs(p / p.sum() - t / t.sum()).sum()
B = np.random.default_rng(0).integers(0, D, (1000, D))
d = np.array([e(T[b].sum(0), P['new'][b].sum(0)) - e(T[b].sum(0), P['old'][b].sum(0)) for b in B])
r = dict(days=int(D), old=e(T.sum(0), P['old'].sum(0)), new=e(T.sum(0), P['new'].sum(0)), ci=np.percentile(d, [2.5, 97.5]).tolist())
r['diff'] = r['new'] - r['old']; print(r); (Path(__file__).parent / 'ci.json').write_text(json.dumps(r, indent=1) + '\n')
