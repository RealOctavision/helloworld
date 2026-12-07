"""Can the Feb-17 event be detected without labels? Daily label-free signals for pw815/pg815 on XS (population-weighted):
mean max-softmax confidence, share of flows with confidence < 0.5, and Jensen-Shannon divergence of the predicted-service
distribution from the Jan-2025 reference; compared with daily accuracy. Output: monitor_labelfree.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, L, XS, load, weights  # noqa: E402
from predict import lengths  # noqa: E402
y, d, X = (np.asarray(a) for a in load('y', 'day', 'X', base=XS)); w = weights(XS)
tree = np.asarray(np.load(L / 'xs_code_tree.npy'), 'f4'); lg = lengths(X); days = np.unique(d); di = np.searchsorted(days, d)
def js(p, q):
    m = (p + q) / 2; f = lambda a, b: np.sum(np.where(a > 0, a * np.log(a / np.maximum(b, 1e-12)), 0)); return float((f(p, m) + f(q, m)) / 2)
out = dict(days=days.tolist(), runs={})
for run in ('pw815', 'pg815'):
    b = np.array(json.loads((H.parent / f'code/{run}/frozen.json').read_text())['bias'], 'f4')
    z = .75 * np.asarray(np.load(L / f'xs_{run}.npy'), 'f4') + .25 * tree + b[lg]
    z -= z.max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    conf = pr.max(1); p = pr.argmax(1)
    W = np.bincount(di, weights=w)
    mc = np.bincount(di, weights=w * conf) / W; low = np.bincount(di, weights=w * (conf < .5)) / W; acc = np.bincount(di, weights=w * (p == y)) / W
    ref = (d >= 20250101) & (d <= 20250131); q = np.bincount(p[ref], weights=w[ref], minlength=53); q /= q.sum()
    jsd = [js(np.bincount(p[di == i], weights=w[di == i], minlength=53) / W[i], q) for i in range(len(days))]
    out['runs'][run] = dict(conf=mc.tolist(), low=low.tolist(), js=jsd, acc=acc.tolist())
    k = (days >= 20250101) & (days <= 20250331) & ~((days >= 20250315) & (days <= 20250318))
    pre = k & (days < 20250217); post = k & (days >= 20250217)
    for nm, v in (('conf', mc), ('low', low), ('js', np.array(jsd)), ('acc', acc)):
        a, bb = v[pre], v[post]; zsc = (bb.mean() - a.mean()) / a.std()
        print(run, nm, 'pre %.4f post %.4f  shift in pre-SD %.1f' % (a.mean(), bb.mean(), zsc))
    ki = np.flatnonzero((days >= 20250210) & (days <= 20250220))
    print('  daily conf', [(int(days[i]) % 10000, round(mc[i], 3)) for i in ki])
(H / 'monitor_labelfree.json').write_text(json.dumps(out) + '\n')
