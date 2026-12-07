"""Daily server handshake flight (bytes the server sends before the client's 2nd non-Initial ack: proxy = server bytes within
the first 10 packets) for Google vs non-Google services, M sample, Jan 1 - Mar 31 2025 plus monthly 2024-06..2025-05.
Output: event_server.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, MONTHS, load, weights  # noqa: E402
names = json.loads((H.parent / 'code/protocol.json').read_text())['cohorts']['all53']['classes']
goog = np.array([n.startswith('google') or n == 'youtube' for n in names])
y, d, m, X = (np.asarray(a) for a in load('y', 'day', 'month', 'X')); w = weights()
srv10 = np.where(X[:, 1, :10] < 0, X[:, 2, :10], 0).sum(1)
big_srv = (np.where(X[:, 1, :10] < 0, X[:, 2, :10], 0) >= 1150).sum(1)
g = goog[y]
def stat(k):
    return dict(srv10_median=float(np.median(srv10[k])), srv10_mean=float(np.average(srv10[k], weights=w[k])),
                big_srv_pkts=float(np.average(big_srv[k], weights=w[k])), n=int(k.sum()))
out = dict(daily={}, monthly={})
for dd in np.unique(d):
    if 20250101 <= dd <= 20250331:
        k = d == dd
        out['daily'][str(dd)] = dict(google=stat(k & g) if (k & g).sum() > 20 else None, other=stat(k & ~g))
for mm in MONTHS:
    k = m == mm; out['monthly'][str(mm)] = dict(google=stat(k & g), other=stat(k & ~g))
(H / 'event_server.json').write_text(json.dumps(out, indent=1) + '\n')
for k, v in list(out['daily'].items())[8:26]:
    print(k, 'google', v['google'] and (v['google']['srv10_median'], round(v['google']['big_srv_pkts'], 2)), 'other', (v['other']['srv10_median'], round(v['other']['big_srv_pkts'], 2)))
for k, v in out['monthly'].items():
    print(k, 'google', v['google']['srv10_median'], round(v['google']['big_srv_pkts'], 2), 'other', v['other']['srv10_median'], round(v['other']['big_srv_pkts'], 2))
