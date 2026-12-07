"""RQ3: what changed in the traffic, month by month (M 360-day sample, natural rows only, population-weighted).
Per month and per service: post-quantum key share (TLS key_share ext 51 length > 1000 B), QUIC version mix, ClientHello size
(first client packet), number of TLS extensions, user-agent presence; per service x month standardized feature shift
(47 features of mechanism_drift.py) relative to the training window Jun-Dec 2024. Output: rq3_timeseries.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, H, MONTHS, load, weights  # noqa: E402

y, month, nat, et, el, qver, X, s, ua = load('y', 'month', 'natural', 'ext_type', 'ext_len', 'qver', 'X', 's', 'ua')
y, month, nat = np.asarray(y), np.asarray(month), np.asarray(nat)
w = weights()
et, el = np.asarray(et), np.asarray(el)
ks = np.where(et == 51, el, -1).max(1)  # key_share length (-1 if absent)
pq = ks > 1000
next_ = (et >= 0).sum(1)
X = np.asarray(X); first = np.where(X[:, 1, 0] > 0, X[:, 2, 0], 0)
qv = np.asarray(qver); uap = np.char.str_len(np.asarray(ua).astype('S')) > 0
names = json.loads((H.parent / 'code/protocol.json').read_text())['cohorts']['all53']['classes']
F = np.c_[X[:, 1, :10] * X[:, 2, :10], np.log1p(np.abs(np.asarray(s)))]


def wmean(v, k):
    return float(np.average(v[k], weights=w[k])) if k.any() else None


out = dict(overall={}, by_service={}, versions={})
for m in MONTHS:
    k = (month == m) & nat
    out['overall'][str(m)] = dict(pq_share=wmean(pq, k & (ks >= 0)), keyshare_present=wmean(ks >= 0, k), clienthello=wmean(first, k & (first > 0)),
                                  n_ext=wmean(next_, k), ua_present=wmean(uap, k))
    vals, cnt = np.unique(qv[k], return_counts=True)
    out['versions'][str(m)] = {hex(int(v)): int(c) for v, c in zip(vals, cnt) if c >= 20}
src = np.isin(month, MONTHS[:7])
for c in range(C):
    kc = y == c
    base = kc & src
    mu, sd = np.average(F[base], 0, w[base]), np.sqrt(np.average((F[base] - np.average(F[base], 0, w[base])) ** 2, 0, w[base])) + 1e-3
    row = {}
    for m in MONTHS:
        k = kc & (month == m)  # all sampled rows of the class (natural + capped), weighted
        if k.sum() < 30:
            continue
        shift = (np.average(F[k], 0, w[k]) - mu) / sd
        row[str(m)] = dict(n=int(k.sum()), pq_share=wmean(pq, k & (ks >= 0)), clienthello=wmean(first, k & (first > 0)), n_ext=wmean(next_, k),
                           v1_share=wmean(qv == 1, k), shift_rms=float(np.sqrt(np.mean(shift ** 2))), top_shift=int(np.argmax(np.abs(shift))),
                           top_shift_val=float(shift[np.argmax(np.abs(shift))]))
    out['by_service'][names[c]] = row
(H / 'rq3_timeseries.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out['overall'], indent=0))
print(json.dumps(out['versions'], indent=0)[:1500])
