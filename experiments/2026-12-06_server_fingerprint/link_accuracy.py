"""Do server-fingerprint change points coincide with accuracy drops of models trained before them?
Evaluation data: XS 360-day sample (tmp/drift/xs; no XS row is a training row of any saved model), population weights,
DST_ASN joined by ID (extract.py). Saved fused predictions of the drift study (drift/common.pred).
Change points of one operator within 21 days are one event [t0, t1] (a rollout). For an event and a model whose training
ended >= 21 days before t0:
  d_op   = weighted accuracy on that operator's flows, days [t1+7, t1+21) minus days [t0-21, t0-7)
  d_rest = same for all other flows;  DiD = d_op - d_rest
Placebo: the same DiD at every 7th day t' of that model's post-training period for the same operator; we report where the
real DiD falls in that distribution. CI: day bootstrap (1000).
Usage: python link_accuracy.py
"""
import json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/2026-11-28_past_future/drift'))
from common import XS, load, pred, weights  # noqa: E402

y, d = (np.asarray(a) for a in load('y', 'day', base=XS)); w = weights(XS)
asn = np.load(ROOT / 'tmp/server_fp/xs_asn.npy')
CP = json.load(open(H / 'changepoints.json'))
MODELS = [('pw815w9', 'w9', 20240831), ('pg815w9', 'w9', 20240831), ('pw815w6', 'w6', 20241130), ('pg815w6', 'w6', 20241130),
          ('pw815', 'past', 20241231), ('pg815', 'past', 20241231), ('pw815w3', 'w3', 20250228), ('pg815w3', 'w3', 20250228)]
P = {r: (pred(r, win, 'xs') == y) for r, win, _ in MODELS}
days = np.unique(d)
def shift(t, k): return int((date(t // 10000, t // 100 % 100, t % 100) + timedelta(days=k)).strftime('%Y%m%d'))
def acc(ok, m): return np.average(ok[m], weights=w[m]) * 100 if m.any() else np.nan

DAYIDX = {}
def groups(op):
    """per-day row indices for the operator's flows and for all other flows (cached)."""
    if op not in DAYIDX:
        is_op = asn == op; order = np.argsort(d, kind='stable'); ds = d[order]
        cuts = np.searchsorted(ds, days); ends = np.append(cuts[1:], len(ds))
        DAYIDX[op] = {int(x): (order[a:b][is_op[order[a:b]]], order[a:b][~is_op[order[a:b]]]) for x, a, b in zip(days, cuts, ends)}
    return DAYIDX[op]

def did(ok, op, t0, t1=None, rng=None):
    t1 = t0 if t1 is None else t1
    g = groups(op)
    bd = days[(days >= shift(t0, -21)) & (days < shift(t0, -7))]; ad = days[(days >= shift(t1, 7)) & (days < shift(t1, 21))]
    if len(bd) == 0 or len(ad) == 0: return np.nan, 0, 0
    if rng is not None: bd = rng.choice(bd, len(bd)); ad = rng.choice(ad, len(ad))
    def pooled(sel, which):
        idx = np.concatenate([g[int(x)][which] for x in sel])
        return (np.average(ok[idx], weights=w[idx]) * 100 if len(idx) else np.nan), len(idx)
    (oa, na), (ob, nb) = pooled(ad, 0), pooled(bd, 0)
    (ra, _), (rb, _) = pooled(ad, 1), pooled(bd, 1)
    return (oa - ob) - (ra - rb), na, nb

# merge channels: change points of one operator within 21 days form one event (t0, t1)
def dd(a, b): return (date(a // 10000, a // 100 % 100, a % 100) - date(b // 10000, b // 100 % 100, b % 100)).days
events = []
for op, r in CP.items():
    pts = sorted({c['day'] for ch in r['channels'].values() for c in ch})
    cur = None
    for t in pts:
        if cur and dd(t, cur[1]) <= 21: cur[1] = t
        else:
            if cur: events.append((int(op), *cur))
            cur = [t, t]
    if cur: events.append((int(op), *cur))
rng = np.random.default_rng(0)
rows = []
for op, t0, t1 in events:
    for run, win, end in MODELS:
        if shift(end, 21) > t0: continue
        ok = P[run]; v, na, nb = did(ok, op, t0, t1)
        if na < 150 or nb < 150 or not np.isfinite(v): continue
        boots = [did(ok, op, t0, t1, rng)[0] for _ in range(300)]
        placebo = []
        for t2 in days[(days >= shift(end, 21)) & (days <= shift(int(days[-1]), -21))][::7]:
            if any(o == op and dd(int(t2), e1) <= 28 and dd(e0, int(t2)) <= 28 for o, e0, e1 in events): continue
            pv = did(ok, op, int(t2))[0]
            if np.isfinite(pv): placebo.append(pv)
        rows.append(dict(op=op, t0=t0, t1=t1, run=run, did=round(float(v), 2), ci=[round(float(x), 2) for x in np.nanpercentile(boots, [2.5, 97.5])],
                         n_after=na, n_before=nb, placebo_n=len(placebo),
                         placebo_rank=round(float(np.mean(np.array(placebo) <= v)), 3) if placebo else None,
                         placebo_p05=round(float(np.percentile(placebo, 5)), 2) if placebo else None))
        print(rows[-1], flush=True)
json.dump({'events': events, 'rows': rows}, open(H / 'link_accuracy.json', 'w'), indent=1)
