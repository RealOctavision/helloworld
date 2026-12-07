"""E5 (design fixed in e5_설계.md before running): server-response alarm with the client group held fixed.
Rule G: per operator, client groups = client first-datagram sizes with >= 5% of the operator's flows up to 2024-12-31.
        Per group, TVD of srv10 (250B bins, clip 15000) between the last 7 available days and the 28 available days
        ending 7 days earlier (r >= 300, b >= 1000). Day score = mean of group TVDs weighted by recent-7-day group counts.
Rule C: TVD of the client first-size distribution (calibration top-15 values + other), same windows (labels alarms).
Thresholds: per-operator p99 of scores up to 2024-12-31, 28-day silence, test 2025-01-01..end (as E4). Also 0.15 full year.
Harm per alarm day t: DiD (operator minus rest, [t+7,t+21) vs [t-21,t-7)) for pw/pg815 w9/w6/past models whose training
ended >= 21 days before t; harmful = majority of models with DiD <= -3pp and bootstrap (300) CI upper < 0.
Usage: python e5_group_alarm.py   (needs tmp/server_fp/m_cfirst.npy from e5_extract_cfirst.py)
"""
import json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/2026-11-28_past_future/drift'))
from common import XS, load, pred, weights  # noqa: E402

F = ROOT / 'tmp/server_fp'
A = {k: np.load(F / f'm_{k}.npy', mmap_mode='r') for k in ['day', 'asn', 'occid', 'scid', 'srv10', 'cfirst']}
day, asn = np.asarray(A['day']), np.asarray(A['asn']); days = np.unique(day)
CP = json.load(open(H / 'changepoints.json'))
NAMES = {15169: 'Google', 32934: 'Meta', 13335: 'Cloudflare', 20940: 'Akamai', 396982: 'Google Cloud', 54113: 'Fastly', 8075: 'Microsoft'}
CAL = days <= 20241231; TEST = days >= 20250101


def tvd_series(M, avail):
    """M: days x categories counts. Returns (score, recent count) per day, past-only windows over available days."""
    s = np.full(len(days), np.nan); nr = np.zeros(len(days))
    for j in range(35, len(avail)):
        r, b = M[avail[j - 6:j + 1]].sum(0), M[avail[j - 34:j - 6]].sum(0)
        if r.sum() >= 300 and b.sum() >= 1000: s[avail[j]] = 0.5 * np.abs(r / r.sum() - b / b.sum()).sum(); nr[avail[j]] = r.sum()
    return s, nr


def counts(di, v):
    cats, vi = np.unique(v, return_inverse=True); M = np.zeros((len(days), len(cats))); np.add.at(M, (di, vi), 1); return M


series, groups_used = {}, {}
for op, info in CP.items():
    op = int(op); k = np.flatnonzero((asn == op) & (np.asarray(A['occid']) == 0) & (np.asarray(A['scid']) == info['server_cid']))
    di = np.searchsorted(days, day[k]); cf = np.asarray(A['cfirst'])[k]; sv = np.minimum(np.asarray(A['srv10'])[k], 15000) // 250
    avail = np.flatnonzero(np.bincount(di, minlength=len(days)) > 0)
    cal = CAL[di]; cv, cc = np.unique(cf[cal], return_counts=True)
    grp = cv[cc / cc.sum() >= 0.05]; groups_used[op] = [[int(g), round(float(c / cc.sum()), 3)] for g, c in zip(cv, cc) if g in grp]
    num, den = np.zeros(len(days)), np.zeros(len(days))
    for g in grp:
        m = cf == g; s, nr = tvd_series(counts(di[m], sv[m]), avail)
        ok = np.isfinite(s); num[ok] += s[ok] * nr[ok]; den[ok] += nr[ok]
    G = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    top = cv[np.argsort(-cc)[:15]]; C, _ = tvd_series(counts(di, np.where(np.isin(cf, top), cf, -1)), avail)
    series[op] = {'G': G, 'C': C}


def alarms(s, thr, window):
    out, quiet = [], -1
    for j in np.flatnonzero(window):
        if j > quiet and np.isfinite(s[j]) and s[j] >= thr: out.append(int(days[j])); quiet = j + 28
    return out


# ---- accuracy judgment (same DiD as link_accuracy.py)
y, d = (np.asarray(a) for a in load('y', 'day', base=XS)); w = weights(XS); xasn = np.load(F / 'xs_asn.npy')
MODELS = [('pw815w9', 'w9', 20240831), ('pg815w9', 'w9', 20240831), ('pw815w6', 'w6', 20241130), ('pg815w6', 'w6', 20241130),
          ('pw815', 'past', 20241231), ('pg815', 'past', 20241231)]
P = {r: (pred(r, win, 'xs') == y) for r, win, _ in MODELS}
xdays = np.unique(d)
def shift(t, k): return int((date(t // 10000, t // 100 % 100, t % 100) + timedelta(days=k)).strftime('%Y%m%d'))
IDX = {}
def gidx(op):
    if op not in IDX:
        is_op = xasn == op; order = np.argsort(d, kind='stable'); ds = d[order]
        cuts = np.searchsorted(ds, xdays); ends = np.append(cuts[1:], len(ds))
        IDX[op] = {int(x): (order[a:b][is_op[order[a:b]]], order[a:b][~is_op[order[a:b]]]) for x, a, b in zip(xdays, cuts, ends)}
    return IDX[op]
def did(ok, op, t, rng=None):
    g = gidx(op)
    bd = xdays[(xdays >= shift(t, -21)) & (xdays < shift(t, -7))]; ad = xdays[(xdays >= shift(t, 7)) & (xdays < shift(t, 21))]
    if len(bd) == 0 or len(ad) == 0: return np.nan, 0
    if rng is not None: bd, ad = rng.choice(bd, len(bd)), rng.choice(ad, len(ad))
    def pooled(sel, which):
        idx = np.concatenate([g[int(x)][which] for x in sel]); return (np.average(ok[idx], weights=w[idx]) * 100 if len(idx) else np.nan), len(idx)
    (oa, na), (ob, nb) = pooled(ad, 0), pooled(bd, 0); (ra, _), (rb, _) = pooled(ad, 1), pooled(bd, 1)
    return (oa - ob) - (ra - rb), min(na, nb)
rng = np.random.default_rng(0)
def judge(op, t):
    res = []
    for run, _, end in MODELS:
        if shift(end, 21) > t: continue
        v, n = did(P[run], op, t)
        if not np.isfinite(v) or n < 150: continue
        hi = float(np.nanpercentile([did(P[run], op, t, rng)[0] for _ in range(300)], 97.5))
        res.append(dict(run=run, did=round(float(v), 2), ci_hi=round(hi, 2), n=int(n)))
    harm = sum(r['did'] <= -3 and r['ci_hi'] < 0 for r in res)
    verdict = 'unknown' if not res else 'harmful' if harm > len(res) / 2 else 'harmless'
    return dict(verdict=verdict, models=res)


out = {'groups': {NAMES[o]: g for o, g in groups_used.items()}, 'rules': {}}
e4 = json.load(open(H / 'e4_pre_registered.json'))['operators']
for rule in ['G', 'C', 'E4']:
    rows, thr_info = [], {}
    for op in series:
        if rule == 'E4':
            al = [a for a, _ in e4[NAMES[op]]['alarms_per_op_threshold']]
        else:
            s = series[op][rule]; c = s[CAL & np.isfinite(s)]; thr = float(np.percentile(c, 99)); thr_info[NAMES[op]] = round(thr, 4)
            al = alarms(s, thr, TEST)
        for t in al: rows.append(dict(op=NAMES[op], day=t, **judge(op, t)))
    out['rules'][rule] = dict(thresholds=thr_info, alarms=rows,
                              n=len(rows), n_harmful=sum(r['verdict'] == 'harmful' for r in rows), n_harmless=sum(r['verdict'] == 'harmless' for r in rows))
    print(f'== rule {rule}: {len(rows)} alarms, harmful {out["rules"][rule]["n_harmful"]}, harmless {out["rules"][rule]["n_harmless"]}', thr_info)
    for r in rows: print('  ', r['op'], r['day'], r['verdict'], [(m['run'], m['did'], m['ci_hi']) for m in r['models']])
out['full_year_0.15'] = {rule: [(NAMES[op], t) for op in series for t in alarms(series[op][rule], 0.15, np.ones(len(days), bool))] for rule in ['G', 'C']}
print('full year 0.15', out['full_year_0.15'])
print('groups', out['groups'])
json.dump(out, open(H / 'e5_group_alarm.json', 'w'), indent=1)
json.dump({'days': days.tolist(), 'series': {NAMES[o]: {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v] for k, v in s.items()}
                                             for o, s in series.items()}}, open(H / 'e5_series.json', 'w'))
