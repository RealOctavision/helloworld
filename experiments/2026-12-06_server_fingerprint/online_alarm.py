"""Online (past-only) label-free alarm per operator.
Day t: TVD between the last 7 available days [t-6..t] and a baseline of the 28 available days ending 7 days earlier,
for each fingerprint channel (rmin, first, srv10; same definitions and flow filter as changepoints.py).
Alarm = TVD >= threshold on any channel; after an alarm the operator is silent for 28 days (one alarm per episode).
Reports, for thresholds 0.15/0.20/0.25, every alarm (operator, day, channel) over the 360 days.
Usage: python online_alarm.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
F = ROOT / 'tmp/server_fp'
A = {k: np.load(F / f'm_{k}.npy', mmap_mode='r') for k in ['day', 'asn', 'occid', 'scid', 'rmin', 'first', 'srv10']}
day, asn = np.asarray(A['day']), np.asarray(A['asn']); days = np.unique(day)
CP = json.load(open(H / 'changepoints.json'))
out = {}
series = {}
for op, info in CP.items():
    op = int(op); k = np.flatnonzero((asn == op) & (np.asarray(A['occid']) == 0) & (np.asarray(A['scid']) == info['server_cid']))
    di = np.searchsorted(days, day[k])
    first = np.asarray(A['first'])[k]; fv, fc = np.unique(first, return_counts=True); topf = fv[np.argsort(-fc)[:15]]
    chans = {'rmin': np.minimum(np.asarray(A['rmin'])[k], 81), 'first': np.where(np.isin(first, topf), first, -1),
             'srv10': np.minimum(np.asarray(A['srv10'])[k], 15000) // 250}
    series[op] = {}
    for ch, v in chans.items():
        cats, vi = np.unique(v, return_inverse=True); M = np.zeros((len(days), len(cats))); np.add.at(M, (di, vi), 1)
        avail = np.flatnonzero(M.sum(1) > 0); s = np.full(len(days), np.nan)
        for j in range(35, len(avail)):
            r, b = M[avail[j - 6:j + 1]].sum(0), M[avail[j - 34:j - 6]].sum(0)
            if r.sum() >= 300 and b.sum() >= 1000: s[avail[j]] = 0.5 * np.abs(r / r.sum() - b / b.sum()).sum()
        series[op][ch] = s
for thr in [0.15, 0.20, 0.25]:
    alarms = []
    for op, chs in series.items():
        quiet = -1
        for j in range(len(days)):
            if j <= quiet: continue
            hit = [(ch, round(float(s[j]), 3)) for ch, s in chs.items() if np.isfinite(s[j]) and s[j] >= thr]
            if hit: alarms.append((op, int(days[j]), hit)); quiet = j + 28
    out[str(thr)] = alarms
    print(thr, len(alarms)); [print('  ', a) for a in alarms]
json.dump(out, open(H / 'online_alarm.json', 'w'), indent=1)
json.dump({'days': days.tolist(), 'series': {str(o): {c: [None if not np.isfinite(x) else round(float(x), 4) for x in s] for c, s in v.items()}
                                              for o, v in series.items()}}, open(H / 'online_series.json', 'w'))
