"""Label-free change-point scan of server fingerprints, per network operator (DST_ASN), 360 days of M.
Fingerprint channels (from extract.py), flows restricted to client CID = 0 B and the operator's usual server CID length:
  rmin   smallest server->client packet size (exact value, >80 B pooled)
  first  first server->client datagram size (exact value; values outside the operator's top 15 pooled)
  srv10  server bytes within the first 10 packets (handshake flight), 250-byte bins, clipped at 15,000
Score for day t = total-variation distance (TVD) between the pooled distribution of 14 available days ending 7 days
before t and 14 available days starting 7 days after t (the 14-day gap lets a gradual rollout show as one step).
A change point is a local maximum (+-21 days) of the score >= 0.15 with >= 300 flows on each side.
Operators with < 20,000 usable flows are skipped.
Usage: python changepoints.py   (reads tmp/server_fp, writes changepoints.json and daily_fp.json here)
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
F = ROOT / 'tmp/server_fp'
A = {k: np.load(F / f'm_{k}.npy', mmap_mode='r') for k in ['day', 'asn', 'app', 'occid', 'scid', 'rmin', 'first', 'srv10']}
ENUM = json.load(open(ROOT / 'research/2026-09-22_plan_support/data/inspection.json'))['APP_enum']
day, asn = np.asarray(A['day']), np.asarray(A['asn'])
days = np.unique(day)
# operators: ASNs with >= 300k flows in the year
ua, uc = np.unique(asn, return_counts=True)
ops = [int(a) for a, c in sorted(zip(ua, uc), key=lambda t: -t[1]) if c >= 300_000]
W, G, THR, MINN, NB = 14, 7, 0.15, 300, 21
out, daily = {}, {}
for op in ops:
    k = np.flatnonzero(asn == op)
    occ, scid, app = np.asarray(A['occid'])[k], np.asarray(A['scid'])[k], np.asarray(A['app'])[k]
    sc_mode = int(np.bincount(scid).argmax())
    keep = (occ == 0) & (scid == sc_mode); k = k[keep]
    if len(k) < 20_000: continue
    d = day[k]; di = np.searchsorted(days, d)
    labels = np.bincount(np.asarray(A['app'])[k], minlength=53); top_labels = [ENUM[str(i)] for i in np.argsort(-labels)[:3]]
    res = {'n': int(len(k)), 'server_cid': sc_mode, 'top_labels': top_labels,
           'label_share': [round(float(x), 3) for x in np.sort(labels)[::-1][:3] / labels.sum()], 'channels': {}}
    rmin = np.minimum(np.asarray(A['rmin'])[k], 81)
    first = np.asarray(A['first'])[k]
    fv, fc = np.unique(first, return_counts=True); topf = fv[np.argsort(-fc)[:15]]
    first_c = np.where(np.isin(first, topf), first, -1)
    daily[op] = {}
    srv10 = np.minimum(np.asarray(A['srv10'])[k], 15000) // 250
    for ch, v in [('rmin', rmin), ('first', first_c), ('srv10', srv10)]:
        cats, vi = np.unique(v, return_inverse=True)
        M = np.zeros((len(days), len(cats))); np.add.at(M, (di, vi), 1)
        n = M.sum(1); avail = np.flatnonzero(n > 0)
        score = np.full(len(days), np.nan)
        for j in range(W + G, len(avail) - W - G + 1):
            b, a = M[avail[j - G - W:j - G]].sum(0), M[avail[j + G:j + G + W]].sum(0)
            if b.sum() < MINN or a.sum() < MINN: continue
            score[avail[j]] = 0.5 * np.abs(b / b.sum() - a / a.sum()).sum()
        cps = []
        for j in range(len(days)):
            s = score[j]
            if not np.isfinite(s) or s < THR: continue
            nb = score[max(0, j - NB):j + NB + 1]
            if s < np.nanmax(nb): continue
            jj = int(np.searchsorted(avail, j)); b = M[avail[jj - G - W:jj - G]].sum(0); a = M[avail[jj + G:jj + G + W]].sum(0)
            mode_b, mode_a = cats[b.argmax()], cats[a.argmax()]
            cps.append({'day': int(days[j]), 'tvd': round(float(s), 3), 'mode_before': int(mode_b), 'mode_after': int(mode_a),
                        'share_mode_before': round(float(b.max() / b.sum()), 3), 'share_mode_after': round(float(a.max() / a.sum()), 3)})
        res['channels'][ch] = cps
        med = [float(cats[np.argmax(M[i])]) if n[i] >= 50 else None for i in range(len(days))]
        daily[op][ch + '_mode'] = med
    daily[op]['n'] = np.bincount(di, minlength=len(days)).tolist()
    out[op] = res
    print(op, res['n'], 'cid', sc_mode, top_labels, {c: [(x['day'], x['tvd'], x['mode_before'], x['mode_after']) for x in v]
                                                     for c, v in res['channels'].items()}, flush=True)
json.dump(out, open(H / 'changepoints.json', 'w'), indent=1)
json.dump({'days': days.tolist(), 'ops': {str(k): v for k, v in daily.items()}}, open(H / 'daily_fp.json', 'w'))
