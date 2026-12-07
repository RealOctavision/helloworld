"""Does the server fingerprint (smallest server->client packet) change over time, esp. at the 2025-02-17 drift event?
Source: CESNET-QUICEXT-25-M.h5. Days: every day 2025-02-01..2025-03-10, plus every 10th day elsewhere.
Per day and provider (by label): median smallest received packet, share < 32B, median first received packet size,
restricted to client CID 0 B / server CID 8 B. Output: fingerprint_by_day.json
Usage: python check_fingerprint_time.py OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, tables

ROOT = Path(__file__).resolve().parents[2]
H5 = ROOT / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
ENUM = json.load(open(ROOT / 'research/2026-09-22_plan_support/data/inspection.json'))['APP_enum']
OUT = Path(sys.argv[1])
def prov(n):
    if n.startswith(('google-', 'youtube', 'firebase', 'chrome-')): return 'Google'
    if n.startswith(('facebook-', 'instagram', 'whatsapp')): return 'Meta'
    return 'other'
PROV = np.array([prov(ENUM[str(a)]) for a in range(53)])
res = {}
with tables.open_file(H5) as h5:
    nodes = sorted(h5.root.flows._f_iter_nodes(), key=lambda n: n._v_name)
    for i, n in enumerate(nodes):
        d = n._v_name[1:]
        if not ('20250201' <= d <= '20250310' or i % 10 == 0): continue
        ppi = n.read(field='PPI'); dr, size = ppi[:, 1], ppi[:, 2].astype(float)
        rmin = np.where(dr == -1, size, np.inf).min(1)
        first = np.where(dr == -1, size, np.nan); idx = np.argmax(dr == -1, 1)
        first = size[np.arange(len(size)), idx]; has = (dr == -1).any(1)
        ok = np.isfinite(rmin) & has & (np.char.str_len(n.read(field='QUIC_OCCID')) == 0) & (np.char.str_len(n.read(field='QUIC_SCID')) == 16)
        P = PROV[n.read(field='APP')]
        res[d] = {}
        for p in ['Google', 'Meta', 'other']:
            m = ok & (P == p)
            v = rmin[m]; vals, cnt = np.unique(v, return_counts=True)
            res[d][p] = {'n': int(m.sum()), 'rmin_median': float(np.median(v)), 'lt32': float(np.mean(v < 32)),
                         'rmin_top3': [[int(a), int(b)] for a, b in sorted(zip(vals, cnt), key=lambda t: -t[1])[:3]],
                         'first_recv_median': float(np.median(first[m]))}
        print(d, {p: (res[d][p]['rmin_median'], res[d][p]['rmin_top3'][0], res[d][p]['first_recv_median']) for p in res[d]}, flush=True)
json.dump(res, open(OUT / 'fingerprint_by_day.json', 'w'), indent=1)
