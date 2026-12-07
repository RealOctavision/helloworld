"""Is a fingerprint change client-side or server-side?
Key fact found 2026-12-07: Google's first server datagram mirrors the client's first datagram size (1250->1250, 1200->1200),
and Google's smallest ACK size follows the client group too. So a change in the client mix (e.g. a browser release) moves
server-side-looking fingerprints.
For each operator and two windows around each harmful event, report:
  - client mix: share of client first-datagram sizes
  - within the dominant client group (same client first size): server first size, smallest received packet, srv10 median
A change that persists WITHIN a fixed client group is attributed to the server side (or to traffic mix behind it).
Usage: python client_vs_server.py
"""
import json, collections
from pathlib import Path
import numpy as np, tables

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
M = ROOT / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
OPS = {15169: 'Google', 32934: 'Meta', 13335: 'Cloudflare', 20940: 'Akamai', 396982: 'Google Cloud'}
CID = {15169: 16, 32934: 16, 13335: 40, 20940: 16, 396982: 16}   # hex length of the operator's usual server CID
WINDOWS = {  # (label, days) pairs to compare; each window = 7 consecutive days
    'google_feb': (15169, [f'202501{d}' for d in range(20, 27)], [f'202502{d}' for d in range(20, 27)]),
    'meta_nov': (32934, [f'202410{d:02d}' for d in range(24, 31)], [f'202411{d:02d}' for d in range(7, 14)]),
    'meta_dec': (32934, [f'202411{d}' for d in range(20, 27)], [f'202501{d}' for d in range(10, 17)]),
    'akamai_may': (20940, [f'202504{d}' for d in range(20, 27)], [f'202505{d}' for d in range(18, 25)]),
    'cloudflare_feb': (13335, [f'202501{d}' for d in range(20, 27)], [f'202502{d}' for d in range(20, 27)]),
    'meta_feb': (32934, [f'202501{d}' for d in range(20, 27)], [f'202502{d}' for d in range(20, 27)]),
}
h5 = tables.open_file(M); nodes = {n._v_name: n for n in h5.root.flows._f_iter_nodes()}
def grab(op, days):
    rows = []
    for d in days:
        n = nodes.get('D' + d)
        if n is None: continue
        p = n.read(field='PPI'); asn = n.read(field='DST_ASN')
        k = (asn == op) & (np.char.str_len(n.read(field='QUIC_OCCID')) == 0) & (np.char.str_len(n.read(field='QUIC_SCID')) == CID[op])
        dr, s = p[k, 1], p[k, 2]; recv = dr == -1
        rows.append(dict(cfirst=np.where(dr[:, 0] == 1, s[:, 0], 0), sfirst=np.where(recv.any(1), s[np.arange(len(s)), recv.argmax(1)], 0),
                         srv10=np.where(recv[:, :10], s[:, :10], 0).sum(1), rmin=np.where(recv, s, 9999).min(1)))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
def top(v, k=3): return [[int(a), round(b / len(v), 3)] for a, b in collections.Counter(v.tolist()).most_common(k)]
out = {}
for name, (op, before, after) in WINDOWS.items():
    B, A = grab(op, before), grab(op, after)
    res = {'operator': OPS[op], 'client_first_before': top(B['cfirst'], 4), 'client_first_after': top(A['cfirst'], 4), 'groups': {}}
    for c in sorted(set(x for x, _ in res['client_first_before'][:3]) | set(x for x, _ in res['client_first_after'][:3])):
        mb, ma = B['cfirst'] == c, A['cfirst'] == c
        if mb.sum() < 300 or ma.sum() < 300: continue
        res['groups'][c] = {side: {'n': int(m.sum()), 'server_first': top(X['sfirst'][m], 2), 'rmin': top(X['rmin'][m], 3),
                                   'srv10_median': int(np.median(X['srv10'][m]))} for side, X, m in [('before', B, mb), ('after', A, ma)]}
    out[name] = res
    print('==', name, OPS[op]); print('  client first before', res['client_first_before']); print('  client first after ', res['client_first_after'])
    for c, g in res['groups'].items():
        print(f'  client={c}: before n={g["before"]["n"]} srv10={g["before"]["srv10_median"]} rmin={g["before"]["rmin"]} sfirst={g["before"]["server_first"]}')
        print(f'  {"":10s} after  n={g["after"]["n"]} srv10={g["after"]["srv10_median"]} rmin={g["after"]["rmin"]} sfirst={g["after"]["server_first"]}')
h5.close()
json.dump(out, open(H / 'client_vs_server.json', 'w'), indent=1)
