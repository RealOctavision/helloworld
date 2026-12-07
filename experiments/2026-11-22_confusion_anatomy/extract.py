"""Attach raw CESNET-QUICEXT-25-M fields (not model inputs) to selection and test rows by flow ID, for error analysis only.
-> raw_{split}.npz with columns aligned to 2026-11-18_final_headtohead/{split} row order."""
import numpy as np, tables, time, sys
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
M = E.parent / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
COLS = ['QUIC_SNI', 'BYTES', 'TIME_FIRST'] if len(sys.argv) > 1 else ['QUIC_SNI', 'DST_IP_SUBNET', 'DST_ASN', 'DST_COUNTRY', 'TIME_FIRST', 'DURATION', 'QUIC_USER_AGENT', 'QUIC_TLS_EXT_LEN', 'QUIC_TLS_EXT_TYPE',
        'QUIC_VERSION', 'QUIC_ZERO_RTT', 'QUIC_PACKETS', 'PPI_LEN', 'PPI_ROUNDTRIPS', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'APP']
splits = sys.argv[1:] or ['selection', 'test']
ids = {s: np.load(E / '2026-11-18_final_headtohead' / s / 'id.npy') for s in splits}
allid = np.concatenate([ids[s] for s in splits]); off = np.cumsum([0] + [len(ids[s]) for s in splits])
order = np.argsort(allid); sid = allid[order]; assert len(np.unique(sid)) == len(sid)
out = None; seen = np.zeros(len(allid), bool); t = time.time()
with tables.open_file(M) as h:
    nodes = sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name)
    for j, node in enumerate(nodes):
        if out is None:
            out = {c: np.zeros((len(allid),) + node.dtype[c].shape, node.dtype[c].base) for c in COLS}
        for lo in range(0, node.nrows, 200000):
            r = node.read(lo, min(lo + 200000, node.nrows)); rid = r['ID']
            pos = np.minimum(np.searchsorted(sid, rid), len(sid) - 1); keep = sid[pos] == rid
            if not keep.any(): continue
            loc = order[pos[keep]]; seen[loc] = True
            for c in COLS: out[c][loc] = r[c][keep]
        if j % 30 == 0: print(j, node.name, int(seen.sum()), round(time.time() - t), flush=True)
print('matched', seen.mean(), flush=True)
for i, s in enumerate(splits):
    sl = slice(off[i], off[i + 1])
    np.savez(H / f'raw_{s}.npz', matched=seen[sl], **{c: out[c][sl] for c in COLS})
print('done', round(time.time() - t))
