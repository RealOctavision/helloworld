"""Attach observable fields that the current model does NOT use (server side, client fingerprint, QUIC header) to train and
selection rows, by flow ID from CESNET-QUICEXT-25-M. Strings (subnet, country, user agent) are stored only as integer codes;
connection IDs only as lengths; TLS extensions only as presence bits of a public allowlist (no SNI, no lengths, no padding/GREASE/ECH).
-> fields_{train,selection}.npz aligned with 2026-11-18_final_headtohead/{split} row order."""
import numpy as np, tables, time
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
M = E.parent / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
ALLOW = np.array([5, 10, 11, 13, 16, 18, 23, 27, 28, 34, 35, 41, 42, 43, 44, 45, 49, 50, 51, 57, 17513], 'i4')
NUM = ['DST_ASN', 'DST_PORT', 'QUIC_VERSION', 'QUIC_CLIENT_VERSION', 'QUIC_TOKEN_LENGTH', 'QUIC_MULTIPLEXED', 'QUIC_ZERO_RTT']
STR = ['DST_IP_SUBNET', 'DST_COUNTRY', 'QUIC_USER_AGENT']; CID = ['QUIC_OCCID', 'QUIC_OSCID', 'QUIC_SCID']
splits = ['train', 'selection']
ids = {s: np.load(E / '2026-11-18_final_headtohead' / s / 'id.npy') for s in splits}
allid = np.concatenate([ids[s] for s in splits]); off = np.cumsum([0] + [len(ids[s]) for s in splits])
order = np.argsort(allid); sid = allid[order]; n = len(allid)
num = np.zeros((n, len(NUM)), 'i8'); cid = np.zeros((n, 3), 'i1'); tls = np.zeros((n, len(ALLOW) + 1), 'i1'); qp = np.zeros((n, 30), 'i2')
strs = {c: np.zeros(n, 'S75') for c in STR}; seen = np.zeros(n, bool); t = time.time()
with tables.open_file(M) as h:
    for j, node in enumerate(sorted(h.root.flows._f_iter_nodes(), key=lambda q: q.name)):
        for lo in range(0, node.nrows, 500000):
            r = node.read(lo, min(lo + 500000, node.nrows)); rid = r['ID'].astype('i8')
            pos = np.minimum(np.searchsorted(sid, rid), n - 1); keep = sid[pos] == rid
            if not keep.any(): continue
            loc = order[pos[keep]]; rr = r[keep]; seen[loc] = True
            num[loc] = np.column_stack([rr[c].astype('i8') for c in NUM])
            for k, c in enumerate(CID): cid[loc, k] = np.char.str_len(rr[c]).astype('i1')
            e = rr['QUIC_TLS_EXT_TYPE']; m = e[:, :, None] == ALLOW[None, None]
            tls[loc, :-1] = m.any(1); tls[loc, -1] = m.any(2).sum(1)
            qp[loc] = rr['QUIC_PACKETS']
            for c in STR: strs[c][loc] = rr[c]
        if j % 60 == 0: print(j, node.name, int(seen.sum()), round(time.time() - t), flush=True)
codes = {c: np.unique(strs[c], return_inverse=True)[1].astype('i4') for c in STR}
for i, s in enumerate(splits):
    sl = slice(off[i], off[i + 1])
    np.savez(H / f'fields_{s}.npz', matched=seen[sl], num=num[sl], cid=cid[sl], tls=tls[sl], qpk=qp[sl], **{c: codes[c][sl] for c in STR})
    print(s, 'matched', round(seen[sl].mean(), 4))
print('done', round(time.time() - t))
