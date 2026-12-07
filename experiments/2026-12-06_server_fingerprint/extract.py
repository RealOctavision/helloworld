"""Per-flow server/client fingerprint fields for every day of CESNET-QUICEXT-25-M (50M flows), plus DST_ASN for the
XS 360-day evaluation sample (tmp/drift/xs, joined by ID).
Per flow (first 30 packets):
  rmin  smallest server->client packet (almost always an ACK-only packet)   smin  smallest client->server packet
  first size of the first server->client packet (server Initial datagram)   srv10 server bytes within the first 10 packets
  occid client connection-ID length (bytes), scid server connection-ID length (bytes), asn, app, day index
Output: tmp/server_fp/m_*.npy, tmp/server_fp/xs_asn.npy
"""
from pathlib import Path
import numpy as np, tables

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
XSH = ROOT / 'tmp/overnight_1127/XS.h5'
OUT = ROOT / 'tmp/server_fp'; OUT.mkdir(parents=True, exist_ok=True)

cols = {k: [] for k in ['day', 'asn', 'app', 'occid', 'scid', 'rmin', 'smin', 'first', 'srv10']}
with tables.open_file(M) as h5:
    nodes = sorted(h5.root.flows._f_iter_nodes(), key=lambda n: n._v_name)
    for n in nodes:
        p = n.read(field='PPI'); d, s = p[:, 1], p[:, 2]
        recv = d == -1; sent = d == 1
        rmin = np.where(recv, s, 9999).min(1); smin = np.where(sent, s, 9999).min(1)
        first = np.where(recv.any(1), s[np.arange(len(s)), recv.argmax(1)], 0)
        srv10 = np.where(recv[:, :10], s[:, :10], 0).sum(1)
        cols['day'].append(np.full(len(s), int(n._v_name[1:]), 'i4'))
        cols['asn'].append(n.read(field='DST_ASN').astype('u4')); cols['app'].append(n.read(field='APP').astype('i1'))
        cols['occid'].append((np.char.str_len(n.read(field='QUIC_OCCID')) // 2).astype('u1'))
        cols['scid'].append((np.char.str_len(n.read(field='QUIC_SCID')) // 2).astype('u1'))
        cols['rmin'].append(rmin.astype('i2')); cols['smin'].append(smin.astype('i2'))
        cols['first'].append(first.astype('i2')); cols['srv10'].append(srv10.astype('i4'))
        print(n._v_name, len(s), flush=True)
for k, v in cols.items(): np.save(OUT / f'm_{k}.npy', np.concatenate(v))

# XS evaluation sample: DST_ASN by ID
xid = np.load(ROOT / 'tmp/drift/xs/id.npy'); xasn = np.zeros(len(xid), 'u4'); found = np.zeros(len(xid), bool)
order = np.argsort(xid); sid = xid[order]
with tables.open_file(XSH) as h5:
    for n in h5.root.flows._f_iter_nodes():
        ids = n.read(field='ID').astype('i8'); pos = np.searchsorted(sid, ids); pos[pos >= len(sid)] = 0
        hit = sid[pos] == ids
        if hit.any():
            asn = n.read(field='DST_ASN'); xasn[order[pos[hit]]] = asn[hit]; found[order[pos[hit]]] = True
print('xs joined', found.mean())
np.save(OUT / 'xs_asn.npy', xasn)
