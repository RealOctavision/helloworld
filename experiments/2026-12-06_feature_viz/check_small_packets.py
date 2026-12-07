"""Check: is the 'received small packet 16-31B (Google) vs 32-63B (Meta)' difference a server-side fingerprint?

Source: CESNET-QUICEXT-25-M.h5 (raw, has QUIC metadata). Every 15th day (24 days), all rows of those days.
Field meaning (dataset features.md):
  QUIC_OCCID = client's own connection ID (from first client packet) -> DCID of server->client short-header packets
  QUIC_SCID  = server's connection ID                                -> DCID of client->server short-header packets
  DST_ASN    = network operator of the server (32934 Meta, 15169/396982 Google, 13335 Cloudflare ...)
Per flow (first 30 packets, PPI): smallest received packet size and smallest sent packet size
(the smallest packet in each direction is almost always an ACK-only packet).
Whole-flow received size histogram (PHIST_DST_SIZES) bins 1 (16-31B) and 2 (32-63B) as share of received packets.
Usage: python check_small_packets.py OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, tables

ROOT = Path(__file__).resolve().parents[2]
H5 = ROOT / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
ENUM = json.load(open(ROOT / 'research/2026-09-22_plan_support/data/inspection.json'))['APP_enum']
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

def provider(name):
    if name.startswith(('google-', 'youtube', 'firebase', 'chrome-')): return 'Google'
    if name.startswith(('facebook-', 'instagram', 'whatsapp')): return 'Meta'
    return 'other'
ASN = {32934: 'Meta', 15169: 'Google', 396982: 'Google', 13335: 'Cloudflare'}

cols = {k: [] for k in ['app', 'asn', 'occid', 'scid', 'rmin', 'smin', 'r16', 'r32', 'rtot']}
with tables.open_file(H5) as h5:
    nodes = sorted(h5.root.flows._f_iter_nodes(), key=lambda n: n._v_name)[::15]
    for n in nodes:
        r = n.read(field='PPI'); d, size = r[:, 1], r[:, 2].astype(float)
        rs = np.where(d == -1, size, np.inf).min(1); ss = np.where(d == 1, size, np.inf).min(1)
        h = n.read(field='PHIST_DST_SIZES').astype(float)
        cols['app'].append(n.read(field='APP')); cols['asn'].append(n.read(field='DST_ASN'))
        cols['occid'].append(np.char.str_len(n.read(field='QUIC_OCCID')) // 2)
        cols['scid'].append(np.char.str_len(n.read(field='QUIC_SCID')) // 2)
        cols['rmin'].append(rs); cols['smin'].append(ss)
        cols['r16'].append(h[:, 1]); cols['r32'].append(h[:, 2]); cols['rtot'].append(h.sum(1))
        print(n._v_name, len(rs), flush=True)
C = {k: np.concatenate(v) for k, v in cols.items()}
np.savez_compressed(OUT / 'small_packets_sample.npz', **C)
print('rows', len(C['app']))
