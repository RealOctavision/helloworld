"""Client first-datagram size per flow for every day of CESNET-QUICEXT-25-M, row-aligned with tmp/server_fp/m_*.npy
(same node order as extract.py). 0 if the first packet is not client->server.
Output: tmp/server_fp/m_cfirst.npy
"""
from pathlib import Path
import numpy as np, tables

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
OUT = ROOT / 'tmp/server_fp'
out = []
with tables.open_file(M) as h5:
    for n in sorted(h5.root.flows._f_iter_nodes(), key=lambda n: n._v_name):
        p = n.read(field='PPI'); out.append(np.where(p[:, 1, 0] == 1, p[:, 2, 0], 0).astype('i2'))
c = np.concatenate(out); assert len(c) == len(np.load(OUT / 'm_day.npy', mmap_mode='r'))
np.save(OUT / 'm_cfirst.npy', c); print('ok', len(c))
