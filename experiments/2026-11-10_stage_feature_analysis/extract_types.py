"""Extract QUIC_PACKETS (per-datagram long-header type flags, ipfixprobe) for the sampled flows.
Read-only on the original XS HDF5. Verifies that the PPI read here equals the audited cache PPI."""
from pathlib import Path
import json, numpy as np, tables
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
SRC=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
AUD=ROOT/'experiments/2026-10-28_data_audit'
z=np.load(HERE/'stage_features_sample.npz')
ppi_cache=np.load(AUD/'ppi.npy',mmap_mode='r')
out={}
with tables.open_file(SRC,'r') as h:
    nodes={n.name:n for n in h.root.flows._f_iter_nodes()}
    for split,month in [('tr','202501'),('te','202504')]:
        ids=z['ids_'+split]; rows=z['rows_'+split]
        order=np.argsort(ids); sids=ids[order]
        QP=np.zeros((len(ids),30),np.int16); ZR=np.zeros(len(ids),np.int32); V=np.zeros(len(ids),np.int64); CV=np.zeros(len(ids),np.int64)
        seen=np.zeros(len(ids),bool)
        for name in sorted(k for k in nodes if k.startswith('D'+month)):
            nd=nodes[name]; rid=nd.col('ID')
            pos=np.searchsorted(sids,rid); okp=np.minimum(pos,len(sids)-1); hit=(pos<len(sids))&(sids[okp]==rid)
            if not hit.any(): continue
            w=np.flatnonzero(hit); ii=order[pos[w]]
            rec=nd.read_coordinates(w)
            assert np.array_equal(rec['PPI'],np.asarray(ppi_cache[rows[ii]]).transpose(0,2,1))
            QP[ii]=rec['QUIC_PACKETS']; ZR[ii]=rec['QUIC_ZERO_RTT']; V[ii]=rec['QUIC_VERSION']; CV[ii]=rec['QUIC_CLIENT_VERSION']; seen[ii]=True
        assert seen.all(), (split, int((~seen).sum()))
        out[split]=dict(QP=QP,ZR=ZR,V=V,CV=CV)
        print(split, month, len(ids), 'flows matched; PPI identical to cache')
np.savez_compressed(HERE/'quic_types_sample.npz',**{f'{k}_{s}':v for s,d in out.items() for k,v in d.items()})
