"""Attach QUIC_PACKETS / QUIC_ZERO_RTT to the mixed20 April evaluation flows and the January training flows (read-only)."""
from pathlib import Path
import numpy as np, tables, json
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
SRC=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
P=ROOT/'experiments/2026-10-30_midterm_restart/prepared/google_included20'
def grab(ids,month,X=None):
    order=np.argsort(ids); sids=ids[order]; QP=np.zeros((len(ids),30),np.int16); ZR=np.zeros(len(ids),np.int32); seen=np.zeros(len(ids),bool)
    with tables.open_file(SRC,'r') as h:
        for nd in sorted((n for n in h.root.flows._f_iter_nodes() if n.name.startswith('D'+month)),key=lambda n:n.name):
            rid=nd.col('ID'); pos=np.searchsorted(sids,rid); ok=np.minimum(pos,len(sids)-1); hit=(pos<len(sids))&(sids[ok]==rid)
            if not hit.any(): continue
            w=np.flatnonzero(hit); ii=order[pos[w]]; rec=nd.read_coordinates(w,field='QUIC_PACKETS'); QP[ii]=rec; ZR[ii]=nd.read_coordinates(w,field='QUIC_ZERO_RTT'); seen[ii]=True
    assert seen.all(); return QP,ZR
e=np.load(P/'evaluation_202504.npz'); QP,ZR=grab(e['id'],'202504')
out=dict(eval_id=e['id'],eval_y=e['y'],eval_qp=QP,eval_zr=ZR,eval_len=e['length'],eval_dir=e['X'][:,1,:].astype(np.int8),eval_size=e['X'][:,2,:].astype(np.int16))
for s in range(201,206):
    t=np.load(P/f'main_seed{s}.npz'); m=t['rank']<200; q,zr=grab(t['id'][m],'202501'); out[f'tr{s}_y']=t['y'][m]; out[f'tr{s}_qp']=q; out[f'tr{s}_zr']=zr
np.savez_compressed(HERE/'types.npz',**out); print('ok',len(e['id']))
