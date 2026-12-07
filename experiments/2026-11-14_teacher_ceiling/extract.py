"""Build a Q1-2025 training pool and the April mixed20 test set with every available field (read-only on the XS file).
Purpose: measure which information sources and which training data raise April performance, using a fast tree model as a probe."""
from pathlib import Path
import numpy as np, tables, json, zlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
SRC=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())['cohorts']['google_included20']; CODES=np.array(cfg['codes'])
ev=np.load(ROOT/'experiments/2026-10-30_midterm_restart/prepared/google_included20/evaluation_202504.npz'); EVID=np.sort(ev['id'])
rng=np.random.default_rng(20261114); CAP_DAY=280
NUM=['PPI_LEN','PPI_ROUNDTRIPS','PPI_DURATION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT','QUIC_MULTIPLEXED','BYTES','BYTES_REV','PACKETS','PACKETS_REV','DURATION','FLOW_ENDREASON_IDLE','FLOW_ENDREASON_ACTIVE','FLOW_ENDREASON_OTHER']
def h(a): return np.array([zlib.crc32(x) for x in a],dtype=np.int64)
def pack(r):
    ppi=r['PPI'].astype(np.float32); ipt,d,s=ppi[:,0],ppi[:,1],ppi[:,2]
    cid=np.column_stack([np.char.str_len(r[k]) for k in ['QUIC_OCCID','QUIC_OSCID','QUIC_SCID','QUIC_RETRY_SCID']]).astype(np.float32)
    X=np.concatenate([ipt,d*s,r['QUIC_PACKETS'].astype(np.float32),np.column_stack([r[k].astype(np.float32) for k in NUM]),cid,
                      np.concatenate([r[k].astype(np.float32) for k in ['PHIST_SRC_SIZES','PHIST_DST_SIZES','PHIST_SRC_IPT','PHIST_DST_IPT']],1),
                      r['QUIC_TLS_EXT_TYPE'].astype(np.float32),r['QUIC_TLS_EXT_LEN'].astype(np.float32)],1)
    CAT=np.column_stack([r['QUIC_VERSION'].astype(np.int64),r['QUIC_CLIENT_VERSION'].astype(np.int64),h(r['QUIC_USER_AGENT']),r['DST_ASN'].astype(np.int64),h(r['DST_IP_SUBNET']),h(r['DST_COUNTRY']),h(r['QUIC_SNI'])])
    y=np.searchsorted(np.sort(CODES),r['APP']); remap=np.argsort(np.argsort(CODES)); inv=np.empty(len(CODES),int); inv[np.argsort(CODES)]=np.arange(len(CODES))
    y=np.array([int(np.flatnonzero(CODES==a)[0]) for a in r['APP']])
    return X,CAT,y,r['ID'],(r['TIME_FIRST']//86400).astype(np.int32)
COLS=[f'ipt{i}' for i in range(30)]+[f'ss{i}' for i in range(30)]+[f'qp{i}' for i in range(30)]+NUM+['len_occid','len_oscid','len_scid','len_retry_scid']+[f'{p}{b}' for p in ['ph_src_size','ph_dst_size','ph_src_ipt','ph_dst_ipt'] for b in range(8)]+[f'tls_type{i}' for i in range(20)]+[f'tls_len{i}' for i in range(20)]
CATS=['quic_version','quic_client_version','user_agent','dst_asn','dst_subnet','dst_country','sni']
out={k:[] for k in ['X','CAT','y','id','day','month']}
with tables.open_file(SRC,'r') as f:
    for nd in sorted(f.root.flows._f_iter_nodes(),key=lambda n:n.name):
        mo=nd.name[1:7]
        if mo not in ('202501','202502','202503','202504'): continue
        app=nd.col('APP'); rid=nd.col('ID')
        if mo=='202504':
            pos=np.searchsorted(EVID,rid); keep=np.flatnonzero((pos<len(EVID))&(EVID[np.minimum(pos,len(EVID)-1)]==rid))
        else:
            keep=[]
            for c in CODES:
                w=np.flatnonzero(app==c)
                keep.append(w if len(w)<=CAP_DAY else rng.choice(w,CAP_DAY,replace=False))
            keep=np.sort(np.concatenate(keep))
        if not len(keep): continue
        X,CAT,y,i,day=pack(nd.read_coordinates(keep))
        for k,v in zip(['X','CAT','y','id','day'],[X,CAT,y,i,day]): out[k].append(v)
        out['month'].append(np.full(len(y),int(mo)))
res={k:np.concatenate(v) for k,v in out.items()}
assert (res['month']==202504).sum()==len(EVID)
np.savez(HERE/'pool.npz',cols=np.array(COLS),cats=np.array(CATS),classes=np.array(cfg['classes']),**res)
print({int(m):int((res['month']==m).sum()) for m in np.unique(res['month'])}, res['X'].shape)
print('train per class',np.bincount(res['y'][res['month']<202504],minlength=20).tolist())
