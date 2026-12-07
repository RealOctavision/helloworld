"""Attach four allowlisted visible QUIC fields by exact source-row ID.
No labels or identifiers enter the returned feature matrix.
"""
from pathlib import Path
import numpy as np,tables,json,time
H=Path(__file__).resolve().parent
FIELDS=['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT']
def extract(r):return np.column_stack([r[f] for f in FIELDS]).astype('<u8')
def known():
    folders=['train','calibration','selection','confirmation','reference'];buffers={};seen={};order={};ids={}
    for k in folders:
        p=H/'data'/k;v=np.load(p/'id.npy');order[k]=np.argsort(v);ids[k]=v[order[k]];seen[k]=np.zeros(len(v),bool)
        buffers[k]=np.lib.format.open_memmap(p/'q.npy',mode='w+',dtype='<u8',shape=(len(v),4))
    # XS calibration is an exact subset of XS; other prepared cohorts are M rows.
    for source,targets in [('XS.h5',['calibration']),('M.h5',['train','selection','confirmation','reference'])]:
        with tables.open_file(H/source) as h:
            for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
                for lo in range(0,node.nrows,262144):
                    r=node.read(lo,min(lo+262144,node.nrows));rid=r['ID'].astype('i8');q=extract(r)
                    for k in targets:
                        sorted_ids=ids[k];pos=np.searchsorted(sorted_ids,rid);ok=(pos<len(sorted_ids))&(sorted_ids[np.minimum(pos,len(sorted_ids)-1)]==rid)
                        ix=order[k][pos[ok]];assert not seen[k][ix].any();buffers[k][ix]=q[ok];seen[k][ix]=True
                if j%60==0:print('VISIBLE_FIELDS',source,j,flush=True)
    for k in folders:
        assert seen[k].all(),k;buffers[k].flush()
    (H/'visible_fields.json').write_text(json.dumps(dict(raw_fields=FIELDS,scope='whole observed flow',excluded='IP, ports, SNI, user agent, CID/token values, TLS extension contents, absolute time and IDs',fitting=False),indent=2)+'\n')
    print('VISIBLE_KNOWN_READY',flush=True)
if __name__=='__main__':known()
