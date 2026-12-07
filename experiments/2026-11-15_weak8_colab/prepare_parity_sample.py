"""Recover visible inputs for fixed Colab predictions from local public M rows."""
from pathlib import Path
import numpy as np,tables,json,time
from prepare import canonical,FIELDS
H=Path(__file__).resolve().parent;root=H.parents[1];d=H/'data/confirmation';n=4096
x=np.array(np.load(d/'X.npy',mmap_mode='r')[:n]);s=np.array(np.load(d/'s.npy',mmap_mode='r')[:n]);ids=np.array(np.load(d/'id.npy',mmap_mode='r')[:n]);y=np.load(d/'y.npy',mmap_mode='r')[:n]
order=np.argsort(ids);wanted=ids[order];seen=np.zeros(n,bool);q=np.zeros((n,4),'u8');e=np.zeros((n,30),'u1');start=time.monotonic()
with tables.open_file(root/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5') as h:
    for node in sorted(h.root.flows._f_iter_nodes(),key=lambda node:node.name):
        for lo in range(0,node.nrows,262144):
            r=node.read(lo,min(lo+262144,node.nrows));pos=np.searchsorted(wanted,r['ID']);ok=(pos<n)&(wanted[np.minimum(pos,n-1)]==r['ID']);rr=r[ok];ix=order[pos[ok]]
            if len(ix):
                assert not seen[ix].any();assert np.array_equal(canonical(rr['PPI']),x[ix]);assert np.array_equal(rr['APP'],y[ix])
                cols=[rr[f].astype('f4') for f in FIELDS];ss=np.concatenate([v[:,None] if v.ndim==1 else v for v in cols],1);assert np.array_equal(ss,s[ix])
                q[ix]=np.column_stack([rr[f] for f in ['QUIC_CLIENT_VERSION','QUIC_VERSION','QUIC_TOKEN_LENGTH','QUIC_ZERO_RTT']]);e[ix]=rr['QUIC_PACKETS'];seen[ix]=True
            if seen.all():break
        if seen.all():break
assert seen.all();np.savez_compressed(H/'confirmation_input_sample.npz',X=x,s=s,q=q,e=e,id=ids)
(H/'parity_sample_provenance.json').write_text(json.dumps(dict(cohort='confirmation',rows=n,source='local public M',exact_ID_label_PPI_flowstats_match=True,source_sha256='a7489b9e991a61cb310df05de2c4164cd0ed3a8075794a6416c1c51056d249cf',fitting=False,elapsed=time.monotonic()-start),indent=2)+'\n')
print('PARITY_SAMPLE_READY',n,round(time.monotonic()-start,2),flush=True)
