"""Reuse gold-labelled historical flows for services exhausted by deduplication."""
from shared import *
from metadata import M,header,hcodes
from restore_fields import tls_profile
from exchange import aligned
from flights import geometry,ledger
import tables

def build():
    dst=P/'cache/old_archive';dst.mkdir(exist_ok=True)
    if (dst/'ready.json').exists():return
    src=DATA/'base';y=read(src,'y');rng=np.random.default_rng(81222)
    idx=np.sort(np.concatenate([rng.choice(ids,min(5200,len(ids)),replace=False) for c in range(53) if len(ids:=np.flatnonzero(y==c))]))
    ids=read(src,'id')[idx];n=len(idx);order=np.argsort(ids);sid=ids[order];seen=np.zeros(n,bool);stores={}
    mats=[read(src,k) for k in ['X','s','extra']]
    for lo in range(0,n,4096):
        at=idx[lo:lo+4096];x,s,e=[a[at] for a in mats]
        f=np.column_stack([geometry(x,s,e),ledger(x,s),aligned(x)])
        for k,a in [('X',x),('s',s),('extra',e),('exchange',np.clip(f,-65000,65000).astype('f2'))]:save_block(stores,dst,k,lo,a,n)
    for k,a in [('id',ids),('ix',np.arange(n)),('original_base_index',idx),('y',y[idx])]:np.save(dst/(k+'.npy'),a)
    with tables.open_file(M) as srcfile:
        for node in sorted(srcfile.root.flows._f_iter_nodes(),key=lambda q:q.name):
            rr=node.read();raw=rr['ID'];pos=np.searchsorted(sid,raw).clip(0,n-1);match=sid[pos]==raw
            if not match.any():continue
            r=rr[match];rows=order[pos[match]];assert not seen[rows].any() and np.array_equal(r['APP'],y[idx[rows]])
            q,events=header(r)
            for k,a in [('header',q),('events',events),('day',(r['TIME_FIRST']//86400).astype('i4')),('subtype',hcodes(r['QUIC_SNI'])),('tls_type',tls_profile(r['QUIC_TLS_EXT_TYPE']))]:
                if k not in stores:stores[k]=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=a.dtype,shape=(n,*a.shape[1:]))
                stores[k][rows]=a
            seen[rows]=True
    assert seen.all()
    for v in stores.values():v.flush()
    dump(dst/'ready.json',dict(rows=n,classes=int(np.unique(y[idx]).size),source='original gold-only teacher-training archive, not new independent rows',support=np.bincount(y[idx],minlength=53)))
    print('archive',n,flush=True)
if __name__=='__main__':build()
