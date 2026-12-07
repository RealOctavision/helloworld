"""An unused part of the development source, excluding every validation packet group."""
from shared import *
from metadata import M,header,hcodes
from restore_fields import tls_profile
from exchange import aligned
from flights import geometry,ledger
import tables

def build():
    dst=P/'cache/spare';dst.mkdir(exist_ok=True)
    if (dst/'ready.json').exists():return
    src=DATA/'selection';x=read(src,'X');y=read(src,'y');allrows=np.arange(len(y))
    key=hashes(x,allrows);dev=read(P/'cache/valid','ix');ok=(key%5>=3)&~np.isin(key,np.unique(key[dev]))
    # Earlier reranker weights used only the complementary mod-5 group.
    available=np.flatnonzero(ok);rng=np.random.default_rng(61793)
    ids=np.unique(np.r_[rng.choice(available,min(260000,len(available)),replace=False),
        *[rng.choice(u,min(2600,len(u)),replace=False) for c in range(53) if len(u:=available[y[available]==c])]])
    raw=read(src,'id')[ids];order=np.argsort(raw);sr=raw[order];n=len(ids);seen=np.zeros(n,bool);stores={}
    for k in ['X','s','extra','id','y']:np.save(dst/(k+'.npy'),read(src,k)[ids])
    np.save(dst/'ix.npy',np.arange(n));np.save(dst/'source_row_index.npy',ids)
    s=read(dst,'s');e=read(dst,'extra');xx=read(dst,'X')
    for lo in range(0,n,4096):
        sl=slice(lo,lo+4096);q=xx[sl];v=np.column_stack([geometry(q,s[sl],e[sl]),ledger(q,s[sl]),aligned(q)])
        save_block(stores,dst,'exchange',lo,np.clip(v,-65000,65000).astype('f2'),n)
    with tables.open_file(M) as m:
        for node in m.root.flows._f_iter_nodes():
            rr=node.read();pos=np.searchsorted(sr,rr['ID']).clip(0,n-1);ok=sr[pos]==rr['ID']
            if not ok.any():continue
            r=rr[ok];rows=order[pos[ok]];assert not seen[rows].any() and np.array_equal(r['APP'],y[ids[rows]])
            q,ev=header(r)
            for k,v in [('header',q),('events',ev),('subtype',hcodes(r['QUIC_SNI'])),('day',(r['TIME_FIRST']//86400).astype('i4')),('tls_type',tls_profile(r['QUIC_TLS_EXT_TYPE']))]:
                if k not in stores:stores[k]=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=v.dtype,shape=(n,*v.shape[1:]))
                stores[k][rows]=v
            seen[rows]=True
    assert seen.all() and not np.intersect1d(key[dev],key[ids]).size
    for v in stores.values():v.flush()
    dump(dst/'cohort_ready.json',dict(rows=n,all_eligible=np.bincount(y[available],minlength=53),
        support=np.bincount(y[ids],minlength=53),criterion='selection source, modulo-5 groups 3/4, excludes all known validation signed-packet groups'))
    print('unused development',n,np.bincount(y[ids],minlength=53).min(),flush=True)

def score(part):
    root=P/'cache'/part;n=len(read(root,'y'));net=ApplicationClassifier();output={}
    a=[read(root,k) for k in ('X','s','extra')]
    start=0
    for name in (['rare_half','rare_early'] if part=='rare_year' else ['rare_early'] if part=='rare_half' else []):
        prev=P/'cache'/name
        if not (prev/'ready.json').exists():continue
        ids=read(prev,'id');start=len(ids);assert np.array_equal(read(root,'id')[:start],ids)
        for k,mat in zip(('X','s','extra'),a):
            other=read(prev,k)
            for lo in range(0,start,16384):
                sl=slice(lo,min(start,lo+16384));assert np.array_equal(mat[sl],other[sl])
        for k in ('z','v','score'):save_block(output,root,k,0,read(prev,k),n)
        break
    for lo in range(start,n,512):
        vals=[z[lo:lo+512].astype('f4') for z in a];z,v,c=net.components(*vals)
        _,b=target_scores(z,v,c,shape_features(*vals),net)
        for k,value in [('z',z),('v',v),('score',b)]:save_block(output,root,k,lo,value.astype('f4'),n)
    for val in output.values():val.flush()
    dump(root/'ready.json',dict(rows=n,reused_verified_rows=start,scored='actual original classifier, no new target fit'))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='spare':build()
        if not (P/'cache'/sys.argv[1]/'ready.json').exists():score(sys.argv[1])
