"""New locked same-collection pattern cohort in the unused fourth original fold."""
from shared import *
from chron_data import S
from metadata import header,EXTRA,M
from restore_fields import tls_profile,audit_fields
import tables
import hashlib

def keys(x):
    a=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()
    return np.frombuffer(b''.join(hashlib.blake2b(v.tobytes(),digest_size=16,person=b'overnight53v1').digest() for v in a),dtype='V16')

def fourth(key):return key.view('<u8').reshape(-1,2)[:,0].astype('f8')/2**64>=.9

def canonical(x):
    x=x.astype('i4');x[:,0]=x[:,0].clip(0,65000);x[:,2]=x[:,2].clip(1,1500)
    x*=x[:,1:2]!=0
    return x

def choose():
    d=P/'cache/blind';d.mkdir(exist_ok=True);pieces=d/'days';pieces.mkdir(exist_ok=True)
    if (d/'cohort_ready.json').exists():return
    xs=P.parents[1]/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5';historical=[]
    with tables.open_file(xs) as h:
        for node in h.root.flows._f_iter_nodes():
            xx=canonical(node.col('PPI'));key=keys(xx);historical.append(key[fourth(key)])
    known=np.unique(np.concatenate(historical));rng=np.random.default_rng(202611190725)
    rows=0;source_n=0
    with tables.open_file(M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            take=np.sort(rng.choice(node.nrows,max(1,round(.14*node.nrows)),replace=False))
            # Sequential table read is faster than sparse individual HDF5 records.
            rr=node.read()[take];xx=canonical(rr['PPI']);key=keys(xx)
            ok=fourth(key)&~np.isin(key,known);r=rr[ok];xx=xx[ok];source_n+=node.nrows
            if not len(r):continue
            q,ev=header(r);rows+=len(r)
            data=dict(X=xx,s=np.column_stack([r[k] for k in S]).astype('f4'),
                extra=np.column_stack([r[k] for k in EXTRA]).astype('f4'),y=r['APP'].astype('u1'),id=r['ID'],
                day=(r['TIME_FIRST']//86400).astype('i4'),header=q,events=ev,tls_type=tls_profile(r['QUIC_TLS_EXT_TYPE']),
                **audit_fields(r['QUIC_SNI']))
            np.savez(pieces/(node.name+'.npz'),**data)
    stores={};off=0
    for file in sorted(pieces.glob('*.npz')):
        with np.load(file) as f:
            for k in f:save_block(stores,d,k,off,f[k],rows)
            off+=len(f['id'])
    assert off==rows and len(np.unique(stores['id']))==rows
    for v in stores.values():v.flush()
    np.save(d/'ix.npy',np.arange(rows))
    dump(d/'cohort_ready.json',dict(rows=rows,source_rows=source_n,domain='M hash3; absent all XS signed patterns',
        seed=202611190725,selection_uses_target=False,ids_sha256=hashlib.sha256(stores['id'].tobytes()).hexdigest()))

def score():
    p=P/'cache/blind';n=len(read(p,'id'));model=ApplicationClassifier();out={}
    inputs=[read(p,k) for k in ['X','s','extra']]
    for lo in range(0,n,512):
        x,s,e=[a[lo:lo+512] for a in inputs];x=x.astype('f4')
        z,v,c=model.components(x,s,e);_,b=target_scores(z,v,c,shape_features(x,s,e),model)
        for k,a in [('z',z),('v',v),('score',b)]:save_block(out,p,k,lo,a.astype('f4'),n)
    for a in out.values():a.flush()
    dump(p/'ready.json',dict(rows=n,labels_used=False))

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        choose();score()
