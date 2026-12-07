"""Gather additional *training* patterns from the published M dataset, without test labels.

Exclude every directional-size pattern that the primary baseline trained on.
Rows must be in the official training fold. The development, confirmation,
established test and new blind folds are therefore all excluded by construction.
"""
from reserve import canonical,keys
from shared import *
from chron_data import S
from metadata import header,hcodes,M,EXTRA
from restore_fields import tls_profile
import tables

def build():
    dest=P/'cache/mined';pieces=dest/'days';pieces.mkdir(exist_ok=True,parents=True)
    if (dest/'cohort_ready.json').exists():return
    raw=read(DATA/'train','X');seen=[]
    for j in range(0,len(raw),32768):seen.append(keys(raw[j:j+32768]))
    known=np.unique(np.concatenate(seen));rng=np.random.default_rng(8427196)
    # Ubiquitous classes need a broad natural sample. Extra rare services are
    # recorded separately so the fitter can restore natural sampling weights.
    typical=np.bincount(read(P/'cache/train','y'),minlength=53)
    keep_rate=np.clip(np.maximum(.12,22000/np.maximum(1,typical)),.12,.65)
    total=0;per=np.zeros(53,'i8')
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            rr=node.read();rate=keep_rate[rr['APP']]
            take=rng.random(len(rr))<rate;r=rr[take];xx=canonical(r['PPI']);key=keys(xx)
            k=key.view('<u8').reshape(-1,2)[:,0].astype('f8')/2**64
            position=np.minimum(np.searchsorted(known,key),len(known)-1)
            allowed=(k<.7)&(known[position]!=key);r=r[allowed];xx=xx[allowed]
            if not len(r):continue
            hq,ev=header(r);y=r['APP'].astype('u1');per+=np.bincount(y,minlength=53)
            data=dict(X=xx,s=np.column_stack([r[n] for n in S]).astype('f4'),
                  extra=np.column_stack([r[n] for n in EXTRA]).astype('f4'),id=r['ID'],y=y,
                  header=hq,events=ev,tls_type=tls_profile(r['QUIC_TLS_EXT_TYPE']),subtype=hcodes(r['QUIC_SNI']),
                  day=(r['TIME_FIRST']//86400).astype('i4'))
            np.savez(pieces/(node.name+'.npz'),**data);total+=len(r)
    store={};offset=0
    for file in sorted(pieces.glob('*.npz')):
        with np.load(file) as data:
            for k in data:save_block(store,dest,k,offset,data[k],total)
            offset+=len(data['id'])
    assert offset==total
    for a in store.values():a.flush()
    np.save(dest/'ix.npy',np.arange(total))
    dump(dest/'cohort_ready.json',dict(rows=total,original_training_unique=len(known),rate=keep_rate,support=per))
    print('new training rows',total,flush=True)

@torch.inference_mode()
def stage():
    build();path=P/'cache/mined';inputs=[read(path,k) for k in ('X','s','extra')]
    model=ApplicationClassifier();total=len(inputs[0]);stores={}
    for lo in range(0,total,512):
        x,s,e=[a[lo:lo+512] for a in inputs];x=x.astype('f4')
        z,v,n=model.components(x,s,e);_,b=target_scores(z,v,n,shape_features(x,s,e),model)
        for k,a in [('z',z),('v',v),('score',b)]:save_block(stores,path,k,lo,a.astype('f4'),total)
        if lo%262144==0:print('scored additional training',lo,total,flush=True)
    for a in stores.values():a.flush()
    dump(path/'ready.json',dict(rows=total))

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):stage()
