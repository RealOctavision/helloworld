"""Reproduce training rows, reserve novel input groups before fitting new models.

Existing XS calibration remains calibration. M hash1/hash2 groups absent from
the entire XS form new selection/confirmation respectively. This is a stricter
same-corpus novel-pattern cohort, NOT a fresh external corpus or all-M sample.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import tables
HERE=Path(__file__).resolve().parent
FIELDS=['BYTES','BYTES_REV','PACKETS','PACKETS_REV','PHIST_SRC_SIZES','PHIST_DST_SIZES','DURATION','PHIST_SRC_IPT','PHIST_DST_IPT']
def canonical(x):
    x=np.array(x,dtype='<i4',order='C',copy=True);active=x[:,1]!=0
    x[:,0]=np.clip(x[:,0],0,65000);x[:,2]=np.clip(x[:,2],1,1500);x*=active[:,None,:];return x
def group_hash(x):
    a=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()
    return np.frombuffer(b''.join(hashlib.blake2b(v.tobytes(),digest_size=16,person=b'overnight53v1').digest() for v in a),dtype='<u8').reshape(-1,2)
def split(h):return np.searchsorted([.7,.8,.9],h[:,0].astype('f8')/2**64,side='right').astype('u1')
def priority(ids):
    z=ids.astype('u8')+np.uint64(202611150053)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9);z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return (z^(z>>np.uint64(31))).astype('f8')/2**64
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def read(node):
    r=node.read();x=canonical(r['PPI']);cols=[r[f].astype('f4') for f in FIELDS]
    s=np.concatenate([v[:,None] if v.ndim==1 else v for v in cols],1);assert s.shape[1]==37 and np.isfinite(s).all()
    return dict(X=x,s=s,y=r['APP'].astype('i2'),id=r['ID'].astype('i8'),month=np.full(len(r),int(node.name[1:7]),'i4'),day=np.floor(r['TIME_FIRST']/86400).astype('i4'),gh=group_hash(x))
def saveparts(folder,paths,description):
    folder.mkdir(exist_ok=True);n=sum(n for p,n in paths)
    with np.load(paths[0][0]) as first:
        arrays={k:np.lib.format.open_memmap(folder/f'{k}.npy',mode='w+',dtype=v.dtype,shape=(n,*v.shape[1:])) for k,v in first.items()}
    pos=0
    for p,nn in paths:
        with np.load(p) as z:
            for k,a in arrays.items():a[pos:pos+nn]=z[k]
        pos+=nn;p.unlink()
    for a in arrays.values():a.flush()
    dump(folder/'manifest.json',dict(description=description,rows=n,support=np.bincount(arrays['y'],minlength=53).tolist(),months=np.unique(arrays['month']).tolist(),model_scored=False))
    print('COHORT',folder.name,n,'minsupport',np.bincount(arrays['y'],minlength=53).min(),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--local',action='store_true');p.add_argument('--reserve-only',action='store_true');a=p.parse_args()
    out=HERE/'data';out.mkdir(exist_ok=True);assert not (out/'ready.json').exists();start=time.monotonic()
    if a.local:
        root=HERE.parents[1];xs=root/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5';medium=root/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
    else:xs=HERE/'XS.h5';medium=HERE/'M.h5'
    parts=out/'parts';parts.mkdir(exist_ok=True);paths={k:[] for k in ['calibration','reference_selection','selection','confirmation']};hashes=[]
    with tables.open_file(xs) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            d=read(node);hashes.append(d['gh']);sp=split(d['gh'])
            if not a.reserve_only:
                for k,i in [('calibration',1),('reference_selection',2)]:
                    keep=sp==i;f=parts/f'{k}_{j}.npz';np.savez(f,**{k:v[keep] for k,v in d.items()});paths[k].append((f,int(keep.sum())))
            if j%90==0:print('XS',j,round(time.monotonic()-start,1),flush=True)
    existing=np.unique(np.ascontiguousarray(np.concatenate(hashes)).view('V16').ravel());del hashes
    buckets=[None]*53;counts=np.zeros(53,'i8')
    with tables.open_file(medium) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            d=read(node);sp=split(d['gh']);q=np.ascontiguousarray(d['gh']).view('V16').ravel()
            pos=np.searchsorted(existing,q);seen=(pos<len(existing))&(existing[np.minimum(pos,len(existing)-1)]==q)
            for k,i in [('selection',1),('confirmation',2)]:
                keep=(sp==i)&~seen
                if keep.any():
                    f=parts/f'{k}_{j}.npz';np.savez(f,**{k:v[keep] for k,v in d.items()});paths[k].append((f,int(keep.sum())))
            if not a.reserve_only:
                train=np.flatnonzero(sp==0);y=d['y'][train];counts+=np.bincount(y,minlength=53);pr=priority(d['id'])
                for c in np.unique(y):
                    ix=train[y==c];b={k:v[ix] for k,v in d.items()};b['priority']=pr[ix]
                    if buckets[c] is not None:b={k:np.concatenate([buckets[c][k],v]) for k,v in b.items()}
                    if len(b['y'])>100000:
                        ix=np.argpartition(b['priority'],99999)[:100000];b={k:v[ix] for k,v in b.items()}
                    buckets[c]=b
            if j%30==0:print('M',j,{k:sum(n for _,n in paths[k]) for k in ['selection','confirmation']},round(time.monotonic()-start,1),flush=True)
    for k,v in paths.items():
        if v:saveparts(out/k,v,'Existing XS partition' if k in ['calibration','reference_selection'] else f'M hash {1 if k=="selection" else 2} groups absent from all XS; label-blind novel-pattern cohort')
    if not a.reserve_only:
        train=out/'train';train.mkdir(exist_ok=True);full={k:np.concatenate([b[k] for b in buckets]) for k in buckets[0]};order=np.argsort(full['priority'],kind='stable')
        full={k:v[order] for k,v in full.items()}
        for k,v in full.items():
            if k!='priority':np.save(train/f'{k}.npy',v)
        for cap in [30000,100000]:np.save(train/f'cap{cap}.npy',np.sort(np.concatenate([np.flatnonzero(full['y']==c)[:cap] for c in range(53)])))
        dump(train/'manifest.json',dict(rows=len(order),support=np.bincount(full['y'],minlength=53).tolist(),train_population=counts.tolist()))
    parts.rmdir();dump(out/'ready.json',dict(elapsed=time.monotonic()-start,source_hashes={'M':'a7489b9e991a61cb310df05de2c4164cd0ed3a8075794a6416c1c51056d249cf','XS':'6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'},test_not_scored=True,confirmation_rule='hash2; absent entire XS by canonical no-IPT input group; all labels retained'))
    print('PREPARE_DONE',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
