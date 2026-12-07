"""All-month XS, label-blind SIZE/DIR group split. Never curate evaluation labels."""
from pathlib import Path
import hashlib,json,time
import numpy as np
import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
PERSON=b'overnight53v1'

def dump(p,d):
    p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');q.replace(p)

def canonical(x):
    x=np.array(x,dtype='<i4',order='C',copy=True)
    active=x[:,1]!=0
    x[:,0]=np.clip(x[:,0],0,65000);x[:,2]=np.clip(x[:,2],1,1500)
    x*=active[:,None,:]
    return x

def group_hash(x):
    # Signed packet sizes uniquely encode the canonical no-IPT inputs.
    a=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()
    return np.frombuffer(b''.join(hashlib.blake2b(v.tobytes(),digest_size=16,person=PERSON).digest() for v in a),dtype='<u8').reshape(-1,2)

def split_from_hash(h):
    # 70% training, 10% bias-calibration, 10% model selection, 10% final test.
    return np.searchsorted(np.array([.7,.8,.9]),h[:,0].astype('f8')/2**64,side='right').astype('u1')

def row_uniform(ids):
    z=ids.astype('u8')+np.uint64(202611150053)
    z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return (z^(z>>np.uint64(31))).astype('f8')/2**64

def main():
    started=time.monotonic();out=HERE/'data';out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists(),'Preserve completed split.'
    classes=json.loads((ROOT/'side_experiments/2026-11-05_all_services/inventory.json').read_text())['classes']
    with tables.open_file(SOURCE) as h:
        nodes=sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)
        n=int(sum(node.nrows for node in nodes))
        specs={'X':('i4',(n,3,30)),'y':('i2',(n,)),'id':('i8',(n,)),'month':('i4',(n,)),
               'day':('i4',(n,)),'group_hash':('u8',(n,2)),'split':('u1',(n,))}
        arr={k:np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=dt,shape=shape) for k,(dt,shape) in specs.items()}
        offset=0;invalid=0
        for j,node in enumerate(nodes):
            # Reading columns avoids persisting SNI, address or payload fields.
            x=canonical(node.col('PPI'));ids=node.col('ID');y=node.col('APP');times=node.col('TIME_FIRST')
            assert np.isfinite(times).all() and np.isin(y,np.arange(53)).all()
            assert np.isin(x[:,1],[-1,0,1]).all()
            m=int(node.name[1:7]);sl=slice(offset,offset+len(x));gh=group_hash(x)
            values=dict(X=x,y=y,id=ids,month=np.full(len(x),m),day=np.floor(times/86400),group_hash=gh,split=split_from_hash(gh))
            for k,v in values.items():arr[k][sl]=v
            offset+=len(x)
            if j%30==0:print('SCAN',node.name,offset,'sec',round(time.monotonic()-started,1),flush=True)
        assert offset==n
    for a in arr.values():a.flush()
    finalize(arr,started,n)

def finalize(arr,started,n):
    out=HERE/'data'
    classes=json.loads((ROOT/'side_experiments/2026-11-05_all_services/inventory.json').read_text())['classes']
    y,sp,month,ids=arr['y'],arr['split'],arr['month'],arr['id']
    # Equal-class training cap; fixed nested rows reused by every model/arm.
    train=np.flatnonzero(sp==0);priority=row_uniform(ids[train]);order=np.argsort(priority,kind='stable');train=train[order]
    training={}
    for cap in [2000,10000,30000]:
        ix=np.sort(np.concatenate([train[y[train]==c][:cap] for c in range(53)]))
        np.save(out/f'train_cap{cap}.npy',ix);training[str(cap)]=np.bincount(y[ix],minlength=53).tolist()
    counts={}
    for i,name in enumerate(['train','calibration','selection','test']):
        ix=np.flatnonzero(sp==i);np.save(out/f'{name}_indices.npy',ix)
        counts[name]={'rows':len(ix),'support':np.bincount(y[ix],minlength=53).tolist(),
                      'by_month':{str(m):np.bincount(y[ix][month[ix]==m],minlength=53).tolist() for m in np.unique(month)}}
        if i in [1,2]:
            # Natural-frequency row sampling for cheap screens; final candidates use full split.
            probe=ix[row_uniform(ids[ix])<.25];np.save(out/f'{name}_probe.npy',probe)
    # IDs are globally unique, and partition is a deterministic function of no-IPT input hash.
    assert len(np.unique(ids))==n
    assert all(min(counts[k]['support'])>0 for k in counts)
    probe=np.random.default_rng(814).choice(n,4096,replace=False)
    assert np.array_equal(group_hash(arr['X'][probe]),arr['group_hash'][probe])
    assert np.array_equal(split_from_hash(arr['group_hash']),sp)
    dump(out/'manifest.json',dict(source=str(SOURCE),source_bytes=SOURCE.stat().st_size,rows=n,classes=classes,
         months=np.unique(month).tolist(),counts=counts,train_caps=training,
         split='blake2b-128(person=overnight53v1, little-endian int16 signed sizes), first64 bits thresholds .7/.8/.9',
         input='first30 only, IPT milliseconds clipped0..65000, DIR -1/0/1, SIZE1..1500, padding zero',
         input_fields=['PPI'],labels='APP',for_reporting_only=['ID','month','day'],evaluation_curation='none; all conflicting and duplicate rows retained',
         training_curation='no label-conflict removal; nested capped uniform row selection per class',
         leakage_limit='Exact canonical SIZE/DIR duplicates grouped. Different but related sessions/captures may remain across partitions. Mixed-month interpolation, not unseen-site or future-month generalization.',
         prior_exposure='This corpus and many old test outcomes were inspected historically. This new split has no task-fitted checkpoint reuse; it is not a new external dataset.',
         verified={'unique_ids':True,'hash_recomputed_rows':4096,'deterministic_group_assignment':True},elapsed_seconds=time.monotonic()-started))
    print('READY',n,{k:v['rows'] for k,v in counts.items()},'train_caps', {k:sum(v) for k,v in training.items()},flush=True)

if __name__=='__main__':
    import sys
    if '--finalize' in sys.argv:
        arr={k:np.load(HERE/'data'/f'{k}.npy',mmap_mode='r') for k in ['X','y','id','month','day','group_hash','split']}
        finalize(arr,time.monotonic(),len(arr['y']))
    else:main()
