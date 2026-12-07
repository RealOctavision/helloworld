"""Additional M-source TRAIN only under the identical no-IPT hash partition."""
from prepare import *
import argparse
SOURCE_M=ROOT/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
CAP=30000

def main():
    p=argparse.ArgumentParser();p.add_argument('--cap',type=int,default=CAP);p.add_argument('--output',default='medium');a=p.parse_args()
    t=time.monotonic();out=HERE/a.output;out.mkdir(exist_ok=True)
    assert not (out/'manifest.json').exists()
    buckets=[None]*53;counts=np.zeros(53,'i8');monthly={};seen=0;valid=0
    with tables.open_file(SOURCE_M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            x=canonical(node.col('PPI'));gh=group_hash(x);sp=split_from_hash(gh)
            keep=np.flatnonzero(sp==0);seen+=len(x);x=x[keep];gh=gh[keep]
            y=node.col('APP')[keep];ids=node.col('ID')[keep].astype('i8');valid+=len(y)
            month=int(node.name[1:7]);co=np.bincount(y,minlength=53);counts+=co
            monthly.setdefault(str(month),np.zeros(53,'i8'));monthly[str(month)]+=co
            priority=row_uniform(ids)
            for c in np.unique(y):
                ix=np.flatnonzero(y==c)
                d=dict(X=x[ix],y=y[ix].astype('i2'),id=ids[ix],month=np.full(len(ix),month,'i4'),group_hash=gh[ix],priority=priority[ix])
                if buckets[c] is not None:d={k:np.concatenate([buckets[c][k],v]) for k,v in d.items()}
                if len(d['y'])>a.cap:
                    k=np.argpartition(d['priority'],a.cap-1)[:a.cap];d={name:v[k] for name,v in d.items()}
                buckets[c]=d
            if j%30==0:print('M_SCAN',node.name,seen,'train',valid,'sec',round(time.monotonic()-t,1),flush=True)
    full={k:np.concatenate([b[k] for b in buckets]) for k in buckets[0]}
    order=np.argsort(full['priority'],kind='stable');full={k:v[order] for k,v in full.items()}
    assert len(np.unique(full['id']))==len(full['y'])
    assert (split_from_hash(full['group_hash'])==0).all()
    for k,v in full.items():
        if k!='priority':np.save(out/f'{k}.npy',v)
    np.save(out/'split.npy',np.zeros(len(full['y']),'u1'))
    cap_support={}
    for cap in sorted(set([c for c in [2000,10000,30000,60000,100000] if c<=a.cap]+[a.cap])):
        ix=np.sort(np.concatenate([np.flatnonzero(full['y']==c)[:cap] for c in range(53)]))
        np.save(out/f'train_cap{cap}.npy',ix);cap_support[str(cap)]=np.bincount(full['y'][ix],minlength=53).tolist()
    dump(out/'manifest.json',dict(source=str(SOURCE_M),source_bytes=SOURCE_M.stat().st_size,source_rows=seen,
        rows=len(full['y']),train_population_rows=valid,train_support=counts.tolist(),train_month_support={k:v.tolist() for k,v in monthly.items()},
        selected_support=np.bincount(full['y'],minlength=53).tolist(),caps=cap_support,
        partition='Same label-blind no-IPT hash as XS; only train0 eligible; all other hash partitions excluded',
        evaluation='Unchanged XS calibration/selection/test. M evaluation labels not used for fitting or selection.',
        sampling=f'Lowest fixed source-ID random priority per class, cap{a.cap}. M-only training population, not merged with XS.',
        elapsed_seconds=time.monotonic()-t))
    print('M_READY',len(full['y']),'min_class',min(cap_support[str(a.cap)]),'seconds',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
