"""Round-robin over observed SIZE/DIR groups, with class/month-matched random control."""
from core import *

def main():
    td=HERE/'medium';out=HERE/'diversity';out.mkdir(exist_ok=True);assert not (out/'manifest.json').exists()
    y=np.load(td/'y.npy',mmap_mode='r');month=np.load(td/'month.npy',mmap_mode='r');g=np.load(td/'group_hash.npy',mmap_mode='r')
    keys=np.ascontiguousarray(g).view('V16').ravel();rng=np.random.default_rng(2026111503)
    # Medium rows already sorted by a deterministic source-ID random priority.
    # Within each class assign occurrence ranks 0,1,... in each exact-input group.
    records=[]
    for cap in [2000,10000]:
        diversified=[];random=[]
        for c in range(C):
            ix=np.flatnonzero(y==c);_,inv,counts=np.unique(keys[ix],return_inverse=True,return_counts=True)
            group_order=np.argsort(inv,kind='stable');starts=np.cumsum(np.r_[0,counts[:-1]])
            ranks_sorted=np.arange(len(ix))-np.repeat(starts,counts);ranks=np.empty(len(ix),'i8');ranks[group_order]=ranks_sorted
            # Stable tie break reuses the fixed ID priority; no labels beyond TRAIN.
            chosen=ix[np.argsort(ranks,kind='stable')[:cap]];matched=[]
            for mo in np.unique(month[chosen]):
                n=int((month[chosen]==mo).sum());options=ix[month[ix]==mo];matched.extend(rng.choice(options,n,replace=False))
            diversified.append(chosen);random.append(np.array(matched,dtype='i8'))
            records.append(dict(cap=cap,class_index=c,rows=len(chosen),unique_input_groups=len(np.unique(keys[chosen])),random_unique_groups=len(np.unique(keys[matched]))))
        di=np.sort(np.concatenate(diversified));ri=np.sort(np.concatenate(random))
        assert len(np.unique(di))==len(di) and len(np.unique(ri))==len(ri)
        for mo in np.unique(month):
            assert np.array_equal(np.bincount(y[di][month[di]==mo],minlength=C),np.bincount(y[ri][month[ri]==mo],minlength=C))
        np.save(out/f'diverse{cap}_indices.npy',di);np.save(out/f'random{cap}_indices.npy',ri)
    dump(out/'manifest.json',dict(source='medium training cap30000 pool',source_manifest_sha256=sha(td/'manifest.json'),
        method='Round-robin within class across canonical no-IPT input groups; lowest fixed ID priority within each occurrence rank',
        random_control='Uniform without replacement with exactly matching class and month counts',
        label_budget_note='Full candidate pool labels and class/month labels are consulted. Not a cap2000-only annotation budget claim.',
        test_accessed=False,records=records))
    print('DIVERSITY_READY',flush=True)

if __name__=='__main__':main()
