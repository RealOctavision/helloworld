"""Reserve a second unseen shape panel for service-pair-specific context decisions."""
from history_rows import *
from shared import save_block
def main(part='fresh2'):
    if part not in ('fresh2','fresh3','fresh4'):raise ValueError(part)
    seed={'fresh2':6848314,'fresh3':16724233,'fresh4':69723111}[part]
    cases=[]
    def exclude(x):
        for i in range(0,len(x),32768):
            k=keys(canonical(x[i:i+32768]));cases.append(k[fourth(k)])
    with tables.open_file(P.parents[1]/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5') as h:
        for nd in h.root.flows._f_iter_nodes():exclude(nd.col('PPI'))
    for x in [read(folder('test'),'X'),read(P/'cache/blind','X'),read(D,'fresh_X')]:exclude(x)
    if part in ('fresh3','fresh4'):exclude(read(D,'fresh2_X'))
    if part=='fresh4':exclude(read(D,'fresh3_X'))
    known=np.unique(np.concatenate(cases));rng=np.random.default_rng(seed);chunks=[];dest=D/(part+'_days');dest.mkdir(exist_ok=True)
    with tables.open_file(M) as h:
        for nd in sorted(h.root.flows._f_iter_nodes(),key=lambda v:v.name):
            r=nd.read();r=r[np.sort(rng.choice(len(r),min({'fresh2':7000,'fresh3':6500,'fresh4':6500}[part],len(r)),replace=False))];x=canonical(r['PPI']);k=keys(x);ix=np.searchsorted(known,k).clip(0,len(known)-1);ok=fourth(k)&(known[ix]!=k)
            r=r[ok];x=x[ok];q,ev=header(r);q[:,4]=0
            fields=dict(**stackmeta(None,r),host=codes(r['DST_IP']),id=r['ID'],X=x,s=np.column_stack([r[n] for n in S]).astype('f4'),extra=np.column_stack([r[n] for n in EXTRA]).astype('f4'),header=q,events=ev,tls_type=tls_profile(r['QUIC_TLS_EXT_TYPE']),y=r['APP'].astype('u1'))
            fn=dest/(nd.name+'.npz');np.savez(fn,**fields);chunks.append((fn,len(r)))
    total=sum(n for _,n in chunks);store={};offset=0
    for f,n in chunks:
        with np.load(f) as z:
            for k in z:save_block(store,D,part+'_'+k,offset,z[k],total)
        offset+=n
    assert offset==total and len(np.unique(store[part+'_id']))==total
    for v in store.values():v.flush()
    dump(D/(part+'_ready.json'),dict(rows=total,seed=seed,excluded_patterns=len(known),uses_labels_for_sampling=False))
if __name__=='__main__':main(*sys.argv[1:])
