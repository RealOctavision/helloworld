"""Create a separate natural streaming cohort for a chronological, label-free history test."""
from history_rows import D,codes,M,S,read,folder,P,canonical,keys,setup,threadpool_limits,dump
from server_history import signature as shape
from strong500_runtime import observed,fixed_raw,ft,original_support
import numpy as np
import tables,sys
NOW=D/'forward';NOW.mkdir(exist_ok=True)
MONTHS=['202412','202501','202502','202503','202504','202505']
SEEDS=['results','results_s9512','results_s9513']
def reserve():
    old=[original_support()]
    for name in ('test','blind','valid','fresh'):
        if name=='fresh':x=read(D,'fresh_X')
        else:x=read(folder(name),'X')
        for lo in range(0,len(x),32768):old.append(keys(canonical(x[lo:lo+32768])))
    known=np.unique(np.concatenate(old));rng=np.random.default_rng(72113191);stores={m:[] for m in MONTHS}
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda v:v.name):
            mo=node.name[1:7]
            if mo not in stores:continue
            rr=node.read();ii=np.sort(rng.choice(len(rr),min(7800,len(rr)),replace=False));r=rr[ii]
            x=canonical(r['PPI']);k=keys(x);g=k.view('<u8').reshape(-1,2)[:,0]%10
            pool=g>=4
            v=(g==MONTHS.index(mo)-2) if mo>='202502' else np.zeros(len(k),bool)
            p=np.searchsorted(known,k).clip(0,len(known)-1);v &= known[p]!=k
            keep=pool|v;r=r[keep];x=x[keep]
            stores[mo].append(dict(x=x.astype('i4'),s=np.column_stack([r[n] for n in S]).astype('f4'),host=codes(r['DST_IP']),group=codes(r['DST_IP_SUBNET']),shape=shape(x),start=r['TIME_FIRST'],end=r['TIME_LAST'],pool=pool[keep],y=np.where(pool[keep],255,r['APP']).astype('u1')))
    for mo,blocks in stores.items():
        for k in blocks[0]:np.save(NOW/(mo+'_'+k+'.npy'),np.concatenate([b[k] for b in blocks]))
    dump(NOW/'cohort.json',dict(seed=72113191,history_shapes='hash modulo 10 >=4; no history labels stored',evaluated_shapes='Feb 0, Mar 1, Apr 2, May 3; excluded original teacher, previously tested packets and annual cohort',excluded=len(known)))
def generate(seed):
    model=ft.network(seed);tree,bias=fixed_raw(seed)
    for mo in MONTHS:
        x=read(NOW,mo+'_x');s=read(NOW,mo+'_s');path=NOW/(seed+'_'+mo+'.npz')
        if path.exists():continue
        bank=read(NOW,mo+'_pool');p=[];ids=[];scores=[]
        for lo in range(0,len(x),4096):
            sl=slice(lo,lo+4096);q=observed(model,tree,bias,x[sl],s[sl])['z'];p.append(q.argmax(1).astype('u1'))
            z=q[~bank[sl]];c=np.argsort(-z,axis=1,kind='stable')[:,:4];ids.append(c.astype('u1'));v=np.take_along_axis(z,c,1);scores.append(v-v[:,:1])
        np.savez(path,pred=np.concatenate(p),top=np.concatenate(ids),scores=np.concatenate(scores))
        print('past-only raw model',seed,mo,len(x),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='reserve':reserve()
        else:generate(sys.argv[1])
