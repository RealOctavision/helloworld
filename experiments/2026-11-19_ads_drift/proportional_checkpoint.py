"""Publish a label-independent, calendar-proportional subsample of new training rows."""
from shared import *
import time

def build(nblocks=800):
    src=P/'cache/mined';dst=P/'cache/mine_middle';dst.mkdir(exist_ok=True)
    if (dst/'ready.json').exists():return
    y=read(src,'y');starts=np.arange(0,len(y)-2048,2048);days=read(src,'day')
    month=days[starts+1024].astype('datetime64[D]').astype('datetime64[M]').astype('i4');um,count=np.unique(month,return_counts=True)
    allocations=np.floor(nblocks*count/count.sum()).astype('i4')
    order=np.argsort(allocations-nblocks*count/count.sum());allocations[order[:nblocks-allocations.sum()]]+=1
    rng=np.random.default_rng(293674);lot=rng.random(len(starts))
    while True:
        ok=np.ones(len(starts),bool)
        for k in ('z','v','score'):
            a=read(src,k);ok &= (abs(a[starts,:3]).max(1)>.002)&(abs(a[starts+2047,:3]).max(1)>.002)
        selected=[]
        for mo,want in zip(um,allocations):
            ids=np.flatnonzero(ok&(month==mo))
            if len(ids)<want:break
            selected.extend(ids[np.argsort(lot[ids])[:want]])
        if len(selected)==nblocks:break
        time.sleep(40)
    block=np.sort(starts[selected]);rows=(block[:,None]+np.arange(2048)).ravel()
    for k in ['score','v','z','exchange','y','header','events','tls_type','subtype','day','id']:
        a=read(src,k);out=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=a.dtype,shape=(len(rows),*a.shape[1:]))
        for i in range(0,len(rows),8192):
            v=a[rows[i:i+8192]]
            if k in ('score','v','z'):assert np.all(np.max(abs(v),axis=1)>.001)
            out[i:i+len(v)]=v
        out.flush()
    np.save(dst/'original_row_index.npy',rows)
    cfg=json.loads((src/'cohort_ready.json').read_text());dump(dst/'cohort_ready.json',dict(rows=len(rows),rate=cfg['rate'],blocks_per_month=dict(zip(map(str,um),allocations))))
    dump(dst/'ready.json',dict(rows=len(rows),source='completed training blocks, monthly proportional quotas'));print('middle',len(rows),flush=True)
if __name__=='__main__':build()
