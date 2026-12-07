"""Publish a complete, calendar-stratified training subset while the large score pass runs."""
from shared import *
import time

def make(tag,per_month):
    src=P/'cache/mined';dst=P/'cache'/tag;dst.mkdir(exist_ok=True)
    if (dst/'ready.json').exists():return
    days=read(src,'day');months=days.astype('datetime64[D]').astype('datetime64[M]').astype('i8')
    expected=np.unique(months,return_counts=True)
    # The raw UTC conversion includes a few rows in the preceding calendar month.
    allowed=expected[0][expected[1]>10000]
    assert len(allowed)==12
    score=[read(src,k) for k in ['score','z','v']]
    block=2048;n=len(days);blocks=np.arange(0,n,block)
    rng=np.random.default_rng(43657);u=rng.random(len(blocks))
    choice=None
    while choice is None:
        # The scorer writes in a seeded random block order. Check both ends and
        # scan every selected row before publishing. Class labels cannot affect readiness.
        last=np.minimum(blocks+block-1,n-1)
        ok=np.ones(len(blocks),bool)
        for f in score:ok &= np.all(abs(f[blocks,:2])>.00001,axis=1)&np.all(abs(f[last,:2])>.00001,axis=1)
        selected=[]
        for mo in allowed:
            pool=np.flatnonzero(ok&(months[blocks]==mo)&(months[last]==mo))
            if len(pool)<per_month:break
            selected.append(pool[np.argsort(u[pool],kind='stable')[:per_month]])
        if len(selected)==12:choice=np.sort(np.concatenate(selected))
        else:time.sleep(45)
    idx=np.concatenate([np.arange(blocks[i],min(n,blocks[i]+block)) for i in choice]);total=len(idx)
    for k in ['score','v','z','exchange','y','header','events','tls_type','subtype','day','id']:
        a=read(src,k);out=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype=a.dtype,shape=(total,*a.shape[1:]))
        for j in range(0,total,8192):
            rows=idx[j:j+8192];vals=a[rows]
            if k in ('score','v','z'):assert np.all(abs(vals).max(1)>.001)
            out[j:j+len(rows)]=vals
        out.flush()
    np.save(dst/'original_row_index.npy',idx)
    cfg=json.loads((src/'cohort_ready.json').read_text())
    # Equal monthly quotas alter the calendar weighting; preserve the original
    # within-month class-sampling rate and disclose this design in the model lock.
    dump(dst/'cohort_ready.json',dict(rate=cfg['rate'],rows=total,blocks_per_month=per_month,months=allowed))
    dump(dst/'ready.json',dict(rows=total,chronological_span_months=12))
    print(tag,total,flush=True)

if __name__=='__main__':make(sys.argv[1],int(sys.argv[2]))
