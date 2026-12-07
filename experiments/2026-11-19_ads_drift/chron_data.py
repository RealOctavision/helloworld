"""Date-ordered experiment rows, no mixed-year pretrained classifier in this track."""
from shared import *
from metadata import M,EXTRA,header,hcodes
from motifs import pattern
import tables,datetime
S=['BYTES','BYTES_REV','PACKETS','PACKETS_REV','PHIST_SRC_SIZES','PHIST_DST_SIZES','DURATION','PHIST_SRC_IPT','PHIST_DST_IPT']
DIR=P/'chron'
def run():
    DIR.mkdir(exist_ok=True);rng=np.random.default_rng(481933)
    if (DIR/"ready.json").exists():return
    rows={}
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda a:a.name):
            day=node.name[1:];mo=day[:6]
            # Sampling by position is independent of class. Additional training-only
            # rare examples are marked and never used for population metrics.
            rr=node.read();n=len(rr);natural=np.sort(rng.choice(n,min(n,9000),replace=False))
            y=rr['APP'].astype('i2');inds=[natural]
            if mo<='202411':
                for c in np.unique(y):
                    u=np.flatnonzero(y==c);inds.append(rng.choice(u,min(42,len(u)),replace=False))
            ix=np.unique(np.concatenate(inds));r=rr[ix];del rr
            x=r['PPI'].astype('i4');act=x[:,1]!=0;x[:,0]=x[:,0].clip(0,65000);x[:,2]=x[:,2].clip(1,1500);x*=act[:,None,:]
            q,ev=header(r);s=np.column_stack([r[k] for k in S]).astype('f4')
            e=np.column_stack([r[k] for k in EXTRA]).astype('f4')
            dt=datetime.date(int(day[:4]),int(day[4:6]),int(day[6:]))
            rec=dict(x=x.astype('u2'),s=s,e=e,q=q,ev=ev.astype('i2'),y=r['APP'].astype('u1'),key=pattern(x),
                     natural=np.isin(ix,natural),day=np.full(len(ix),dt.toordinal(),'i4'))
            # Direction -1 is encoded as 65535 for compact storage. Restore on load.
            rows.setdefault(mo,[]).append(rec)
    for mo,rr in rows.items():
        np.savez(DIR/(mo+'.npz'),**{k:np.concatenate([v[k] for v in rr]) for k in rr[0]})
        print(mo,sum(len(v['y']) for v in rr),flush=True)
    dump(DIR/'ready.json',{'months':sorted(p.stem for p in DIR.glob('*.npz')),'random_seed':481933,'nominal_daily_natural':9000})
def month(mo,group=None,natural=False):
    with np.load(DIR/(str(mo)+'.npz')) as f:
        key=f['key'];mask=np.ones(len(key),bool)
        if group=='train':mask &= key%10<7
        if group=='valid':mask &= key%10==7
        if group=='test':mask &= key%10>=8
        if natural:mask &= f['natural']
        out={k:f[k][mask] for k in f}
    x=out['x'].astype('i4');x[:,1]=x[:,1].astype('i2');out['x']=x
    return out
if __name__=='__main__':run()
