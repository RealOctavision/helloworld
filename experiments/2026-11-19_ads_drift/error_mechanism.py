"""Separate service-family composition from volume and visibility in the three original confusions."""
from shared import *
from sequence import source
from family_report import groups
from collections import Counter
def conditional_rates(part):
    root=P/'cache'/part;ix,x,s,_=source(part)
    day=read(folder('test'),'day') if part=='test' else read(root,'day')
    _,di=np.unique(day,return_inverse=True)
    month=day.astype('datetime64[D]').astype('datetime64[M]').astype('i4')
    masks=groups(root);names=list(masks);y=read(root,'y');b=read(root,'score').argmax(1)
    # Case and reference families share the identical official target service.
    specs=[(0,1,int(GROUP[1])),(2,None,int(GROUP[0])),(3,None,int(GROUP[0])),(4,None,int(GROUP[0]))]
    out=[]
    for kl,kr,target in specs:
        a=masks[names[kl]];t=int(y[np.flatnonzero(a)[0]])
        control=masks[names[kr]] if kr is not None else (y==t)&~a
        use=np.flatnonzero(a|control);tru=a[use];miss=b[use]==target
        xs=x[ix[use]];ss=s[ix[use]];n=(xs[:,1]!=0).sum(1);forward=(xs[:,1]==1).sum(1)
        base=(month[use]-month.min())*5+np.searchsorted([9,19,24,29],n)
        bband=np.searchsorted([4000,12000,40000,150000,1000000],ss[:,:2].sum(1))
        tband=np.searchsorted([.15,1,7,55],ss[:,20]);balance=np.minimum(3,(4*forward/np.maximum(1,n)).astype(int))
        for what,cell in [('month_length',base),('month_length_bytes_duration_direction',((base*6+bband)*5+tband)*4+balance)]:
            m=int(cell.max()+1);n0=np.bincount(cell[tru],minlength=m);n1=np.bincount(cell[~tru],minlength=m)
            common=(n0>=5)&(n1>=5);mass=np.minimum(n0,n1)*common
            if not mass.sum():continue
            expected=mass/mass.sum();w0=expected/np.maximum(n0,1);w1=expected/np.maximum(n1,1)
            w=np.where(tru,w0[cell],w1[cell]);d=di[use];dz=len(np.unique(day))
            hist=[]
            for mask in [tru,~tru]:
                hist.extend([np.bincount(d[mask],weights=w[mask]*miss[mask],minlength=dz),np.bincount(d[mask],weights=w[mask],minlength=dz)])
            draw=np.random.default_rng(99610).multinomial(dz,np.full(dz,1/dz),size=1400)
            aa,an,bb,bn=[draw@v for v in hist];diff=100*(aa/np.maximum(an,1.e-15)-bb/np.maximum(bn,1.e-15))
            out.append(dict(family=names[kl],reference=names[kr] if kr is not None else 'all other same-label hosts',prediction=LABELS[target],strata=what,
                case_rows=int(tru.sum()),reference_rows=int((~tru).sum()),crude_rates_pct=[100*miss[tru].mean(),100*miss[~tru].mean()],
                common_strata=int(common.sum()),case_coverage=float(common[cell[tru]].mean()),reference_coverage=float(common[cell[~tru]].mean()),
                standardized_rates_pct=[100*hist[0].sum()/hist[1].sum(),100*hist[2].sum()/hist[3].sum()],
                standardized_risk_diff_day95_pp=np.quantile(diff,[.025,.975]),note='fixed overlap weights; resample whole days, an observational comparison'))
    dump(P/'scores'/part/'family_standardization.json',out)
def collision(part):
    root=P/'cache'/part;ix,x,s,_=source(part);y=read(root,'y');use=np.flatnonzero(np.isin(y,GROUP))
    ix=ix[use];tag=np.array([int(np.flatnonzero(GROUP==t)[0]) if t in GROUP else -1 for t in range(53)],'i1')[y[use]]
    sig=np.ascontiguousarray(x[ix,1]*x[ix,2],dtype='<i2');lens=(sig!=0).sum(1)
    out=[]
    for subset,minlen in [('all',0),('same_flows_with_30',30)]:
        rows=lens>=minlen;data=sig[rows];target=tag[rows];total=len(data)
        for k in (3,5,10,15,20,25,30):
            packed=np.ascontiguousarray(data[:,:k]).view('V'+str(2*k)).ravel()
            _,inv=np.unique(packed,return_inverse=True);g=np.bincount(3*inv+target,minlength=(inv.max()+1)*3).reshape(-1,3);den=g.sum(1);mixed=(g>0).sum(1)>1
            out.append(dict(subset=subset,packets=k,flows=total,distinct=int(len(g)),rows_in_cross_label_patterns=int(den[mixed].sum()),
                sample_oracle_minimum_errors=int((den-g.max(1)).sum()),pairwise_minimum_errors=[int(np.minimum(g[:,i],g[:,j]).sum()) for i,j in [(0,1),(0,2),(1,2)]]))
    dump(P/'scores'/part/'prefix_collisions.json',dict(classes=[LABELS[c] for c in GROUP],results=out,
        note='Only identical signed size sequences, within the three service labels; descriptive sample oracle. Timing, whole-flow fields and other 50 classes are omitted.'))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        part=sys.argv[1];action=sys.argv[2] if len(sys.argv)>2 else 'all'
        if action in ('all','conditional'):conditional_rates(part)
        if action in ('all','collision'):collision(part)
