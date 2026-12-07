"""Independent fixed S-archives: paired five-seed teacher effects on the 20 preregistered cells."""
from pathlib import Path
import numpy as np
import drive
drive.bind()
import matrix as m
import evaluate as ev
import analyze as an
import reuse_paired as rp
import overlap
import extended as e


def exposure(x,ids):
    keys=overlap.packet_keys(x)
    sources=[m.VAL,*[m.SRC/f'fit_{s}.npz' for s in m.SEEDS],*[e.OUT/f'fit_{s}.npz' for s in m.SEEDS]]
    masks=[];rows=[]
    for p in sources:
        with np.load(p) as z:
            v=overlap.packet_keys(z['X']);ii=z['id']
        mark=overlap.lookup(keys,np.sort(v))|np.isin(ids,ii)
        masks.append(mark)
        rows.append(dict(path=str(p.relative_to(m.ROOT)),source=m.q.sha(p),query_n=len(ids),matched=int(mark.sum())))
    return np.any(masks[:3],axis=0),np.any(masks,axis=0),rows


def main():
    import time
    out=m.HERE/'reuse';r=[];points=[]
    while any(len(list(out.glob(pop+'_*_s*.json')))<20 for pop in ('S_April','S_May')):time.sleep(10)
    for j,pop in enumerate(('S_April','S_May')):
        x,y,day,ids,w,h=rp.values(pop);days,di=np.unique(day,return_inverse=True)
        mat=np.arange(len(y));scopes={'full':mat}
        if pop=='S_April':
            local,prod,meta=exposure(x,ids)
            m.to_npz(out/'S_April_overlap.npz',id=ids,limited=local,production_Q1=prod)
            m.q.dump(out/'S_April_overlap.json',dict(source=h,sources=meta,scope='validation and original/expanded Q1; 2024 replay separately excluded by source extraction'))
            if np.any(local):scopes['direct_filtered']=np.flatnonzero(~local)
        draw,gi,_=an.day_draws(days,22951+j)
        for scope,ix in scopes.items():
            buf={}
            for date,n in an.FOUR:
                for seed in an.SEEDS:
                    target=rp.PAIR/'predictions'/pop/f'{date}{n}_s{seed}.npz'
                    rec=m.q.read(out/f'{pop}_{date}{n}_s{seed}.json')
                    assert m.q.sha(target)==rec['imported_predictions']
                    with np.load(target) as z:
                        np.testing.assert_array_equal(ids,z['id'])
                        for k,v in rp.axes.items():
                            a=an.summarize(an.daily(y,z[v],di,w,ix,len(days)),draw)
                            buf[date,n,k,seed]=a
                            points.append(dict(split=pop,scope=scope,cell=f'{date}{n}',seed=seed,model=k,n=len(ix),
                                          weighted_n=float(w[ix].sum()),natural=a[0,0],uniform=a[0,1],accuracy=a[0,2]))
            for title,cond,terms in an.contrasts():
                if any(d=='mar' for d,n,a,v in terms):continue
                delta=np.stack([sum(v*buf[d,n,a,seed] for d,n,a,v in terms) for seed in an.SEEDS])
                r.extend(an.format_rows(pop,scope,title,cond,delta,gi))
    ev.csvwrite(out/'S_pair_effects.csv',r);ev.csvwrite(out/'S_pair_points.csv',points)
    m.q.dump(out/'S_pair_receipt.json',dict(sources=['S_April','S_May'],rows=len(points),script=m.q.sha(Path(__file__)),
                                          paired=m.q.sha(out/'S_pair_effects.csv'),points=m.q.sha(out/'S_pair_points.csv')))
    print('5-seed/4-cell × 3 readout S-April/May confirmed',len(points),flush=True)


if __name__=='__main__':main()
