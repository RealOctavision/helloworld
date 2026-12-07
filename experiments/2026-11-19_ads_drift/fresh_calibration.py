"""Take an independent natural calibration sample outside all specialist-training and development shapes."""
from shared import *
from exchange import build
from metadata import M,header
from restore_fields import tls_profile
import tables
def run():
    part='fresh_calibration';root=P/'cache'/part;root.mkdir(exist_ok=True);src=DATA/'selection'
    if not (root/'cohort_ready.json').exists():
        x=read(src,'X');inds=np.arange(len(x));h=hashes(x,inds)
        used=np.concatenate([read(P/'cache/valid','ix'),read(P/'cache/spare','source_row_index')])
        u=np.unique(h[used]);eligible=np.flatnonzero((h%5>=3)&~np.isin(h,u))
        rng=np.random.default_rng(741367);ids=np.sort(rng.choice(eligible,min(460000,len(eligible)),False))
        assert not np.isin(h[ids],u).any();np.save(root/'ix.npy',ids)
        for key in ('id','y','extra'):np.save(root/(key+'.npy'),read(src,key)[ids])
        y=read(root,'y');dump(root/'cohort_ready.json',dict(rows=len(ids),classes=len(np.unique(y)),counts=np.bincount(y,minlength=53),pool=len(eligible),selection='natural selection among unexposed signed-packet groups'))
    if not (root/'ready.json').exists():prepare(part,ApplicationClassifier())
    build(part)
    if not (root/'tls_ready.json').exists():
        ids=read(root,'id');order=np.argsort(ids);sr=ids[order];out={};seen=np.zeros(len(ids),bool)
        with tables.open_file(M) as h:
            for node in h.root.flows._f_iter_nodes():
                r=node.read();pos=np.searchsorted(sr,r['ID']).clip(0,len(sr)-1);ok=sr[pos]==r['ID']
                if not ok.any():continue
                r=r[ok];q,ev=header(r);rr=order[pos[ok]]
                assert not seen[rr].any() and np.array_equal(r['APP'],read(root,'y')[rr])
                for key,val in [('header',q),('events',ev),('tls_type',tls_profile(r['QUIC_TLS_EXT_TYPE']))]:
                    if key not in out:out[key]=np.lib.format.open_memmap(root/(key+'.npy'),mode='w+',dtype=val.dtype,shape=(len(ids),*val.shape[1:]))
                    out[key][rr]=val
                seen[rr]=True
        assert seen.all()
        for f in out.values():f.flush()
        dump(root/'tls_ready.json',dict(rows=len(ids)))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
