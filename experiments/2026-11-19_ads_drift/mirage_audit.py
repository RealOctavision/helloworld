"""Evaluate the existing 100+400 review policy on held-out mobile devices."""
from locked_audit import policy,OLD,P,dump,np,json,hashlib
import sys
D=P/'mirage19'
def run():
    src=json.loads((D/'source.json').read_text())
    with np.load(D/'flows.npz',allow_pickle=False) as data:y,b,mo,dev=[data[k] for k in ('y','bytes','month','device')]
    out={}
    strong='strong' in sys.argv
    names=('global_geometry','global_aligned','global_aligned_graph_aligned') if strong else ('old','old_geometry','old_aligned')
    for name in names:
        p=np.empty(len(y),'u1')
        for held in np.unique(dev):p[dev==held]=np.load(D/f'device_{held}_{name}.npy')
        rows=[policy.month_eval(b[mo==m],p[mo==m],y[mo==m],int(m),src['labels']) for m in np.unique(mo) if (mo==m).sum()>=500]
        out[name]=rows
    dump(P/'audit'/('mirage_strong_device.json' if strong else 'mirage_device.json'),dict(data='MIRAGE-2019, original bidirectional IP byte counts, capture-start UTC month',
        condition='Every flow predicted by a held-device model; each calendar month has exactly 500 reviews, pooled across devices',
        source_sha256=hashlib.sha256((OLD/'evaluate.py').read_bytes()).hexdigest(),models=out,small_months={int(m):int((mo==m).sum()) for m in np.unique(mo) if (mo==m).sum()<500}))
    print({k:(sum(v['methods']['fixed']['gain']>1.e-10 for v in rec),len(rec)) for k,rec in out.items()},flush=True)
if __name__=='__main__':run()
