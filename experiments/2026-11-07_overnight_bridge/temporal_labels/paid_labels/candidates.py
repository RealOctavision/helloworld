"""First-stage HDF reader. No service or other label column is loaded."""
from datetime import datetime,timezone
import json

import numpy as np
import tables

from settings import *


def valid_ppi(x):
    active = x[:,1]!=0
    pad = ~active
    return (np.isfinite(x).all((1,2)) & (x[:,0]>=0).all(1) & (x[:,0,0]==0)
        & np.isin(x[:,1],[-1,0,1]).all(1) & (~(active&(x[:,2]<=0))).all(1)
        & (~(pad&(x!=0).any(1))).all(1) & (~(active&(np.cumsum(pad,axis=1)>0))).all(1) & active.any(1))


def unpack_rows(h,nodes,rows,field,shape,dtype):
    out = np.empty((len(rows),)+shape,dtype=dtype)
    for node in np.unique(nodes):
        index = np.flatnonzero(nodes==node)
        out[index] = getattr(h.root.flows,'D'+str(node)).read_coordinates(rows[index],field=field)
    return out


def main():
    audited = json.loads((HERE/'data/manifest.json').read_text())
    assert digest(SOURCE)==audited['source']['official_source_sha256']
    prior=PD/'candidates.json'
    if prior.exists():
        r=json.loads(prior.read_text())
        assert r['protocol_sha256']==LOCK and r['official_source_sha256']==digest(SOURCE)
        for seed in SEEDS:
            assert digest(PD/f'candidates_{seed}.npz')==r['support'][str(seed)]['sha256']
        print('Verified existing unlabeled candidates');return
    cutoff = np.array([datetime(2024,12,1,tzinfo=timezone.utc).timestamp(),
        *(datetime(2025,m,1,tzinfo=timezone.utc).timestamp() for m in (1,2,3))])
    groups = [[] for _ in range(5)]
    with tables.open_file(SOURCE) as h:
        for t in h.root.flows._f_iter_nodes():
            first = t.read(field='TIME_FIRST')
            active = (first>=cutoff[0])&(first<cutoff[-1])
            if not active.any(): continue
            last = t.read(field='TIME_LAST')
            active &= (last>=first)&(np.searchsorted(cutoff,first,side='right')==np.searchsorted(cutoff,last,side='right'))
            rows = np.flatnonzero(active)
            if not len(rows): continue
            ppi = t.read(field='PPI')
            rows = rows[valid_ppi(ppi[rows])]
            ids = t.read(field='ID')[rows]
            day = int(t.name[1:])
            for g,v in zip(groups,(np.full(len(rows),day,'i4'),rows.astype('i4'),ids,first[rows],last[rows])):
                g.append(v)
        days,indices,ids,first,last = [np.concatenate(g) for g in groups]
        assert len(np.unique(ids))==len(ids)
        checks = {}
        for seed in SEEDS:
            rng = np.random.default_rng([20261107,seed,571])
            order = rng.choice(len(ids),90000,replace=False)
            x = canonical(unpack_rows(h,days[order],indices[order],'PPI',(3,30),'i4'))
            ident = identity(x)
            _,at = np.unique(ident,return_index=True)
            at = np.sort(at)[:80000]
            assert len(at)==80000
            take = order[at]
            p = PD/f'candidates_{seed}.npz'
            write_npz(p,node=days[take],record=indices[take],id=ids[take],first=first[take],last=last[take],
                      X=x[at],hash=ident[at])
            checks[str(seed)] = dict(sha256=digest(p),n=80000,pool_n=len(ids),
                sampled_first=int(at[-1])+1,unique_inputs=80000,service_labels_accessed=0)
        write_json(PD/'candidates.json',dict(official_source_sha256=digest(SOURCE),protocol_sha256=LOCK,
            support=checks,features=['ID','TIME_FIRST','TIME_LAST','PPI'],label_queries=0))
        print('Candidate universe',len(ids),checks,flush=True)


if __name__=='__main__':
    main()
