"""A five-seed recent-March-only counterfactual for the balanced Q1 4k condition."""
import argparse
from pathlib import Path
import numpy as np
import matrix as m
import evaluate as ev
import replicates as rep

HOME=m.HERE
DST=HOME/'march'
SEEDS=tuple(range(301,306))


def source(seed):return m.SRC/f'fit_{302 if seed==302 else 301}.npz'


def prepare():
    DST.mkdir(exist_ok=True)
    design=dict(protocol=m.q.sha(HOME/'MARCH_PROTOCOL.md'),base=m.q.sha(HOME/'matrix.py'),code=m.q.sha(Path(__file__)),
                primary=m.q.sha(HOME/'design_lock.json'),replicate=m.q.sha(rep.REPS/'design_lock.json'),cells={})
    for seed in SEEDS:
        p=source(seed)
        with np.load(p) as z:y=z['y'];ids=z['id'];start=z['time_first'];end=z['time_last']
        a=start.astype('datetime64[s]').astype('datetime64[M]');b=end.astype('datetime64[s]').astype('datetime64[M]')
        rng=np.random.default_rng(seed+71230)
        take=[]
        for c in range(20):
            for j in (1,2,3):
                selected=rng.permutation(np.flatnonzero((y==c)&(a==b)&(a==np.datetime64(f'2025-{j:02}'))))
                if j==3:take.append(selected[:200])
        ix=np.concatenate(take)
        assert len(np.unique(ids[ix]))==4000 and np.all(np.bincount(y[ix],minlength=20)==200)
        anchor=HOME if seed<303 else rep.REPS
        with np.load(anchor/f'indices_{seed}.npz') as z:
            cross=np.isin(z['q14000'],ix).sum()
            assert cross==1320 and not np.isin(z['jan4000'],ix).any()
        path=DST/f'indices_{seed}.npz'
        if not path.exists():m.to_npz(path,mar4000=ix)
        with np.load(path) as z:np.testing.assert_array_equal(z['mar4000'],ix)
        design['cells'][str(seed)]=dict(source=m.q.sha(p),id_sha=m.rowhash(ids[ix]),rows=4000,
                shared_q1_4k=int(cross),first=float(start[ix].min()),last=float(end[ix].max()))
    m.jsonlocked(DST/'design_lock.json',design)


def fit():
    design=m.q.read(DST/'design_lock.json')
    assert design['code']==m.q.sha(Path(__file__)) and design['base']==m.q.sha(HOME/'matrix.py')
    with np.load(m.VAL) as z:val={k:z[k] for k in ('X','y','id','time_first')}
    cells={}
    for seed in SEEDS:
        with np.load(DST/f'indices_{seed}.npz') as z:ix=z['mar4000']
        with np.load(source(seed)) as z:
            x=z['X'][ix].astype('f4',copy=False);y=z['y'][ix].astype('int64',copy=False)
            assert m.rowhash(z['id'][ix])==design['cells'][str(seed)]['id_sha']
        cell=DST/'matrix'/f'mar4000_s{seed}';cell.mkdir(exist_ok=True,parents=True)
        if not (cell/'single.json').exists():m.fit_single(cell,x,y,val,seed)
        if not all((cell/f'{mode}.json').exists() for mode in m.FEATURE_MODES):m.fit_heads(cell,x,y,val,seed)
        cells[cell.name]={k:m.q.sha(cell/f'{k}.pt') for k in ('single',*m.FEATURE_MODES)}
    m.q.dump(DST/'matrix_lock.json',dict(cells=cells,design_sha256=m.q.sha(DST/'design_lock.json'),
                                         protocol_sha256=design['protocol']))


def test():
    m.HERE=DST;m.SEEDS=SEEDS;m.MONTHS=('mar',);m.SIZES=(4000,)
    ev.main()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','fit','test']);a=ap.parse_args()
    m.setup()
    {'prepare':prepare,'fit':fit,'test':test}[a.phase]()
