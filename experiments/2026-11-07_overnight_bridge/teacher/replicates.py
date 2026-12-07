"""Three prespecified additional model/draw seeds from the documented Q1 source bank."""
import argparse
from pathlib import Path

import numpy as np
import matrix as m
import evaluate as ev

HOME=m.HERE
REPS=HOME/'replicate'
SOURCE=m.SRC/'fit_301.npz'
SEEDS=(303,304,305)


def prepare():
    REPS.mkdir(exist_ok=True)
    with np.load(SOURCE) as z:
        ids,y,start,end=(z[k] for k in ('id','y','time_first','time_last'))
    first=start.astype('datetime64[s]').astype('datetime64[M]')
    last=end.astype('datetime64[s]').astype('datetime64[M]')
    assert np.all(end<1742860800)
    design={'protocol':m.q.sha(HOME/'REPLICATION_PROTOCOL.md'),'primary_design':m.q.sha(HOME/'design_lock.json'),
            'primary_code':m.q.sha(HOME/'matrix.py'),'code':m.q.sha(Path(__file__)),
            'source':m.q.sha(SOURCE),'source_name':SOURCE.name,'cells':{}}
    for seed in SEEDS:
        rng=np.random.default_rng(seed+71230)
        pool={(c,j):rng.permutation(np.flatnonzero((y==c)&(first==last)&(first==np.datetime64(f'2025-{j:02}'))))
              for c in range(m.C) for j in (1,2,3)}
        arrays={}
        for d in m.MONTHS:
            for n in m.SIZES:
                per=n//m.C
                counts=(per,0,0) if d=='jan' else (per//3+1,per//3+1,per//3)
                name=f'{d}{n}'
                ix=np.concatenate([pool[c,j][:counts[j-1]] for c in range(m.C) for j in (1,2,3)])
                assert len(np.unique(ids[ix]))==n and np.all(np.bincount(y[ix],minlength=m.C)==per)
                arrays[name]=ix
                design['cells'][f'{name}_s{seed}']={'id_sha256':m.rowhash(ids[ix]),'n':n,'month_per_class':counts,
                                                       'first':float(start[ix].min()),'last':float(end[ix].max())}
            assert np.isin(arrays[f'{d}4000'],arrays[f'{d}16000']).all()
        path=REPS/f'indices_{seed}.npz'
        if not path.exists():m.to_npz(path,**arrays)
        with np.load(path) as z:
            for k,v in arrays.items():np.testing.assert_array_equal(z[k],v)
    # jsonlocked compares parsed JSON (tuples normalize to lists before locking).
    for record in design['cells'].values():record['month_per_class']=list(record['month_per_class'])
    m.jsonlocked(REPS/'design_lock.json',design)


def fit():
    design=m.q.read(REPS/'design_lock.json')
    assert design['code']==m.q.sha(Path(__file__)) and design['primary_code']==m.q.sha(HOME/'matrix.py')
    assert design['source']==m.q.sha(SOURCE)
    with np.load(SOURCE) as d:xall=d['X'].astype('f4',copy=False);yall=d['y'].astype('int64',copy=False);ids=d['id']
    with np.load(m.VAL) as d:val={k:d[k] for k in ('X','y','time_first','id')}
    cells={}
    for n in m.SIZES:
        for seed in SEEDS:
            for date in m.MONTHS:
                key=f'{date}{n}'; name=f'{key}_s{seed}'
                cell=REPS/'matrix'/name;cell.mkdir(exist_ok=True,parents=True)
                with np.load(REPS/f'indices_{seed}.npz') as z:ix=z[key]
                assert m.rowhash(ids[ix])==design['cells'][name]['id_sha256']
                if not (cell/'single.json').exists():m.fit_single(cell,xall[ix],yall[ix],val,seed)
                if not all((cell/f'{mode}.json').exists() for mode in m.FEATURE_MODES):
                    m.fit_heads(cell,xall[ix],yall[ix],val,seed)
                cells[name]={key:m.q.sha(cell/f'{key}.pt') for key in ('single',*m.FEATURE_MODES)}
    m.q.dump(REPS/'matrix_lock.json',dict(cells=cells,design_sha256=m.q.sha(REPS/'design_lock.json'),
                                         protocol_sha256=design['protocol']))


def test():
    # The evaluator's filesystem destination and seed list are its only differing
    # parameters. Model loader, source validation, metrics and code are shared.
    m.HERE=REPS
    m.SEEDS=SEEDS
    ev.main()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','fit','test']);a=ap.parse_args()
    m.setup()
    {'prepare':prepare,'fit':fit,'test':test}[a.phase]()
