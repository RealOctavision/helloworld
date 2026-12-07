"""Fit the predeclared 16k Q1 teachers first so matching students can start."""
import numpy as np
import matrix as m
import replicates as rep


def prefill():
    auth=m.q.read(rep.REPS/'design_lock.json')
    assert m.q.sha(rep.SOURCE)==auth['source']
    assert m.q.sha(rep.HOME/'matrix.py')==auth['primary_code']
    with np.load(m.VAL) as a:val={k:a[k] for k in ('X','y','time_first','id')}
    for seed in rep.SEEDS:
        name=f'q116000_s{seed}'
        cell=rep.REPS/'matrix'/name;cell.mkdir(parents=True,exist_ok=True)
        with np.load(rep.REPS/f'indices_{seed}.npz') as d:ix=d['q116000']
        with np.load(rep.SOURCE) as d:
            assert m.rowhash(d['id'][ix])==auth['cells'][name]['id_sha256']
            x=d['X'][ix].astype('f4',copy=False);y=d['y'][ix].astype('int64',copy=False)
        if not (cell/'single.json').exists():m.fit_single(cell,x,y,val,seed)
        if not all((cell/f'{k}.json').exists() for k in m.FEATURE_MODES):m.fit_heads(cell,x,y,val,seed)
        print('prefilled for student pairing:',name,flush=True)
