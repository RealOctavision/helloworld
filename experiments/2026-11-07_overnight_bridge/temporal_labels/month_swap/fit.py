import json
import sys
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

SWAP=Path(__file__).resolve().parent
sys.path.insert(0,str(SWAP.parent))
from core import HERE, PUBLIC, SEEDS, digest, write_json, write_npz
from temporal_models import cm,configure,strict
import student

LOCK='d852b9e22bedc7e6d70b1f99e0605bd70dc8555fe8c9d1e0f7a643da8c154845'
METHODS=['linear','prefix3_ce','prefix3_kd']


def read(name):
    p=HERE/'data'/name
    assert digest(p)==json.loads((HERE/'data/manifest.json').read_text())['files'][name]
    with np.load(p) as z:return {k:z[k] for k in z.files}


def design(seed):
    anchor=read(f'202501_{seed}_mix3_4000.npz')
    bank=[read(f'{o}_{seed}_mix3_16000.npz') for o in [202501,202502]]
    arm=[{k:v.copy() for k,v in anchor.items()} for _ in (0,1)]
    marked=anchor['month']==202411
    ledger=[]
    for c in range(20):
        pos=np.flatnonzero(marked&(anchor['y']==c))
        pools=[np.flatnonzero((d['month']==month)&(d['y']==c)&~np.isin(d['hash'],anchor['hash']))
               for d,month in zip(bank,[202411,202502])]
        n=min(map(len,pools));need=len(pos);assert n>=need
        # Each arm gets an equal-size candidate bank; final index selection
        # probabilities and positions are identical. The wider month pools differ.
        ranks=np.random.default_rng([2062,seed,c,43]).choice(n,need,replace=False)
        for j,available in enumerate(pools):
            rng=np.random.default_rng([2062,seed,c,47,j])
            pool=rng.permutation(available)[:n];chosen=pool[ranks]
            for k in arm[j]:arm[j][k][pos]=bank[j][k][chosen]
        ledger.append(dict(service_index=c,n_original_rows_replaced=need,n_nov_available=len(pools[0]),
            n_feb_available=len(pools[1]),common_candidate_count=n,conditional_sampling_probability=need/n))
    p=SWAP/'data';p.mkdir(exist_ok=True)
    for name,d in zip(['nov_placebo','feb_swap'],arm):
        for k in anchor:np.testing.assert_equal(d[k][~marked],anchor[k][~marked])
        np.testing.assert_equal(d['y'],anchor['y'])
        assert np.unique(d['hash']).size==4000 and np.unique(d['id']).size==4000
        assert not np.isin(d['hash'][marked],anchor['hash']).any()
        assert np.all(d['month'][marked]==(202411 if name=='nov_placebo' else 202502))
        write_npz(p/f'{seed}_{name}.npz',**d)
    write_json(p/f'{seed}_design.json',dict(seed=seed,protocol_sha256=LOCK,common_rows=int((~marked).sum()),
        swapped_rows=int(marked.sum()),service_ledger=ledger,files={n:digest(p/f'{seed}_{n}.npz') for n in ['nov_placebo','feb_swap']}))
    return anchor,arm


def fit_teacher(rep,d,seed,name):
    out=SWAP/'weights'/f'{name}_linear.npz'
    x,y,ids=d['X'],d['y'],d['id']
    emb=strict.features(rep,x)
    oof=np.full((len(y),20),np.nan,'f4');fold=np.full(len(y),-1,'i1')
    for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,y)):
        c,b=strict.fit_linear(emb[tr].numpy(),y[tr])
        oof[te]=strict.linear_prediction(emb[te],c,b);fold[te]=i
    c,b=strict.fit_linear(emb.numpy(),y)
    np.testing.assert_allclose(oof.sum(1),1,atol=2e-6)
    assert np.all(fold>=0)
    with np.load(HERE/'weights'/f'202501_{seed}_mix3_4000_linear.npz') as base:
        np.testing.assert_equal(base['fold'],fold)
    write_npz(out,coef=c,bias=b,oof=oof,id=ids,fold=fold)
    return oof


def main():
    assert digest(SWAP/'PROTOCOL.md')==LOCK
    if (SWAP/'freeze.json').exists():
        previous=json.loads((SWAP/'freeze.json').read_text());assert previous['protocol_sha256']==LOCK
        assert previous['anchor_freeze']==digest(HERE/'freeze.json')
        for f,h in previous['checkpoints'].items():assert digest(SWAP/'weights'/f)==h
        print('Verified frozen matched-replacement models');return
    configure();rep=strict.public_encoder()
    state=cm.lib.Teacher(20,PUBLIC).state_dict()
    # Reuse the exact primary run's training function while routing its writes here.
    student.HERE=SWAP
    out=SWAP/'weights';out.mkdir(exist_ok=True)
    hashes={}
    for seed in SEEDS:
        _,arms=design(seed)
        anchor=json.loads((HERE/'weights'/f'202501_{seed}_mix3_4000_prefix3_ce.json').read_text())
        for arm,d in zip(['nov_placebo','feb_swap'],arms):
            name=f'{seed}_{arm}'
            targets=fit_teacher(rep,d,seed,name)
            x=torch.from_numpy(d['X'].astype('f4'));y=torch.from_numpy(d['y'].astype('i8'))
            src=dict(split=digest(SWAP/'data'/f'{name}.npz'),linear=digest(out/f'{name}_linear.npz'))
            for method in METHODS[1:]:
                r=student.train(seed,name,method,x,y,torch.from_numpy(targets),state,src)
                for k in ['input_trajectory_sha256','initial_state_sha256']:
                    assert r[k]==anchor[k]
            for method,ext in zip(METHODS,['npz','pt','pt']):
                p=out/f'{name}_{method}.{ext}';hashes[p.name]=digest(p)
    write_json(SWAP/'freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=LOCK,checkpoints=hashes,
        anchor_freeze=digest(HERE/'freeze.json'),task_model_selection_labels=0))


if __name__=='__main__':main()
