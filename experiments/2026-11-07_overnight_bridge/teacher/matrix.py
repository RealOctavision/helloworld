"""Mixed20 quantity, collection-date and temporal-readout controls; no historic writes."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q1 = ROOT / 'side_experiments/2026-11-05_mixed_nongoogle_transfer'
sys.path.insert(0, str(Q1))
import common as q
import train as old

SRC = Q1 / 'mixed20'
SEEDS = (301, 302)
MONTHS = ('jan', 'q1')
SIZES = (4000, 16000)
FEATURE_MODES = ('global_raw', 'global_raw_temporal')
VAL = SRC / 'validation.npz'
C = 20


def setup():
    q.setup()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def to_npz(path, **kw):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as fp:
        np.savez_compressed(fp, **kw)
    tmp.replace(path)


def rowhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def jsonlocked(path, obj):
    if path.exists():
        if q.read(path) != obj:
            raise RuntimeError(f'lock mismatch: {path}')
    else:
        q.dump(path, obj)


def prepare():
    meta = {'public_sha256': q.sha(q.PUBLIC), 'script_sha256': q.sha(HERE/'matrix.py'),
            'protocol_sha256': q.sha(HERE/'PROTOCOL.md'), 'classes': q.read(SRC/'data.json')['classes'],
            'validation_sha256': q.sha(VAL), 'seeds': {}, 'validation_n': 87145}
    assert meta['public_sha256'] == q.PUBHASH
    for seed in SEEDS:
        source = SRC/f'fit_{seed}.npz'
        with np.load(source) as original:
            ids, y = original['id'], original['y']
            start, end = original['time_first'], original['time_last']
        source_month = start.astype('datetime64[s]').astype('datetime64[M]')
        end_month = end.astype('datetime64[s]').astype('datetime64[M]')
        valid = source_month == end_month
        assert (end < 1742860800).all()
        gen = np.random.default_rng(seed + 71230)
        pools = {}
        for c in range(C):
            for month in (1, 2, 3):
                d = np.datetime64(f'2025-{month:02}')
                pools[c, month] = gen.permutation(np.flatnonzero((y == c) & (source_month == d) & valid))
        names = {}
        arrays = {}
        for date in MONTHS:
            for n in SIZES:
                per_class = n // C
                counts = (per_class, 0, 0) if date == 'jan' else (per_class//3+1, per_class//3+1, per_class//3)
                assert sum(counts) == per_class
                index = np.concatenate([pools[c,m][:counts[m-1]] for c in range(C) for m in (1,2,3)])
                assert len(index) == n and len(np.unique(ids[index])) == n
                assert (np.bincount(y[index],minlength=C) == per_class).all()
                name = f'{date}{n}'
                arrays[name] = index
                names[name] = dict(n=n, counts_per_class_month=list(counts), id_sha256=rowhash(ids[index]),
                                   earliest=float(start[index].min()), latest=float(end[index].max()))
            assert np.isin(arrays[f'{date}4000'], arrays[f'{date}16000']).all()
        path = HERE/f'indices_{seed}.npz'
        if path.exists():
            with np.load(path) as z:
                for a,v in arrays.items(): np.testing.assert_array_equal(z[a], v)
        else:
            to_npz(path, **arrays)
        meta['seeds'][str(seed)] = {'fitting_source_sha256':q.sha(source), 'indices_sha256':q.sha(path), 'cells':names}
    jsonlocked(HERE/'design_lock.json', meta)


def mkcell(date,n,seed):
    return HERE/'matrix'/f'{date}{n}_s{seed}'


def inputs(date, n, seed):
    with np.load(HERE/f'indices_{seed}.npz') as z:
        ix=z[f'{date}{n}']
    with np.load(SRC/f'fit_{seed}.npz') as d:
        x=d['X'][ix].astype('f4',copy=False)
        y=d['y'][ix].astype('int64',copy=False)
    with np.load(VAL) as d:
        val={k:d[k] for k in ('X','y','time_first','id')}
    return x,y,val


def scoredev(prob, val):
    return [{k: v for k,v in a.items() if k in ('uniform_macro_f1','macro_f1','accuracy')}
            for a in q.assess(prob, val, C)]


def fit_single(cell, x, y, val, seed):
    torch.manual_seed(seed+8901)
    model=q.lib.make_teacher(C,seed,q.PUBLIC)
    hx=old.cache_tail(model,x)
    hv=old.cache_tail(model,val['X'])
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(old.tail(model,hx[:64].float()), model(torch.from_numpy(x[:64])),rtol=.02,atol=.04)
    labels=torch.from_numpy(y)
    tx=torch.from_numpy(x)
    gen=torch.Generator().manual_seed(seed+91)
    weights=q.weights(y,C)
    history=[]
    best=(-1.,)*3
    best_at=None
    for stage,marks in [('tail',(300,800,1400)),('full',(350,800))]:
        full=stage=='full'
        model.requires_grad_(full)
        if not full:
            model.backbone.cnn_ppi[2:].requires_grad_(True)
            model.backbone.cnn_ppi_global_pool.requires_grad_(True)
            model.head.requires_grad_(True)
        opt=torch.optim.AdamW([{'params':[p for p in model.backbone.parameters() if p.requires_grad],
                              'lr':.00007 if full else .00025},
                              {'params':model.head.parameters(),'lr':.0003 if full else .0012}],weight_decay=.0001)
        for step in range(1,marks[-1]+1):
            model.train()
            ix=torch.multinomial(weights,96,replacement=True,generator=gen)
            if full:
                batch=tx[ix]
                if step%2:
                    batch=q.lib.augment(batch,gen)
                logits=model(batch)
            else:
                logits=old.tail(model,hx[ix].float())
            loss=F.cross_entropy(logits,labels[ix],label_smoothing=.025)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            if step not in marks: continue
            model.eval()
            with torch.no_grad():
                logits_val=q.infer(model,val['X']) if full else torch.cat([old.tail(model,h.float()) for h in hv.split(192)]).numpy()
            parts=scoredev(logits_val,val)
            rank=q.rank(parts)
            history.append(dict(stage=stage,step=step,scores=parts))
            if rank > best:
                torch.save(model.state_dict(),cell/'single.pt')
                best=rank
                best_at=(stage,step)
            print(cell.name,stage,step,[round(a['macro_f1']*100,2) for a in parts],flush=True)
        model.load_state_dict(torch.load(cell/'single.pt',weights_only=True))
    q.dump(cell/'single.json',dict(chosen=list(best_at),history=history,sha256=q.sha(cell/'single.pt')))


def normalize(features, mean, std, mode):
    z=(features-mean)/std
    if mode=='global_raw':
        z[:,896:-150]=0
    return z


def fit_heads(cell,x,y,val,seed):
    deep=q.lib.Teacher(C)
    single=q.read(cell/'single.json')
    assert q.sha(cell/'single.pt')==single['sha256']
    deep.load_state_dict(torch.load(cell/'single.pt',weights_only=True))
    extractor=q.TemporalFeatures(deep,C)
    f,_=extractor.extract(x)
    v,vp=extractor.extract(val['X'])
    assert f.shape[1]==2134
    mean, std=f.mean(0),f.std(0).clip(.025)
    labels=torch.from_numpy(y)
    weights=q.weights(y,C)
    # Both head variants receive the same mini-batches and dropout RNG; the
    # head-specific generator is independent of single-branch selection.
    for mode in FEATURE_MODES:
        if (cell/f'{mode}.json').exists(): continue
        ft=torch.from_numpy(normalize(f, mean, std, mode))
        vt=torch.from_numpy(normalize(v, mean, std, mode))
        torch.manual_seed(seed+452)
        model=q.FeatureHead(f.shape[1],C)
        gen=torch.Generator().manual_seed(seed+7051)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)
        best=(-1.,)*3
        best_at=None
        history=[]
        for step in range(1,1201):
            model.train()
            ix=torch.multinomial(weights,384,replacement=True,generator=gen)
            loss=F.cross_entropy(model(ft[ix]),labels[ix],label_smoothing=.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step not in (300,700,1200): continue
            model.eval()
            with torch.no_grad():
                p=torch.cat([model(t).softmax(1) for t in vt.split(512)]).numpy()
            parts=scoredev(.75*p+.25*vp,val)
            rank=q.rank(parts)
            history.append(dict(step=step,scores=parts))
            if rank>best:
                best=rank
                best_at=step
                torch.save(dict(model=model.state_dict(),mean=torch.from_numpy(mean),std=torch.from_numpy(std)),cell/f'{mode}.pt')
            print(cell.name,mode,step,[round(a['macro_f1']*100,2) for a in parts],flush=True)
        q.dump(cell/f'{mode}.json',dict(chosen=best_at,history=history,sha256=q.sha(cell/f'{mode}.pt')))
        del ft,vt


def fit():
    assert q.read(HERE/'design_lock.json')['script_sha256']==q.sha(HERE/'matrix.py')
    cells={}
    for n in SIZES:
        for seed in SEEDS:
            for date in MONTHS:
                cell=mkcell(date,n,seed)
                cell.mkdir(parents=True,exist_ok=True)
                x,y,val=inputs(date,n,seed)
                if not (cell/'single.json').exists():fit_single(cell,x,y,val,seed)
                if not all((cell/f'{mode}.json').exists() for mode in FEATURE_MODES):fit_heads(cell,x,y,val,seed)
                cells[cell.name]={name:q.sha(cell/f'{name}.pt') for name in ('single',*FEATURE_MODES)}
                del val,x,y
    q.dump(HERE/'matrix_lock.json',dict(cells=cells,protocol_sha256=q.sha(HERE/'PROTOCOL.md'),design_sha256=q.sha(HERE/'design_lock.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['prepare','fit'])
    a=p.parse_args()
    setup()
    if a.phase=='prepare':prepare()
    else:fit()
