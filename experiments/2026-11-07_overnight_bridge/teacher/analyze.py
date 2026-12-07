"""Paired, day-clustered estimates on fixed retrospective confirmation rows."""
import argparse
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import matrix as m
import evaluate as ev
import replicates as rep
import retrieval as r
import extended as ext

B=2000
FOUR=[(d,n) for d in m.MONTHS for n in m.SIZES]
READ=('single',*m.FEATURE_MODES)
METRIC=('natural','uniform','accuracy')
SEEDS=range(301,306)


def day_draws(days,seed):
    rng=np.random.default_rng(seed); n=len(days)
    weights=np.ones(n)/n
    iid=rng.multinomial(n,weights,size=B)
    group=7; starts=rng.integers(n,size=(B,(n+group-1)//group))
    indices=((starts[:,:,None]+np.arange(group))%n).reshape(B,-1)[:,:n]
    move=np.zeros((B,n),'i4')
    np.add.at(move,(np.arange(B)[:,None],indices),1)
    return [iid,move],rng.integers(5,size=(B,5)),rng.integers(2,size=(B,2))


def daily(y,p,day,w,ix,nd):
    dtype=np.int64
    key=(day[ix]*400 + y[ix].astype(dtype)*20 + p[ix].astype(dtype))
    return np.bincount(key,weights=w[ix],minlength=nd*400).reshape(nd,400)


def summarize(cm,draw):
    cm=np.ascontiguousarray(cm,dtype=np.float64)
    batches=[np.ones((1,len(cm))),*draw]
    blocks=[]
    for mult in batches:
        mm=ev.metrics((mult@cm).reshape(-1,20,20))
        blocks.append(np.stack([mm[k] for k in METRIC],axis=-1))
    return np.concatenate(blocks,axis=0)


def contrasts():
    for a in READ:
        for n in m.SIZES:
            yield f'Jan_to_Q1_{n}',a,[('q1',n,a,1),('jan',n,a,-1)]
        for d in m.MONTHS:
            yield f'4k_to_16k_{d}',a,[(d,16000,a,1),(d,4000,a,-1)]
        yield 'time_by_amount_interaction',a,[('q1',16000,a,1),('q1',4000,a,-1),('jan',16000,a,-1),('jan',4000,a,1)]
    for d,n in FOUR+[('mar',4000)]:
        yield 'single_to_global_raw',f'{d}{n}',[(d,n,'global_raw',1),(d,n,'single',-1)]
        yield 'add_intermediate_taps',f'{d}{n}',[(d,n,'global_raw_temporal',1),(d,n,'global_raw',-1)]
    for a in READ:
        yield 'Mar_to_Q1_4000',a,[('q1',4000,a,1),('mar',4000,a,-1)]
        yield 'Jan_to_Mar_4000',a,[('mar',4000,a,1),('jan',4000,a,-1)]
    yield 'combined_endpoint_check','Jan4k_single_to_Q1_16k_full',[
        ('q1',16000,'global_raw_temporal',1),('jan',4000,'single',-1)]


def format_rows(split,scope,kind,cell,diff,sampled):
    # diff has paired seed x (point, 2000 day draws, 2000 moving-block draws) x metric.
    out=[]
    for j,metric in enumerate(METRIC):
        original=100*diff[:,0,j]
        d=100*diff[:,1:1+B,j].mean(0)
        joint=100*diff[:,1+B:,j].T[np.arange(B)[:,None],sampled].mean(1)
        dl,du=np.quantile(d,(.025,.975));jl,ju=np.quantile(joint,(.025,.975))
        out.append(dict(split=split,scope=scope,contrast=kind,condition=cell,metric=metric,
                        mean_pp=float(original.mean()),positive_seeds=int((original>0).sum()),seed_count=len(original),
                        per_seed_pp=' '.join(f'{v:.6f}' for v in original),day_lo=float(dl),day_hi=float(du),
                        block7_seed_lo=float(jl),block7_seed_hi=float(ju)))
    return out


def run(family):
    root=m.HERE/'analysis';root.mkdir(exist_ok=True)
    if family=='matrix':
        while not (m.HERE/'march/readout/verification.json').exists():time.sleep(20)
    points=[];diffs=[]
    for j,split in enumerate(ev.SPLITS):
        root_pred={'matrix':m.HERE/'readout','retrieval':r.OUT,'extended':ext.OUT}[family]
        with np.load(m.HERE/'overlap'/f'{split}_matches.npz') as z:
            dirty=z[{'matrix':'matrix','retrieval':'production','extended':'extended'}[family]]
        if family=='matrix':
            src=next(iter(root_pred.glob(f'{split}_*s301.npz')))
        else:src=root_pred/f'pred_{split}_301.npz'
        with np.load(src) as z:y=z['y'];all_day,di=np.unique(z['day'],return_inverse=True);w=z['weight'];ids=z['id']
        di=di.astype('int64')
        if split=='MayS':
            dates=all_day.astype('datetime64[D]') # source sample uses days since Unix epoch
        else:
            dates=np.asarray([np.datetime64(f'{str(int(d))[:4]}-{str(int(d))[4:6]}-{str(int(d))[6:8]}') for d in all_day])
        assert np.all(np.diff(dates).astype(int)==1),all_day
        draw,gi5,gi2=day_draws(all_day,41991+j)
        scopes={'full':np.arange(len(y))}
        if np.any(dirty):scopes['clean']=np.flatnonzero(~dirty)
        comp=m.HERE.parent/'compact/audit'/f'{"S_May" if split=="MayS" else split}.npz'
        if comp.exists():
            with np.load(comp) as z:
                np.testing.assert_array_equal(z['id'],ids);np.testing.assert_array_equal(z['y'],y)
                union=~z['keep_union'].astype(bool)|dirty
            if np.any(union):scopes['cross_lane_common_clean']=np.flatnonzero(~union)
        for scope,ix in scopes.items():
            buffer=defaultdict(dict)
            if family=='matrix':
                for seed in SEEDS:
                    folder=(m.HERE if seed<303 else rep.REPS)/'readout'
                    for d,n in FOUR+[('mar',4000)]:
                        base_dir=m.HERE/'march/readout' if d=='mar' else folder
                        with np.load(base_dir/f'{split}_{d}{n}_s{seed}.npz') as z:
                            np.testing.assert_array_equal(z['id'],ids); np.testing.assert_array_equal(z['y'],y)
                            for a in READ:
                                values=summarize(daily(y,z[a],di,w,ix,len(all_day)),draw)
                                buffer[d,n,a][seed]=values
                                points.append(dict(split=split,scope=scope,seed=seed,cell=f'{d}{n}',model=a,n=len(ix),
                                                   **{k:float(values[0,j]) for j,k in enumerate(METRIC)}))
                for kind,cell,terms in contrasts():
                    vals=np.stack([sum(scale*buffer[d,n,a][seed] for d,n,a,scale in terms) for seed in SEEDS])
                    diffs.extend(format_rows(split,scope,kind,cell,vals,gi5))
            else:
                seeds=m.SEEDS
                for seed in seeds:
                    with np.load(root_pred/f'pred_{split}_{seed}.npz') as z:
                        np.testing.assert_array_equal(z['id'],ids); np.testing.assert_array_equal(z['y'],y)
                        for a in (('baseline','selected','diagnostic') if family=='retrieval' else ext.PRESLOTS):
                            values=summarize(daily(y,z[a],di,w,ix,len(all_day)),draw)
                            buffer[a][seed]=values
                            points.append(dict(split=split,scope=scope,seed=seed,cell='0' if a=='baseline' else a,model=a,n=len(ix),
                                               **{k:float(values[0,j]) for j,k in enumerate(METRIC)}))
                if family=='retrieval':
                    pairs=[('selected','baseline'),('diagnostic','baseline')]
                else:
                    pairs=[('champion','baseline'),('original_support','baseline'),('expanded_support','baseline'),
                           ('matched_expanded','matched_original')]
                for new,old in pairs:
                    vals=np.stack([buffer[new][s]-buffer[old][s] for s in seeds])
                    diffs.extend(format_rows(split,scope,f'{new}_minus_{old}',family,vals,gi2))
            print(family,split,scope,len(ix),flush=True)
    ev.csvwrite(root/f'{family}_point.csv',points)
    ev.csvwrite(root/f'{family}_paired.csv',diffs)
    m.q.dump(root/f'{family}_receipt.json',dict(point=m.q.sha(root/f'{family}_point.csv'),
        paired=m.q.sha(root/f'{family}_paired.csv'),script=m.q.sha(Path(__file__)),protocol=m.q.sha(m.HERE/'ANALYSIS_PROTOCOL.md'),
        bootstrap_draws=B,schedule='paired UTC-day bootstrap; circular seven-day blocks + seed-pair sensitivity, conditional on sites and fitted recipes'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('family',choices=['matrix','retrieval','extended']);arg=ap.parse_args()
    run(arg.family)
