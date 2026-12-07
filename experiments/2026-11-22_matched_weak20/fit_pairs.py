"""Fit matched and re-paired rankers with identical training flows for each edge."""
import csv
import sys

import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from common import CACHE, Data, LABELS, PREV, ROOT, SEED, confusion, dump, read, scores, table

LIMITS = np.log([1.15, 1.25])
ARMS = ('matched','random')


def protocol():
    v = Data('valid')
    cm = confusion(v.y,v.top[:,0])
    with (PREV/'services.csv').open(encoding='utf-8-sig') as stream:
        prior = sorted((r for r in csv.DictReader(stream) if r['cohort']=='test'),key=lambda r:float(r['model_f1']))
    cohorts = {'prior20':[LABELS.index(r['service']) for r in prior[:20]],
               'dev20':np.argsort(scores(cm),kind='stable')[:20].tolist()}
    rivals = {}
    for a in sorted(set(sum(cohorts.values(), []))):
        counts = cm[a]+cm[:,a]
        counts[a] = 0
        rivals[str(a)] = [int(b) for b in np.argsort(-counts,kind='stable')[:3] if counts[b]>0]
    edges = {k: sorted({tuple(sorted((a,b))) for a in weak for b in rivals[str(a)]})
             for k,weak in cohorts.items()}
    out = dict(labels=LABELS,cohorts=cohorts,rivals=rivals,edges=edges,packet_ratio=1.15,byte_ratio=1.25,
               shortlist=3,sparse_edge_fallback_below_pairs=250,seed=SEED,boosting_rounds=85,
               scale_grid=[0.125,0.25,0.5,0.75,1.,1.5,2.],rank_grid=[2,3],
               select='Overall 53-way validation Macro-F1, then fewer target false positives, smaller rank and weight; nonzero weight. Random control uses same choice as matched.')
    dump('protocol.json',out)
    return out


class Source:
    def __init__(self,name):
        self.data=Data(name)
        self.totals=self.data.totals()
        assert np.all(self.totals>0)
        self.coord=np.log(self.totals)/LIMITS
        self.by_label=[np.flatnonzero(self.data.y==i) for i in range(53)]

    def eligible(self,a,b,rng,wide):
        idx=self.by_label[a]
        top=self.data.top[idx]
        keep=np.isin(top[:,0],[a,b])
        if not wide:
            keep &= (top[:,:3]==a).any(1)&(top[:,:3]==b).any(1)
        pool=idx[keep]
        cross=self.data.top[pool,0]==b
        def sample(rows):
            shuffled=rng.permutation(rows)
            if wide and len(shuffled)>9000:
                rivals=(self.data.top[shuffled]==b).any(1)
                near=shuffled[rivals][:6000]
                rest=shuffled[~np.isin(shuffled,near)]
                return np.r_[near,rest[:9000-len(near)]]
            return shuffled[:9000]
        return np.r_[sample(pool[cross]),sample(pool[~cross])], len(pool)


def match(coord,left,right):
    if not len(left) or not len(right):
        return np.empty((0,2),dtype='i8')
    swap=len(left)>len(right)
    small,big=(right,left) if swap else (left,right)
    tree=cKDTree(coord[big])
    k=min(32,len(big))
    dist,ix=tree.query(coord[small],k=list(range(1,k+1)),p=np.inf,distance_upper_bound=1+1e-10)
    taken=np.zeros(len(big)+1,dtype=bool)
    taken[-1]=True
    pairs=[]
    for i in np.argsort(dist[:,0],kind='stable'):
        if not np.isfinite(dist[i,0]):
            break
        candidates=ix[i,~taken[ix[i]]]
        if len(candidates):
            j=candidates[0]
            taken[j]=True
            pairs.append((big[j],small[i]) if swap else (small[i],big[j]))
    return np.asarray(pairs,dtype='i8').reshape(-1,2)


def matched_groups(source,a,b,rng,wide):
    left,nleft=source.eligible(a,b,rng,wide)
    right,nright=source.eligible(b,a,rng,wide)
    pred=source.data.top[:,0]
    # First match two genuine cross-errors, then errors with ambiguous correct flows,
    # then the remaining ambiguous correct examples. Each row is used once per edge.
    used=set()
    groups=[]
    for le,re in ((True,True),(True,False),(False,True),(False,False)):
        l=[i for i in left[(pred[left]==b)==le] if i not in used]
        r=[i for i in right[(pred[right]==a)==re] if i not in used]
        p=match(source.coord,np.asarray(l,dtype='i8'),np.asarray(r,dtype='i8'))
        if not len(p):
            continue
        used.update(p.ravel())
        perm=rng.permutation(len(p))
        q=p.copy()
        if len(p)>1:
            q[perm,1]=p[np.roll(perm,1),1]
        assert np.array_equal(np.sort(p[:,1]),np.sort(q[:,1]))
        groups.append((p,q))
    return groups,(nleft,nright)


def base_inputs(data,rows,a,b):
    top=data.top[rows]
    i=(top==a).argmax(1)
    j=(top==b).argmax(1)
    ab=data.odds[rows[:,None],np.column_stack([i,j])]
    # A training flow can be a very clear example of one service. If its rival
    # is outside the six rescored candidates, use the frozen backbone odds.
    for pos,c in enumerate((a,b)):
        missing=~(top==c).any(1)
        if missing.any():
            z=data.z[rows[missing]]
            lp=np.minimum(z[:,c]-logsumexp(z,axis=1),-1e-7)
            ab[missing,pos]=np.clip(lp-np.log(-np.expm1(lp)),-16,16)
    return np.column_stack([data.features(rows),ab]), np.clip((ab[:,0]-ab[:,1])*.5,-9.,9.)


def fit_one(sources,a,b):
    rng=np.random.default_rng([SEED,a,b])
    feats=[]; margins=[]; random_order=[]; logging=[]; quality={k:[] for k in ARMS}; saved={}
    offset=0
    batches=[matched_groups(s,a,b,rng,False) for s in sources]
    short_pairs=sum(len(pair) for groups,_ in batches for pair,_ in groups)
    wide=short_pairs<250
    if wide:
        batches=[matched_groups(s,a,b,rng,True) for s in sources]
    for source,(groups,pool) in zip(sources,batches):
        d=source.data
        if not groups:
            continue
        pair=np.concatenate([p for p,q in groups])
        control=np.concatenate([q for p,q in groups])
        saved[d.part+'_matched']=pair.astype('i4')
        saved[d.part+'_random']=control.astype('i4')
        rows=pair.ravel()
        assert len(np.unique(rows))==len(rows)
        x,margin=base_inputs(d,rows,a,b)
        ix=np.argsort(rows)
        reindex=ix[np.searchsorted(rows[ix],control.ravel())]
        assert np.array_equal(rows[reindex],control.ravel())
        random_order.append(offset+reindex);offset+=len(rows)
        feats.append(x);margins.append(margin)
        for arm,p in zip(ARMS,(pair,control)):
            ratio=np.exp(np.abs(source.coord[p[:,0]]-source.coord[p[:,1]])*LIMITS)
            quality[arm].append(ratio)
            if arm=='matched':
                assert (ratio <= np.exp(LIMITS)+1e-8).all()
        logging.append(dict(split=d.part,pool_a=pool[0],pool_b=pool[1],pairs=len(pair),
                            actual_a_called_b=int((d.top[pair[:,0],0]==b).sum()),
                            actual_b_called_a=int((d.top[pair[:,1],0]==a).sum())))
    if not feats or offset < 4:
        return dict(a=a,b=b,service_a=LABELS[a],service_b=LABELS[b],pairs=offset//2,reason='fewer than two admissible pairs')
    x=np.vstack(feats)
    margin=np.concatenate(margins)
    n=len(x)//2
    tag=f'{a:02}_{b:02}'
    np.savez_compressed(ROOT/'pairs'/(tag+'.npz'),**saved)
    assert n>=2,(a,b,n)
    params=dict(objective='lambdarank',metric='None',num_leaves=15,min_data_in_leaf=max(2,min(55,int(n**.5/2))),
                max_bin=63,learning_rate=.055,lambda_l2=4,verbosity=-1,feature_fraction=.85,
                num_threads=3,deterministic=True,force_col_wise=True,seed=SEED)
    y=np.tile([1,0],n)
    out=dict(a=a,b=b,service_a=LABELS[a],service_b=LABELS[b],pairs=n,top3_pairs_before_fallback=short_pairs,widened=wide,
             errors_a=sum(r['actual_a_called_b'] for r in logging),errors_b=sum(r['actual_b_called_a'] for r in logging))
    for arm,idx in zip(ARMS,(np.arange(2*n),np.concatenate(random_order))):
        dataset=lgb.Dataset(x[idx],label=y,init_score=margin[idx],group=np.full(n,2))
        model=lgb.train(params,dataset,num_boost_round=85)
        model.save_model(str(ROOT/'models'/arm/(tag+'.txt')))
        adj=model.predict(x,raw_score=True,num_threads=3)
        out[arm+'_center']=float(adj.mean())
        ratio=np.vstack(quality[arm])
        for i,key in enumerate(('packets','bytes')):
            for quant in (50,90,100):
                out[f'{arm}_{key}_p{quant}']=float(np.percentile(ratio[:,i],quant))
    return out


def main(reuse=False):
    prior={}
    if reuse:
        with (ROOT/'training.csv').open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                for key in ('a','b','pairs'):
                    row[key]=int(row[key])
                prior[row['a'],row['b']]=row
    p=protocol()
    for arm in ARMS:
        (ROOT/'models'/arm).mkdir(exist_ok=True,parents=True)
    (ROOT/'pairs').mkdir(exist_ok=True)
    sources=[Source(part) for part in ('train','trainplus')]
    valid=read(CACHE/'valid','ix')
    assert not len(np.intersect1d(sources[0].data.ix,sources[1].data.ix))
    assert all(not len(np.intersect1d(s.data.ix,valid)) for s in sources)
    all_edges=sorted(set(tuple(e) for v in p['edges'].values() for e in v))
    extra=[Source(name) for name in ('spare','archive')]
    support=sum(np.bincount(s.data.y,minlength=53) for s in sources)
    rare={c for c in set(sum(p['cohorts'].values(),[])) if support[c]<200}
    records=[]
    skipped=[]
    for i,(a,b) in enumerate(all_edges):
        include_extra=a in rare or b in rare
        if not include_extra and (a,b) in prior:
            record=prior[a,b]
        else:
            record=fit_one(sources+extra if include_extra else sources,a,b)
        (records if record['pairs'] >= 2 else skipped).append(record)
        if i%10==0:
            print(f'{i+1}/{len(all_edges)} edges, {sum(r["pairs"] for r in records)} pairs',flush=True)
    table('training.csv',records)
    dump('unmatched.json',skipped)
    for family,weak in p['cohorts'].items():
        allowed={tuple(e) for e in p['edges'][family]}
        trained={c for row in records if (row['a'],row['b']) in allowed for c in (row['a'],row['b'])}
        assert set(weak)<=trained,(family,set(weak)-trained)
    print('Completed',len(records),'edges',flush=True)


if __name__=='__main__':
    if '--protocol' in sys.argv[1:]:
        protocol()
    else:
        main('--reuse-existing' in sys.argv[1:])
