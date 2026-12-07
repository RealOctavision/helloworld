"""Two train-only Hangouts vs rival scores; fixed weights and direction thresholds."""
from hcore import *
from sklearn.ensemble import HistGradientBoostingClassifier
from itertools import product
import joblib
from threadpoolctl import threadpool_limits

NEGQ=(0.005,0.03,0.1,0.22)
POSQ=(0.35,0.65,0.85,0.97)
GAPS=(0.5,1.2,2.4)
PROTECT=(0.5,1.5,3.)
KINDS=("suffix","retrieval")


def phase(x,lo,hi):
    d=x[:,1,lo:hi].astype("f4");valid=d!=0
    s=x[:,2,lo:hi].astype("f4")*valid/1500
    t=np.log1p(np.maximum(x[:,0,lo:hi].astype("f4"),0))*valid/8
    cols=[d,s*d,t]
    ag=[]
    for sign in (-1,1):
        mask=d==sign
        dec=mask.sum(1).clip(1)
        a=[mask.sum(1), (s*mask).sum(1), (t*mask).sum(1), (t*mask).max(1),
           ((s>=.78)&mask).sum(1), ((s<=.12)&mask).sum(1), (s*mask).sum(1)/dec, (t*mask).sum(1)/dec]
        order=np.argsort(~mask,kind="stable",axis=1)[:,:5]
        cols.extend([np.take_along_axis(s*mask,order,axis=1),np.take_along_axis(t*mask,order,axis=1)])
        ag.extend(a)
    flips=(valid[:,1:]&valid[:,:-1]&(d[:,1:]!=d[:,:-1])).sum(1)
    ag.append(flips);g=np.column_stack(ag).astype("f4")
    return np.column_stack([*cols,g]).astype("f4"),g


def views(x):
    a,summary1=phase(x,0,10);b,summary2=phase(x,10,30)
    c=np.column_stack([b,summary1,summary2-2*summary1,(summary2+.5)/(summary1+.5)]).astype("f4")
    # Temporal resampling-independent per-five-packet summaries and simplified distance space.
    blocks=[]
    for lo in range(0,30,5):
        d=x[:,1,lo:lo+5];v=x[:,2,lo:lo+5]/1500;t=np.log1p(np.maximum(x[:,0,lo:lo+5],0))/8
        for sign in (-1,1):
            mask=d==sign
            blocks.extend([mask.sum(1)/5,(v*mask).sum(1)/5,(t*mask).sum(1)/5,((v>=.8)&mask).sum(1)/5])
    near=np.column_stack([*blocks,x[:,1]*x[:,2]/1500]).astype("f4")
    return a,c,near


def score_arrays(models,kind,x):
    a,b,k=views(x)
    if kind=="suffix":
        sc=[]
        for net,f in zip(models["trees"],(a,b)):
            p=np.log(net.predict_proba(f).clip(1e-9))
            sc.append(p[:,:1]-p[:,1:])
        return (sc[1]+0.5*(sc[1]-sc[0])).astype("f4")
    k=np.clip((k-models["mu"])/models["sd"],-7,7)
    dist=[]
    for idx in models["indices"]:
        ds=idx.query(k,k=5,workers=1)[0].mean(1)
        dist.append(np.log(.05+ds))
    distances=np.column_stack(dist)
    return (distances[:,1:]-distances[:,:1]).astype("f4")


def fit(seed):
    d=load(HERE/f"data/train{seed}.npz")
    use=~d["scale"];y=group(d["y"]);m=d["month"];a,b,k=views(d["X"][use]);ty=y[use];mo=m[use]
    w=np.zeros(len(ty))
    for month in np.unique(mo):
        for g in range(5):
            ix=(mo==month)&(ty==g);w[ix]=len(ty)/(len(np.unique(mo))*5*ix.sum())
    pair={}
    trees=[]
    for arr in (a,b):
        net=HistGradientBoostingClassifier(max_iter=100,learning_rate=.08,max_leaf_nodes=23,min_samples_leaf=20,
                                          max_bins=63,l2_regularization=2.,random_state=seed,early_stopping=False)
        net.fit(arr,ty,sample_weight=w);trees.append(net)
    pair["suffix"]={"trees":trees}
    rng=np.random.default_rng(seed+63442)
    chosen=[rng.permutation(np.flatnonzero(ty==g))[:2400] for g in range(5)]
    common=k[np.concatenate(chosen)];mu=common.mean(0);sd=np.maximum(common.std(0),.08)
    pair["retrieval"]={"mu":mu,"sd":sd,"indices":[cKDTree(np.clip((k[ix]-mu)/sd,-7,7),leafsize=32)
                                                     for ix in chosen]}
    for kind,model in pair.items():
        scores=score_arrays(model,kind,d["X"][d["scale"]&(y==0)])
        model["veto"]={v:np.quantile(scores,v,axis=0).astype("f4") for v in NEGQ}
        model["rescue"]={v:np.quantile(scores,v,axis=0).astype("f4") for v in POSQ}
        path=HERE/f"{kind}_{seed}.joblib";joblib.dump(model,path,compress=3)
        print("trained",kind,seed,len(ty),len(scores),flush=True)
    return pair


def make_features(q,x,estimator,kind):
    raw,rival,margin=basics(q);g=group(rival)-1;assert g.min()>=0
    route=margin>=-max(GAPS)-1e-6
    z=np.zeros(len(x),dtype="f4")
    if route.any():
        s=score_arrays(estimator,kind,x[route])
        z[route]=s[np.arange(route.sum()),g[route]]
    return raw,rival,margin,g,z,route


def rules():
    for kind in KINDS:
        for v,pos,gap,hi,restricted in product(NEGQ,POSQ,GAPS,PROTECT,(False,True)):
            yield dict(kind=kind,veto=v,rescue=pos,gap=gap,protect=hi,rivals_only=restricted)
        # Separate one-sided controls lock the role of veto vs recovery.
        for v,hi in product(NEGQ,PROTECT):
            yield dict(kind=kind,veto=v,rescue=None,gap=.5,protect=hi,rivals_only=False)
        for pos,gap in product(POSQ,GAPS):
            yield dict(kind=kind,veto=None,rescue=pos,gap=gap,protect=1.5,rivals_only=False)


def alert(feat,estimator,cfg):
    raw,r,margin,g,z,route=feat
    old=raw==H
    allow=(g<3) if cfg["rivals_only"] else np.ones(len(r),dtype=bool)
    remove=np.zeros_like(old) if cfg["veto"] is None else old&allow&(margin<cfg["protect"])&(z<estimator["veto"][cfg["veto"]][g])
    add=np.zeros_like(old) if cfg["rescue"] is None else (~old)&allow&(margin>=-cfg["gap"])&(z>=estimator["rescue"][cfg["rescue"]][g])
    assert not (add&~route).any()
    return (old&~remove)|add


def spec_key(d):return json.dumps(d,sort_keys=True,separators=(",",":"))


if __name__=="__main__":
    p.core.setup(1)
    with threadpool_limits(limits=1):
        for seed in SEEDS:fit(seed)
