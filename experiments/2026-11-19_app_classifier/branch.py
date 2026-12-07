"""Compress the tree's changes to the frozen packet/flow CNN's decisions."""
from models import *
from pathlib import Path
import hashlib,json
C=53
def tail_features(x,s):
    size=x[:,2];direction=x[:,1];parts=[]
    bins=np.searchsorted([16,32,64,128,256,512,1025],size,side="right")
    for j,sign in enumerate((1,-1)):
        active=direction==sign; count=active.sum(1); packets=s[:,2+j]; unseen=np.maximum(0,packets-count)
        prefix_bytes=(size*active).sum(1)
        # Wire byte counters and PPI payload use different byte conventions. This is a contrast, not an exact suffix byte counter.
        contrast=s[:,j]-prefix_bytes
        hist=np.column_stack([((bins==i)&active).sum(1) for i in range(8)])
        diff=s[:,4+8*j:12+8*j]-hist
        parts.extend([np.log1p(unseen)[:,None]/8,(count/np.maximum(packets,1))[:,None],
            np.log1p(np.maximum(0,contrast))[:,None]/14,(np.log1p(np.maximum(0,contrast)/(1+unseen))/10)[:,None],
            np.sign(diff)*np.log1p(abs(diff))/8])
    return np.column_stack(parts).astype('f4')
@torch.inference_mode()
def branch_features(net,x,s):
    xt=torch.from_numpy(np.ascontiguousarray(x,dtype="f4"))
    meta=torch.from_numpy(stats69(s,'with_ipt'))
    h=net.base.features(xt)
    joint=torch.cat([net.packet(h),net.metadata(meta)],1)
    z=net.base.head(h)+net.residual(joint)
    f=np.column_stack([joint.numpy(),tail_features(x,s),meta.numpy()])
    return z.numpy(),f.astype('f4')
def run(part,t):
    from motifs import pattern
    cache=HERE/'cache'/part
    if part in ("adapt","valid"):
        cache.mkdir(exist_ok=True)
        d=DATA/"selection"; x=np.load(d/"X.npy",mmap_mode="r");y=np.load(d/"y.npy",mmap_mode="r")
        rng=np.random.default_rng(3017 if part=="adapt" else 3018)
        # Group disjoint even when a sequence appears repeatedly in the internal development population.
        mask=np.concatenate([pattern(x[i:i+16384])%5<3 for i in range(0,len(x),16384)])
        pool=np.flatnonzero(mask if part=="adapt" else ~mask)
        if part=="adapt":
            support=np.bincount(y[pool],minlength=53)
            np.save(cache/"eligible_prior.npy",support)
            ids=np.unique(np.r_[rng.choice(pool,150000,replace=False),np.concatenate([rng.choice(u,min(len(u),650),replace=False) for c in range(53) if len(u:=pool[y[pool]==c])])])
        else:ids=np.sort(rng.choice(pool,240000,replace=False))
        np.save(cache/"ix.npy",ids);np.save(cache/"y.npy",y[ids]);np.save(cache/"id.npy",np.load(d/"id.npy",mmap_mode="r")[ids])
    else:
        d=DATA/part;ids=np.load(cache/"ix.npy")
    x=np.load(d/'X.npy',mmap_mode='r');s=np.load(d/'s.npy',mmap_mode='r');files={}
    for i in range(0,len(ids),768):
        ix=ids[i:i+768];xx=x[ix].astype('f4');ss=s[ix];n,f=branch_features(t.cnn,xx,ss)
        b=t.bias[np.searchsorted(t.bounds,(xx[:,1]!=0).sum(1))].astype('f4')
        base=n+b;data=dict(n=base,bf=f)
        if part in ("adapt","valid"):
            import xgboost as xgb
            tree=t.tree.predict(xgb.DMatrix(stats69(ss,'with_ipt'),nthread=2),output_margin=True)
            data['z']=((1-t.weight)*n+t.weight*tree+b).astype('f4')
        for k,v in data.items():
            if k not in files:files[k]=np.lib.format.open_memmap(cache/(k+'.npy'),mode="w+",dtype='f4',shape=(len(ids),v.shape[1]))
            files[k][i:i+len(ix)]=v
    for a in files.values():a.flush()
    (cache/'branch_ready.json').write_text(json.dumps(dict(rows=len(ids),id_sha256=hashlib.sha256(np.load(cache/'id.npy').tobytes()).hexdigest())))
    print(part,len(ids),flush=True)
if __name__=='__main__':
    setup(3);t=Predictor("whole_flow_with_ipt",version="new")
    for p in sys.argv[1:]:run(p,t)
