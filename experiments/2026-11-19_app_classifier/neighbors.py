"""Within each competing app pair, compare nearby flows' observed and predicted odds."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from models import HERE,DATA
from learn import measure
def arrays(part):
    p=HERE/'cache'/part
    assert (p/'branch_ready.json').exists()
    return {k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['z','bf','y']}
def pairs(z):
    top=np.argpartition(z,-2,axis=1)[:,-2:]
    a=top.min(1);b=top.max(1);i=np.arange(len(a))
    return a*53+b,a,b,np.clip(z[i,a]-z[i,b],-20,20)
def project(train,query):
    parts=[]
    for f,n in [(slice(0,256),8),(slice(256,280),4)]:
        v=train['bf'][:,f];mean=v.mean(0);scale=np.maximum(v.std(0),.02)
        p=PCA(n_components=n,random_state=1953,whiten=True,svd_solver='randomized').fit(np.clip((v[::3]-mean)/scale,-6,6))
        parts.append([np.clip(p.transform(np.clip((d['bf'][:,f]-mean)/scale,-6,6)),-5,5)/np.sqrt(n) for d in (train,query)])
    return [np.column_stack([u[j] for u in parts]) for j in (0,1)]
def corrections(train,query):
    z=train['z']; tz=query['z'];group,a,b,gap=pairs(z);tg,ta,tb,tgap=pairs(tz)
    v,q=project(train,query)
    v=np.column_stack([v,gap/3]);q=np.column_stack([q,tgap/3])
    # Correct the deliberate rare-app oversampling of the reference using its sampling frame.
    prior=np.load(HERE/'cache/adapt/eligible_prior.npy');observed=np.bincount(train['y'],minlength=53)
    w=prior[train['y']]/observed[train['y']];w=w/w.mean()
    y=train['y'];result=np.zeros((len(tg),3),'f4')
    for k in np.unique(tg):
        ii=np.flatnonzero((group==k)&((y==a)|(y==b))); jj=np.flatnonzero(tg==k)
        if len(ii)<12:continue
        idx=cKDTree(v[ii]).query(q[jj],k=min(40,len(ii)),workers=3)[1];rows=ii[idx]
        alpha=np.broadcast_to(w[rows],rows.shape).copy()
        alpha*=40/np.maximum(alpha.sum(1,keepdims=True),1e-9)
        # Count and subtract what this very same classifier already expected in the reference neighborhood.
        actual=(alpha*(y[rows]==a[rows])).sum(1);expected=(alpha*expit(gap[rows])).sum(1)
        raw=np.log((actual+2)/(40-actual+2))
        result[jj,0]=raw-np.log((expected+2)/(40-expected+2))
        result[jj,1]=raw-tgap[jj]
        wa=w[ii]/w[ii].sum();truep=np.sum(wa*(y[ii]==a[ii]));ep=np.sum(wa*expit(gap[ii]))
        result[jj,2]=np.log((truep+.05)/(1.05-truep))-np.log((ep+.05)/(1.05-ep))
    return ta,tb,result
def evaluate(part):
    train=arrays('adapt');query=arrays(part)
    ta,tb,v=corrections(train,query);z=query['z'];y=query['y'];ix=np.arange(len(y))
    names=['neighborhood_odds','ordinary_neighbor','pair_only']
    if part=='valid':
        options={};locked={}
        for j,name in enumerate(names):
            opts=[]
            for gain in [0,.25,.5,1,1.5,2]:
                for tilt in [0,.15,.3]:
                    lp=np.log(np.load(HERE/'cache/adapt/eligible_prior.npy')+1)
                    corrected=z.copy()-tilt*(lp-lp.mean())
                    corrected[ix,ta]+=.5*gain*v[:,j];corrected[ix,tb]-=.5*gain*v[:,j]
                    r=measure(y,corrected.argmax(1));opts.append(dict(gain=gain,tilt=tilt,accuracy=r['accuracy'],macro_f1=r['macro_f1']))
            options[name]=opts;locked[name]={k:max(opts,key=lambda r:r[k]) for k in ['accuracy','macro_f1']}
        (HERE/'runs/neighbor_lock.json').write_text(json.dumps(locked,indent=2));print(locked,flush=True)
    else:
        opts=json.loads((HERE/'runs/neighbor_lock.json').read_text())
        out={};lp=np.log(np.load(HERE/'cache/adapt/eligible_prior.npy')+1)
        for j,name in enumerate(names):
            out[name]={}
            for metric,record in opts[name].items():
                correct=z.copy()-record['tilt']*(lp-lp.mean())
                correct[ix,ta]+=.5*record['gain']*v[:,j];correct[ix,tb]-=.5*record['gain']*v[:,j]
                pred=correct.argmax(1);out[name][metric]=measure(y,pred)
                np.save(HERE/'runs'/f'{name}_{metric}_test.npy',pred.astype('u1'))
        (HERE/'neighbor_test.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=3):evaluate(sys.argv[1])
