"""A fixed cross-service score calibration. Fits never load test labels or test probabilities."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;D=HERE.parents[1]
sys.path.insert(0,str(D/'review'))
import populations as ds
DATA=D/'errors/hangouts53/data';SEEDS=(501,502);MODELS=('teacher_fusion','student447_archived')
OLD=D/'all53/decision/selection.json';N=53;H=ds.TAX.index('google-hangouts')
SHAPES=('diagonal','full')
NAMES=['raw','incumbent']+[f'{form}_{mix}_{t}' for form in SHAPES for mix in (.5,1.) for t in (0.,.25,.5,.75)]
def bits(tag):
    with np.load(DATA/f'{tag}.npz') as z:
        return {k:z[k] for k in ('y','id','weight','day')}
def probs(tag,seed,ids):
    with np.load(DATA/f'{tag}_{seed}.npz') as z:
        np.testing.assert_array_equal(ids,z['id'])
        return {m:z[m] for m in MODELS}
def log(q):return np.log(q.astype('f8').clip(1e-30))
def fit(z,y,w,shape):
    mu=w@z;sd=(w@((z-mu)**2)+.04)**.5;f=(z-mu)/sd
    n=N if shape=='diagonal' else N*N
    def fun(theta):
        mat=theta[:n];bias=theta[n:];a=z+(f*mat if shape=='diagonal' else f@mat.reshape(N,N))+bias
        lse=logsumexp(a,axis=1)
        val=w@(lse-a[np.arange(len(z)),y])+.005*(mat@mat)+.00005*(bias@bias)
        err=np.exp(a-lse[:,None]);err[np.arange(len(z)),y]-=1;err*=w[:,None]
        dm=(f*err).sum(0) if shape=='diagonal' else (f.T@err).ravel()
        return val,np.r_[dm+.01*mat,err.sum(0)+.0001*bias]
    opt=minimize(fun,np.zeros(n+N),jac=True,method='L-BFGS-B',options=dict(maxiter=100,ftol=1e-9,maxls=25))
    assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
    return dict(mu=mu,sd=sd,matrix=opt.x[:n] if shape=='diagonal' else opt.x[:n].reshape(N,N),bias=opt.x[n:],
                iterations=opt.nit,objective=float(opt.fun),success=bool(opt.success))
def residual(z,params):
    f=(z-params['mu'])/params['sd'];a=params['matrix']
    return (f*a if a.ndim==1 else f@a)+params['bias']
def guarded(z,original):
    z=z.copy();z[:,H]=-np.inf
    v=z.argmax(1);v[original==H]=H
    assert np.array_equal(v==H,original==H)
    return v
def predict_all(q,seed,model,names=NAMES):
    inc=ds.read(OLD);prior=np.array(inc['prior']);z=log(q);base=z.argmax(1);loaded={}
    for name in names:
        if name=='raw':yield name,base;continue
        if name=='incumbent':
            cfg=inc['selection'][model]['strict'];assert cfg['preserve']
            yield name,guarded(z+cfg['t']*prior,base);continue
        shape,alpha,t=name.split('_')
        if shape not in loaded:
            with np.load(HERE/f'{seed}_{model}_{shape}.npz') as b:
                loaded[shape]=residual(z,{k:b[k] for k in ('mu','sd','matrix','bias')})
        yield name,guarded(z+float(alpha)*loaded[shape]+float(t)*prior,base)
def score(y,p,w):
    cm=np.bincount(y*N+p,weights=w,minlength=N*N).reshape(N,N);n=cm.sum(1)
    assert np.all(n>0)
    u=cm/n[:,None]
    return dict(natural=(2*np.diag(cm)/(n+cm.sum(0))).mean(),uniform=(2*np.diag(u)/(1+u.sum(0))).mean())
def later_days(epoch_days):
    dates=np.asarray(epoch_days,dtype='datetime64[D]')
    month_start=dates.astype('datetime64[M]').astype('datetime64[D]')
    return (dates-month_start).astype('i8')+1>=20
def splits(tags,d):
    ids=np.concatenate([d[t]['id'] for t in tags]);assert len(np.unique(ids))==len(ids)
    keys=[]
    for t in tags:
        with np.load(DATA/f'{t}.npz') as z:
            keys.append(np.ascontiguousarray(z['X'],dtype='<i4').reshape(-1,90).view('V360').ravel())
    keys=np.concatenate(keys)
    select=np.concatenate([later_days(d[t]['day']) for t in tags])
    train=~select&~np.isin(keys,keys[select])
    ix=np.flatnonzero(train);u=np.unique(keys[ix],return_index=True)[1];train[:]=False;train[ix[u]]=True
    assert not np.intersect1d(keys[train],keys[select]).size
    return train,select
def train():
    assert not (HERE/'lock.json').exists()
    tags=('val202409','val202411');d={t:bits(t) for t in tags}
    train,sel=splits(tags,d);yy=np.concatenate([d[t]['y'] for t in tags]);mm=np.repeat(tags,[len(d[t]['id']) for t in tags])
    ww=np.zeros(len(yy))
    for tag in tags:
        idx=train&(mm==tag);nc=np.bincount(yy[idx],minlength=N);assert nc.min()>0
        ww[idx]=.5/N/nc[yy[idx]]
    np.testing.assert_allclose(ww.sum(),1.)
    rows=[];files={};trace=[]
    for seed in SEEDS:
        scores={t:probs(t,seed,d[t]['id']) for t in tags}
        for model in MODELS:
            z=np.concatenate([scores[t][model] for t in tags])
            for shape in SHAPES:
                out=fit(log(z[train]),yy[train],ww[train],shape)
                target=HERE/f'{seed}_{model}_{shape}.npz'
                np.savez_compressed(target,**{k:out[k] for k in ('matrix','mu','sd','bias')});files[target.name]=ds.sha(target)
                trace.append(dict(model=model,seed=seed,shape=shape,**{k:out[k] for k in ('iterations','success','objective')}))
            for tag in tags:
                ix=later_days(d[tag]['day'])
                for cond,yhat in predict_all(scores[tag][model][ix],seed,model):
                    rows.append(dict(seed=seed,tag=tag,model=model,cond=cond,**score(d[tag]['y'][ix],yhat,d[tag]['weight'][ix])))
    base={(r['tag'],r['seed'],r['model']):r for r in rows if r['cond']=='raw'}
    selections={}
    for mode,floor in [('joint',0.),('trade',-.005)]:
        elig=[]
        for i,name in enumerate(NAMES[1:]):
            dr=[(r,base[r['tag'],r['seed'],r['model']]) for r in rows if r['cond']==name]
            dn=np.array([a['natural']-b['natural'] for a,b in dr]);du=np.array([a['uniform']-b['uniform'] for a,b in dr])
            if dn.min()>0 and du.min()>=floor-1e-12:elig.append((dn.min(),dn.mean(),-i,name))
        selections[mode]=max(elig)[-1] if elig else 'raw'
    ds.csvout(HERE/'dev.csv',rows);ds.csvout(HERE/'optimizer.csv',trace)
    ds.dump(HERE/'lock.json',dict(selected=selections,params=files,fit_n=int(train.sum()),select_n=int(sel.sum()),
        excluded_duplicate=int((~(train|sel)).sum()),design=ds.sha(HERE/'PLAN.md'),code=ds.sha(Path(__file__)),
        incumbent=ds.sha(OLD),dev=ds.sha(HERE/'dev.csv'),
        sources={x.name:ds.sha(x) for t in tags for x in DATA.glob(t+'*.npz')}))
    print('fixed',selections,'rows',train.sum(),sel.sum(),flush=True)
def apply(q,seed,model):
    lk=ds.read(HERE/'lock.json');assert lk['code']==ds.sha(Path(__file__)) and lk['incumbent']==ds.sha(OLD)
    for f,h in lk['params'].items():
        if f.startswith(f'{seed}_{model}_'):assert ds.sha(HERE/f)==h
    names={'incumbent':'incumbent',**lk['selected']};pred=dict(predict_all(q,seed,model,dict.fromkeys(names.values())))
    return {key:pred[n] for key,n in names.items()}
def confirm():
    for tag in ('xs_202504','xs_202505','fresh_s_may'):
        d=bits(tag);rows=[];sv=[];d['cluster']=d['day'];d['classes']=ds.TAX
        for seed in SEEDS:
            q=probs(tag,seed,d['id']);outputs={}
            for model in MODELS:
                for k,yp in dict(raw=q[model].argmax(1),**apply(q[model],seed,model)).items():
                    outputs[model+'__'+k]=yp.astype('i2')
                    s,v=ds.summary(d,yp,np.ones(len(yp),bool))
                    key=dict(pop=tag,model=model,seed=seed,rule=k);rows.append(dict(**key,**s));sv.extend(dict(**key,**a) for a in v)
            np.savez_compressed(HERE/f'{tag}_{seed}.npz',id=d['id'],lock=ds.sha(HERE/'lock.json'),**outputs)
        ds.csvout(HERE/f'{tag}_scores.csv',rows);ds.csvout(HERE/f'{tag}_services.csv',sv)
if __name__=='__main__':
    {'train':train,'confirm':confirm}[sys.argv[1]]()
