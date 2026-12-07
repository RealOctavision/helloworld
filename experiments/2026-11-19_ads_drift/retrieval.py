"""Calibrate cross-date partial-packet matches on a disjoint training fold."""
from shared import *
from sequence import source
from signatures import signature
from graph_scan import scan
from scipy.special import expit
import lightgbm as lgb
import fcntl

ROOT=P/'signature'
# Completed references store the top four service counts per key. Era-specific
# totals include other labels implicitly; use all-era totals for pooled odds
# and a conservative minimum of the two observed halves for stable evidence.
FAMILIES=[(0,5),(5,10),(10,14),(14,18),(18,21),(21,25),(25,29),(29,32),(32,36)]

class Reference:
    def __init__(self):
        cfg=json.loads((ROOT/'ready.json').read_text())
        self.tables=[]
        for j in range(cfg['views']):
            with np.load(ROOT/f'view{j:02}.npz') as z:self.tables.append({k:z[k] for k in z.files})
        lab=read(P/'cache/mined','y');c=np.bincount(lab,minlength=53)+1
        self.prior=np.clip(c/c.sum(),1e-6,1-1e-6)

    def features(self,x,s,ids):
        key,valid=signature(x,s);out=[]
        for lo,hi in FAMILIES:
            evidence=[];stability=[];support=[]
            for j in range(lo,hi):
                tb=self.tables[j];pos=np.searchsorted(tb['key'],key[:,j]).clip(0,len(tb['key'])-1)
                hit=valid[:,j]&(tb['key'][pos]==key[:,j])
                matched=ids[:,:,None]==tb['label'][pos,None,:]
                e=(matched*tb['early'][pos,None,:]).sum(2)
                l=(matched*tb['late'][pos,None,:]).sum(2)
                total=tb['n'][pos,None].astype('f4');prior=self.prior[ids]
                cnt=e+l
                # Shrink a signature toward its reference-corpus service prior.
                ratio=np.log((cnt+9*prior)/(total+9))-np.log(prior)
                ratio=ratio.clip(-5,5)*hit[:,None]
                stable=2*np.minimum(e,l)/(cnt+1)
                both=np.log1p(np.minimum(e,l))*hit[:,None]
                evidence.append(ratio);stability.append(ratio*stable);support.append(both)
            z=np.stack(evidence);g=np.stack(stability);v=np.stack(support)
            out.append(np.stack([z.mean(0),z.max(0),z.min(0),g.mean(0),g.max(0),v.max(0)],2))
        return np.stack(out,2).astype('f2')

def rows_for(part):
    root=P/'cache'/part
    z=read(root,'score');out=[]
    for lo in range(0,len(z),8192):
        a=z[lo:lo+8192];v=np.partition(a,-2,axis=1)[:,-2:]
        out.append(lo+np.flatnonzero(v[:,1]-v[:,0]<14))
    return np.concatenate(out)

def cache(part):
    d=P/'cache'/part;ready=d/'retrieved_ready.json'
    with (d/'retrieval.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if ready.exists():return
        r=Reference();rows=rows_for(part);idx,x,s,e=source(part);b=read(d,'score');stores={}
        for lo in range(0,len(rows),6144):
            take=rows[lo:lo+6144];at=idx[take];q=b[take]
            ids=np.argsort(-q,axis=1,kind='stable')[:,:4]
            f=r.features(x[at],s[at],ids);save_block(stores,d,'retrieved',lo,f,len(rows))
        stores['retrieved'].flush();np.save(d/'retrieved_rows.npy',rows)
        dump(ready,dict(rows=len(rows),groups=len(FAMILIES)))

def design(b,dc,ids,f,mode):
    rel=np.take_along_axis(b,ids,1);rel-=rel[:,:1]
    graph=rel+dc;pieces=[rel,dc,ids]
    if mode!='score':
        cols=[0,1,2] if mode=='pooled' else list(range(6))
        pieces.append(f[:,:,:,cols].reshape(len(b),-1))
    return np.column_stack(pieces).astype('f4'),graph

def dataset(part,mode):
    cache(part);scan(part,'aligned');r=P/'cache'/part
    rows=read(r,'retrieved_rows');z=read(r,'score');cor=read(r,'graph_aligned_choice')
    retrieved=read(r,'retrieved');a=[];base=[];ii=[]
    for start in range(0,len(rows),8192):
        sl=slice(start,start+8192);i=rows[sl];b=z[i];ids=np.argsort(-b,axis=1,kind='stable')[:,:4]
        x,g=design(b,cor[i],ids,retrieved[sl],mode);a.append(x);base.append(g);ii.append(ids.astype('u1'))
    return rows,np.concatenate(a),np.concatenate(base),np.concatenate(ii)

def fit(mode):
    dst=ROOT/('rank_'+mode);rows,x,z,ids=dataset('trainplus',mode);truth=read(P/'cache/trainplus','y')[rows]
    match=ids==truth[:,None];ok=match.any(1)
    data=lgb.Dataset(x[ok],label=match[ok].argmax(1),init_score=z[ok].astype('f8'))
    del x
    opts=dict(objective='multiclass',num_class=4,num_leaves=31,min_data_in_leaf=100,learning_rate=.05,
        max_bin=79,num_threads=2,feature_fraction=.77,bagging_fraction=.85,bagging_freq=1,seed=89854,
        verbosity=-1,force_col_wise=True)
    net=lgb.train(opts,data,num_boost_round=180)
    net.save_model(str(dst.with_suffix('.txt')));del data
    rows,x,z,ids=dataset('valid',mode);truth=read(P/'cache/valid','y');b=read(P/'cache/valid','score').argmax(1)
    opt=[]
    for nt in (50,105,180):
        delta=net.predict(x,raw_score=True,num_threads=2,num_iteration=nt)
        for w in (.3,.6,1.,1.35):
            p=b.copy();p[rows]=ids[np.arange(len(rows)),(z+w*delta).argmax(1)];m=measure(truth,p)
            opt.append(dict(trees=nt,w=w,acc=m['accuracy'],f1=m['macro_f1']))
    best=max(opt,key=lambda v:v['acc'])
    dump(dst.with_suffix('.json'),dict(choice=best,options=opt,reference='mined',training='trainplus'))
    print('retrieval',mode,best,flush=True)

def apply(part,mode):
    root=ROOT/('rank_'+mode);opt=json.loads(root.with_suffix('.json').read_text())['choice']
    net=lgb.Booster(model_file=str(root.with_suffix('.txt')))
    cache(part);scan(part,'aligned');d=P/'cache'/part;rows=read(d,'retrieved_rows');b=read(d,'score')
    cor=read(d,'graph_aligned_choice');rr=read(d,'retrieved');p=b.argmax(1).astype('u1')
    for lo in range(0,len(rows),8192):
        sl=slice(lo,lo+8192);at=rows[sl];v=b[at];ids=np.argsort(-v,axis=1,kind='stable')[:,:4]
        x,z=design(v,cor[at],ids,rr[sl],mode)
        delta=net.predict(x,raw_score=True,num_threads=2,num_iteration=opt['trees'])
        p[at]=ids[np.arange(len(at)),(z+opt['w']*delta).argmax(1)]
    return p

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for mode in sys.argv[1:]:fit(mode)
