"""Reconcile competing packet-based margin estimates on a four-service shortlist."""
from shared import *
from duels import features
import lightgbm as lgb
from itertools import combinations

EDGES=list(combinations(range(4),2))

def shortlist(part,subset=None):
    root=P/'cache'/part;z=read(root,'score');rows=[];ranking=[];gaps=[]
    for lo in range(0,len(z) if subset is None else len(subset),8192):
        ix=slice(lo,lo+8192) if subset is None else subset[lo:lo+8192]
        sub=z[ix];order=np.argsort(-sub,kind='stable')[:,:4]
        val=np.take_along_axis(sub,order,axis=1);val-=val[:,:1]
        use=val[:,1]>-8
        rows.append(lo+np.flatnonzero(use) if subset is None else ix[use]);ranking.append(order[use].astype('u1'));gaps.append(val[use])
    return np.concatenate(rows),np.concatenate(ranking),np.concatenate(gaps)

def exposed(part,subset=None):
    rows,ids,base=shortlist(part,subset);n=len(rows);loc=[];col=[];keys=[];orient=[]
    for e,(a,b) in enumerate(EDGES):
        use=(base[:,b]>-11);ii=np.flatnonzero(use)
        x,y=ids[ii,a].astype('i4'),ids[ii,b].astype('i4')
        loc.append(ii);col.append(np.full(len(ii),e,'u1'))
        keys.append(np.minimum(x,y)*53+np.maximum(x,y));orient.append(np.where(x<y,1,-1).astype('i1'))
    keys=np.concatenate(keys);order=np.argsort(keys,kind='stable')
    sk=keys[order];begin=np.searchsorted(sk,np.arange(53*53+1))
    return rows,ids,base,np.concatenate(loc)[order],np.concatenate(col)[order],np.concatenate(orient)[order],begin

def extra(z,indices,which,orientation):
    # Rank of each candidate, margin of third-party contenders and global
    # confidence change whether an observed packet pattern favours this edge.
    pair=np.array(EDGES,'i4')[which];left,right=pair.T;ix=np.arange(len(left))
    ri=np.where(orientation>0,left,right);rj=np.where(orientation>0,right,left)
    return np.column_stack([ri,rj,z[indices],z[indices,ri],z[indices,rj]])

def fit(kind):
    dst=P/'runs'/('fold_'+kind);dst.mkdir(exist_ok=True)
    rows,ids,z,loc,col,ori,beg=exposed('train');y=read(P/'cache/train','y')
    basewrong=ids[:,0]!=y[rows];weights=[]
    for k in range(53*53):
        ix=loc[beg[k]:beg[k+1]]
        if len(ix)<220:continue
        i,j=divmod(k,53);yy=y[rows[ix]]
        n1=(yy==i).sum();n2=(yy==j).sum()
        if min(n1,n2)<80:continue
        score=np.sum(basewrong[ix]&((yy==i)|(yy==j)))
        weights.append((int(score),k))
    models=[];rng=np.random.default_rng(99041)
    for weight,k in sorted(weights,reverse=True)[:145]:
        i,j=divmod(k,53);a=np.arange(beg[k],beg[k+1]);ix=loc[a];yy=y[rows[ix]]
        a=a[(yy==i)|(yy==j)]
        if len(a)>115000:a=np.sort(rng.choice(a,115000,replace=False))
        ix=loc[a];glob=rows[ix];y1=y[glob]==i
        x=features('train',glob,i,j,kind)
        x=np.column_stack([x,extra(z,ix,col[a],ori[a])]).astype('f4')
        ds=lgb.Dataset(x,label=y1.astype('i4'),init_score=x[:,0].astype('f8'))
        net=lgb.train(dict(objective='binary',num_leaves=23,min_data_in_leaf=max(23,min(130,len(ix)//130)),
            max_bin=95,num_threads=2,learning_rate=.048,feature_fraction=.69,bagging_fraction=.83,bagging_freq=1,
            verbosity=-1,force_col_wise=True,seed=9449),ds,num_boost_round=195)
        net.save_model(str(dst/f'{k}.txt'));models.append(dict(key=k,n=len(ix),minor=int(min(y1.sum(),(~y1).sum()))))
    pieces=edge_scores('valid',kind,models)
    root=P/'cache/valid';base=read(root,'score').argmax(1);truth=read(root,'y');opts=[]
    for rule in ['closest','all','attenuate']:
        for reg in [.15,1.,4.]:
            delta=solve(pieces,rule,reg)
            for w in [.5,.85,1.2,1.6]:
                p=apply_delta(base,pieces,delta,w)
                m=measure(truth,p);opts.append(dict(rule=rule,reg=reg,w=w,acc=m['accuracy'],f1=m['macro_f1']))
    best=max(opts,key=lambda a:a['acc']);ref=measure(truth,base)
    fair=max([v for v in opts if v['acc']>=ref['accuracy']] or opts,key=lambda a:a['f1'])
    dump(dst/'lock.json',dict(models=models,choice=best,balanced=fair,options=opts));print(kind,len(models),best,fair,flush=True)

def edge_scores(part,kind,models,feature_kind=None):
    dst=P/'runs'/('fold_'+kind);rows,ids,z,loc,col,ori,beg=exposed(part);n=len(rows)
    delta=np.zeros((n,6),'f4');reli=np.zeros((n,6),'f4')
    for model in models:
        k=model['key'];i,j=divmod(k,53);net=lgb.Booster(model_file=str(dst/f'{k}.txt'))
        for lo in range(beg[k],beg[k+1],8192):
            a=np.arange(lo,min(beg[k+1],lo+8192));ix=loc[a];cc=col[a];sign=ori[a]
            f=features(part,rows[ix],i,j,feature_kind or kind);x=np.column_stack([f,extra(z,ix,cc,sign)]).astype('f4')
            delta[ix,cc]=sign*net.predict(x,raw_score=True,num_threads=2)
            reli[ix,cc]=model['minor']/(model['minor']+120)
    return rows,ids,z,delta,reli

def solve(pieces,rule,reg):
    rows,ids,z,delta,reli=pieces;n=len(rows);out=np.empty_like(z)
    for lo in range(0,n,20000):
        sl=slice(lo,min(n,lo+20000));zz=z[sl];size=len(zz);mat=np.broadcast_to(np.eye(4,dtype='f4')*reg,(size,4,4)).copy()
        target=np.zeros((size,4),'f4')
        for k,(a,b) in enumerate(EDGES):
            weight=reli[sl,k]
            if rule=='closest':weight=weight*np.exp(zz[:,b].clip(-12,0)*.5)
            if rule=='attenuate':weight=weight/(1+.25*np.abs(zz[:,a]-zz[:,b]))
            v=delta[sl,k].clip(-10,10)*weight;target[:,a]+=v;target[:,b]-=v
            mat[:,a,a]+=weight;mat[:,b,b]+=weight;mat[:,a,b]-=weight;mat[:,b,a]-=weight
        out[sl]=np.linalg.solve(mat,target[:,:,None]).squeeze(2)
    return out

def apply_delta(base,pieces,delta,w):
    rows,ids,z,*_=pieces;p=base.copy();p[rows]=ids[np.arange(len(rows)),(z+w*delta).argmax(1)]
    return p

def apply(part,kind):
    kind,_,variant=kind.partition('-');cfg=json.loads((P/'runs'/('fold_'+kind)/'lock.json').read_text())
    opt=cfg['balanced' if variant=='balanced' else 'choice'];pieces=edge_scores(part,kind,cfg['models'],cfg.get('feature_kind'))
    z=read(P/'cache'/part,'score');return apply_delta(z.argmax(1),pieces,solve(pieces,opt['rule'],opt['reg']),opt['w'])

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for kind in sys.argv[1:]:fit(kind)
