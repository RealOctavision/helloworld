"""Select training-only domain subtypes by their excess confusion and marginalize at test time."""
from shared import *
from duels import features,gate
from scipy.special import logsumexp
import lightgbm as lgb

def targets(y,sign,hostname,visible_wrong,rule,limit):
    out=np.empty(len(y),'i4');parents=[];logp=[]
    rng=np.random.default_rng(87455)
    for p,label in enumerate(sign):
        rows=np.flatnonzero(y==label);keys,rev,n=np.unique(hostname[rows],return_inverse=True,return_counts=True)
        misses=np.bincount(rev,weights=visible_wrong[rows],minlength=len(n))
        prob=misses.sum()/max(1,n.sum())
        gain=(misses+3*prob)/(n+3)-prob
        scale=n if rule=='frequent' else np.maximum(0,gain)*n/np.sqrt(np.maximum(1,n)**.33)
        which=np.argsort(-scale,kind='stable')
        tops=which[(n[which]>=100)&(scale[which]>0)][:limit] if rule!='flat' else []
        fine=np.zeros(len(rows),'i4')
        for j,k in enumerate(tops,1):fine[rev==k]=j
        if rule=='shuffle':rng.shuffle(fine)
        counts=np.bincount(fine,minlength=len(tops)+1)+.5
        out[rows]=fine+len(parents);parents.extend([p]*len(counts));logp.extend(np.log(counts/counts.sum()))
    return out,np.array(parents,'i4'),np.array(logp,'f4')

def fit(rule,kind='aligned',large=False):
    name=kind+'_'+rule+('_large' if large else '')
    dest=P/'runs'/('sub_'+name);dest.mkdir(exist_ok=True)
    sets=['train','mined'] if large else ['train'];info=[]
    for part in sets:
        kk,b,g=gate(part);root=P/'cache'/part;y=read(root,'y')
        info.append((part,kk,b,g,y,read(root,'subtype')))
    defs=[];va=P/'cache/valid';vkey,base,vgap=gate('valid');yv=read(va,'y')
    change=np.zeros(len(yv),'f4');direction=np.zeros(len(yv),'i1')
    # All three unordered edges are fixed by the original question.
    for i,j in [(min(a,b),max(a,b)) for a,b in zip(GROUP[[0,0,1]],GROUP[[1,2,2]])]:
        k=int(i*53+j);xx=[];labels=[];subs=[];wrong=[];ws=[]
        for part,kk,b,g,y,h in info:
            use=np.flatnonzero((kk==k)&(g<10)&((y==i)|(y==j)))
            if not len(use):continue
            xx.append(features(part,use,i,j,kind));labels.append(y[use]);subs.append(h[use,1])
            wrong.append(y[use]!=b[use])
            if part=='mined':
                rates=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate'])
                ws.append(1/rates[y[use]])
            else:ws.append(np.ones(len(use)))
        # Equal average weight per example from either training source.
        weight=np.concatenate([w/w.mean() for w in ws]);x=np.concatenate(xx);y=np.concatenate(labels)
        target,parent,prior=targets(y,[i,j],np.concatenate(subs),np.concatenate(wrong),rule,6)
        bz=np.column_stack([x[:,0],np.zeros(len(x))]);init=bz[:,parent]+prior
        net=lgb.train(dict(objective='multiclass',num_class=len(parent),num_leaves=23,min_data_in_leaf=65,
            num_threads=2,verbosity=-1,max_bin=95,feature_fraction=.65,bagging_fraction=.87,bagging_freq=1,
            learning_rate=.045,seed=33584,force_col_wise=True),
            lgb.Dataset(x,label=target,init_score=init,weight=weight),num_boost_round=200)
        net.save_model(str(dest/f'{k}.txt'))
        rec=dict(k=k,parent=parent.tolist(),prior=prior.tolist(),count=len(y));defs.append(rec)
        rows=np.flatnonzero((vkey==k)&(vgap<10))
        change[rows]=score_edge(net,rec,features('valid',rows,i,j,kind))
        direction[rows]=np.where(base[rows]==i,1,-1)
    opts=[]
    for w in [0,.3,.6,.9,1.2,1.5]:
        for cut in [1,2,4,8]:
            pred=flip(base,vkey,vgap,direction,change,w,cut);v=measure(yv,pred);opts.append(dict(w=w,cut=cut,acc=v['accuracy'],f1=v['macro_f1']))
    best=max(opts,key=lambda v:v['acc']);dump(dest/'lock.json',dict(choice=best,edges=defs,kind=kind,options=opts));print(name,best,flush=True)

def score_edge(net,rec,x):
    parent=np.asarray(rec['parent']);prior=np.asarray(rec['prior'])
    delta=net.predict(x,raw_score=True,num_threads=2)+prior
    return logsumexp(delta[:,parent==0],axis=1)-logsumexp(delta[:,parent==1],axis=1)

def flip(base,key,gap,d,change,w,cut):
    p=base.copy();keep=(d!=0)&(gap<=cut)&(gap+d*w*change<0)
    p[keep]=key[keep]//53+key[keep]%53-base[keep];return p

def apply(part,name):
    dest=P/'runs'/('sub_'+name);cfg=json.loads((dest/'lock.json').read_text());opt=cfg['choice']
    k,base,gap=gate(part);delta=np.zeros(len(base),'f4');direction=np.zeros(len(base),'i1')
    for rec in cfg['edges']:
        key=rec['k'];i,j=divmod(key,53);net=lgb.Booster(model_file=str(dest/f'{key}.txt'))
        rows=np.flatnonzero((k==key)&(gap<=opt['cut']))
        for lo in range(0,len(rows),8192):
            ix=rows[lo:lo+8192];delta[ix]=score_edge(net,rec,features(part,ix,i,j,cfg['kind']))
            direction[ix]=np.where(base[ix]==i,1,-1)
    return flip(base,k,gap,direction,delta,opt['w'],opt['cut'])

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:
            args=name.split('_');fit(args[1],args[0],len(args)>2)
