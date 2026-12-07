"""Adapt service prevalence with only preceding days' unlabeled observations."""
from shared import *
from sequence import source
from graph_scan import scan
from chron_model import DEV,FUTURE,OUT
from scipy.special import logsumexp

DEST=P/'causal_prior';DEST.mkdir(exist_ok=True)
def service_scores(part):
    d=P/'cache'/part;scan(part,'aligned');z=read(d,'score');dc=read(d,'graph_aligned_choice')
    vals=[]
    for lo in range(0,len(z),8192):
        sl=slice(lo,lo+8192);v=z[sl].copy();ids=np.argsort(-v,kind='stable')[:,:4]
        g=np.take_along_axis(v,ids,1);q=g+dc[sl];q+=logsumexp(g,1,keepdims=True)-logsumexp(q,1,keepdims=True)
        np.put_along_axis(v,ids,q,1)
        # The calibrated graph always selects among the original top four.
        best=ids[np.arange(len(v)),q.argmax(1)];v[np.arange(len(v)),best]=np.maximum(v.max(1)+1.e-5,v[np.arange(len(v)),best])
        vals.append(v)
    return np.concatenate(vals)

def load_mixed(part):
    d=P/'cache'/part;z=service_scores(part);day=read(folder('test'),'day') if part=='test' else read(d,'day')
    ix,x,s,_=source(part);strata=[]
    for lo in range(0,len(ix),8192):
        xx=x[ix[lo:lo+8192]];length=(xx[:,1]!=0).sum(1)
        strata.append(np.digitize(length,[16,24,30])*2+(np.sum(xx[:,1]<0,1)>np.sum(xx[:,1]>0,1)))
    return z,np.asarray(day),np.concatenate(strata),read(d,'y')

def load_chron(name,mo):
    ck=torch.load(OUT/(name+'.pt'),weights_only=True)
    with np.load(OUT/f'{name}_{mo}.npz') as dd:z=dd['raw'].astype('f4')-ck['choice']['tilt']*ck['lp'].numpy()
    tok=read(OUT/mo,'tok')[:,:,0];length=(tok!=0).sum(1);server=(tok>1501).sum(1)
    return z,np.asarray(read(OUT/mo,'day')),np.digitize(length,[16,24,30])*2+(server>length-server),read(OUT/mo,'y')

def obs(z):
    v=np.partition(z,-2,axis=1)[:,-2:];gap=v[:,1]-v[:,0]
    return z.argmax(1)*3+np.digitize(gap,[1.5,5.])

def fit(src):
    z,day,st,y=src;o=obs(z);banks=[]
    def table(ok):
        cm=np.bincount(o[ok]*53+y[ok],minlength=159*53).reshape(159,53)
        ycount=cm.sum(0);prior=(ycount+1)/(ycount.sum()+53)
        return cm,prior
    allrows=np.ones(len(y),bool);overall,p=table(allrows)
    # The same high/low-confidence observations regularize thin local strata.
    l=(overall+.15)/(overall.sum(0,keepdims=True)+159*.15)
    for j in [-1,*range(8)]:
        c,pr=table(allrows if j==-1 else (st==j))
        lk=(c+50*l)/(c.sum(0,keepdims=True)+50);banks.append((pr,lk))
    return banks

def posterior(count,prior,like,strength):
    if not count.sum():return prior
    target=prior.copy()
    for _ in range(16):
        joint=like*target[None,:];post=joint/np.maximum(1.e-14,joint.sum(1,keepdims=True))
        target=(count@post+strength*prior)/(count.sum()+strength)
    return target

def changes(dates,st,observable,banks):
    days=np.unique(dates);code=np.searchsorted(days,dates);daily=np.bincount(
        (code*8+st)*159+observable,minlength=len(days)*8*159).reshape(-1,8,159)
    out={}
    for window in [1,7,21]:
        for strength in [100,650]:
            global_adj=np.zeros((len(days),53),'f4');local=np.zeros((len(days),8,53),'f4')
            for j,d in enumerate(days):
                counts=daily[(days<d)&(days>=d-window)].sum(0)
                prior,lk=banks[0];post=posterior(counts.sum(0),prior,lk,strength)
                g=np.log(post/prior).clip(-2.3,2.3);global_adj[j]=g
                for k,(p,like) in enumerate(banks[1:]):
                    # The global estimate is the base measure for each length
                    # stratum; the conditional fit refines it only when supported.
                    base=p*np.exp(g);base/=base.sum()
                    localpost=posterior(counts[k],base,like,strength)
                    local[j,k]=np.log(localpost/p).clip(-2.3,2.3)
            out[window,strength,'global']=global_adj;out[window,strength,'conditional']=local
    return days,out

def choose(target,banks,history=None,locks=None):
    z,day,st,y=target;v=obs(z)
    if history is not None:
        oz,od,os,_=history
        hd=np.r_[od,day];hs=np.r_[os,st];ob=np.r_[obs(oz),v]
    else:hd,hs,ob=day,st,v
    days,deltas=changes(hd,hs,ob,banks);di=np.searchsorted(days,day);results={};preds={}
    for (window,strength,mode),dv in deltas.items():
        if locks and (locks[mode]['window']!=window or locks[mode]['strength']!=strength):continue
        for w in ([locks[mode]['w']] if locks else [.4,.85,1.3]):
            p=np.empty(len(y),'u1')
            for lo in range(0,len(y),8192):
                sl=slice(lo,lo+8192);a=dv[di[sl]] if mode=='global' else dv[di[sl],st[sl]]
                p[sl]=(z[sl]+w*a).argmax(1)
            metric=measure(y,p);r=dict(window=window,strength=strength,w=w,acc=metric['accuracy'],f1=metric['macro_f1'])
            if mode not in results or r['f1']>results[mode]['f1']:
                results[mode]=r;preds[mode]=p
    return results,preds

def chronological(name):
    past=load_chron(name,DEV[0]);banks=fit(past)
    val=load_chron(name,DEV[1]);opt,_=choose(val,banks,past)
    dump(DEST/(name+'_lock.json'),opt);hist=val;out={}
    for mo in FUTURE:
        data=load_chron(name,mo);r,ps=choose(data,banks,hist,opt);z,day,st,y=data
        base=z.argmax(1);m=measure(y,base);r['fixed']=dict(acc=m['accuracy'],f1=m['macro_f1']);out[mo]=r
        np.savez(DEST/f'{name}_{mo}.npz',y=y,day=day,base=base.astype('u1'),**ps)
        hist=data
    dump(DEST/(name+'_forward.json'),out);print(name,opt,out,flush=True)

def mixed(part):
    src=load_mixed('trainplus');banks=fit(src);del src
    lock=DEST/'mixed_lock.json'
    if part=='valid':
        res,_=choose(load_mixed(part),banks);dump(lock,res);print('daily prior development',res,flush=True)
    else:
        cfg=json.loads(lock.read_text());data=load_mixed(part);res,ps=choose(data,banks,locks=cfg)
        inspect=local_evaluation().inspect
        for name,p in ps.items():np.save(P/'cache'/part/('daily_'+name+'_pred.npy'),p);inspect(part,'daily_'+name,p)
        dump(DEST/('mixed_'+part+'.json'),res)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:
            if '_1973' in name:chronological(name)
            else:mixed(name)
