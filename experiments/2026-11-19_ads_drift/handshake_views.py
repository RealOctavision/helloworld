"""Test whether rival-specific trust in late packets transfers across calendar months."""
from forward_pairs_data import DIR,MONTHS,month,original_support,signature,read,dump,P
from forward_choices import estimates
from explain_pairs import landmarks
from shared import np,setup,threadpool_limits,measure
from sklearn.ensemble import ExtraTreesClassifier
import joblib,sys
D=P/'handshake_views';D.mkdir(exist_ok=True)
def collect():
    hist=original_support();seen=[]
    for m in MONTHS:
        train=m<'202502';d=month(m,'train' if train else 'valid' if m=='202502' else 'test',True)
        sig=signature(d['x']);foreign=np.unique(np.concatenate(([hist] if not train else [])+seen)) if (not train or seen) else None
        if foreign is None:ids=np.arange(len(sig))
        else:
            j=np.searchsorted(foreign,sig).clip(0,len(foreign)-1);ids=np.flatnonzero(foreign[j]!=sig)
        if train and len(ids)>183000:ids=np.sort(np.random.default_rng(68119+int(m)).choice(ids,183000,False))
        used=np.unique(sig[ids]);seen.append(used)
        assert np.array_equal(used,read(DIR/m,'signature'))
        assert np.array_equal(d['day'][ids],read(DIR/m,'day')) and np.array_equal(d['y'][ids],read(DIR/m,'y'))
        for view in ('all','first8','after8'):
            path=D/(m+'_'+view+'.npy')
            if path.exists():continue
            chunks=[]
            for j in range(0,len(ids),4096):
                ix=ids[j:j+4096];x=d['x'][ix].copy();s=d['s'][ix]
                if view=='first8':x[:,:,8:]=0
                elif view=='after8':x[:,:,:8]=0
                f=landmarks(x,s)[0];chunks.append(np.column_stack([f,np.log1p(s.clip(min=0))]).clip(-65000,65000).astype('f2'))
            np.save(path,np.concatenate(chunks))
        print('past packet views',m,len(ids),flush=True)
def models():
    fields=('all','first8','after8')
    for view in fields:
        path=D/(view+'.joblib')
        if not path.exists():
            f=np.concatenate([np.load(D/(m+'_'+view+'.npy')) for m in MONTHS[:2]]);y=np.concatenate([read(DIR/m,'y') for m in MONTHS[:2]])
            model=ExtraTreesClassifier(n_estimators=48,max_depth=24,min_samples_leaf=6,max_features=.32,bootstrap=True,max_samples=62000,n_jobs=2,random_state=87842).fit(f,y)
            joblib.dump(model,path,compress=1)
        else:model=joblib.load(path)
        for m in MONTHS[2:]:
            file=D/(m+'_'+view+'_pred.npy')
            if file.exists():continue
            f=np.load(D/(m+'_'+view+'.npy'),mmap_mode='r');prob=np.zeros((len(f),53),'f4')
            for j in range(0,len(f),4096):prob[j:j+4096,model.classes_]=model.predict_proba(f[j:j+4096])
            np.save(file,prob)
        print('past packet model done',view,flush=True)
def rows(m):
    orig=read(DIR/m,'score');top=np.argsort(-orig,axis=1,kind='stable')[:,:4]
    prior=np.take_along_axis(orig,top,1);prior-=prior[:,:1]
    args=[]
    for view in ('all','first8','after8'):
        p=np.load(D/(m+'_'+view+'_pred.npy'),mmap_mode='r');p=np.log(np.take_along_axis(p,top,1).clip(.001));args.append(p-p[:,:1])
    return top,prior,*args
def fit_gate(top,base,early,late,y,shrink):
    # Choose mixing on a historical month's natural cases, partially pool sparse rival pairs.
    n=len(top);rank=top[:,:2];key=np.minimum(*rank.T)*53+np.maximum(*rank.T)
    grid=np.array([0.,.25,.5,.75,1.]);right=[]
    for w in grid:
        sc=base+.65*((1-w)*early+w*late);p=top[np.arange(n),sc.argmax(1)]
        right.append(np.bincount(key,weights=(p==y),minlength=2809))
    num=np.array(right).T;all_n=np.bincount(key,minlength=2809);global_rate=num.sum(0)/max(1,all_n.sum())
    return grid[(num+shrink*global_rate).argmax(1)].astype('f4')
def inference(t,b,early,late,scale,coeff):
    key=np.minimum(t[:,0],t[:,1])*53+np.maximum(t[:,0],t[:,1]);w=coeff[key,None] if np.ndim(coeff) else coeff
    return t[np.arange(len(t)),(b+scale*((1-w)*early+w*late)).argmax(1)]
def evaluate():
    m=MONTHS[2];t,b,allp,early,late=rows(m);y=read(DIR/m,'y')
    di=np.unique(read(DIR/m,'day'),return_inverse=True)[1];k=di%2;opts=[];modes=('baseline','full','early','late','uniform','pair')
    for mode in modes:
        options=[]
        for shrink in ([50,250,1000] if mode=='pair' else [0]):
            for scale in ([0] if mode=='baseline' else [.2,.45,.65,.9,1.2]):
                p=np.zeros(len(y),'u1')
                for fold in (0,1):
                    tr=k!=fold;test=~tr;alpha=fit_gate(t[tr],b[tr],early[tr],late[tr],y[tr],shrink) if mode=='pair' else {'baseline':0,'full':0,'early':0,'late':1,'uniform':.5}[mode]
                    p[test]=inference(t[test],b[test],(allp if mode=='full' else early)[test],late[test],scale,alpha)
                met=measure(y,p);options.append(dict(mode=mode,shrink=shrink,scale=scale,acc=met['accuracy'],f1=met['macro_f1']))
        opts.append(max(options,key=lambda q:(q['acc'],q['f1'])))
    g={q['mode']:fit_gate(t,b,early,late,y,q['shrink']) for q in opts if q['mode']=='pair'}
    dump(D/'lock.json',dict(training=MONTHS[:2],validation=MONTHS[2],inner_split='two calendar-day groups',choices=opts,weights=g))
    out={}
    for m in MONTHS[3:]:
        t,b,allp,early,late=rows(m);y=read(DIR/m,'y');day=read(DIR/m,'day');nd=len(np.unique(day))
        drawer=np.vstack([np.ones(nd),np.random.default_rng(int(m)+9817).multinomial(nd,np.full(nd,1/nd),1200)])
        metrics={}
        for q in opts:
            mode=q['mode'];alpha=g.get(mode,{'baseline':0,'full':0,'early':0,'late':1,'uniform':.5}.get(mode))
            p=inference(t,b,allp if mode=='full' else early,late,q['scale'],alpha);metrics[mode]=estimates(y,p[None,:],day,drawer)
        out[m]={}
        for name,a in metrics.items():
            out[m][name]=dict(rows=len(y),accuracy=a[0,0],macro_f1=a[0,1],vs_full_pp=100*(a[0]-metrics['full'][0]),vs_uniform_pp=100*(a[0]-metrics['uniform'][0]),interval_vs_uniform_pp=np.quantile(100*(a[1:]-metrics['uniform'][1:]),[.025,.975],axis=0).T)
        dump(D/'future.json',out);print('handshake routing',m,{k:[round(x,4) for x in v[0]] for k,v in metrics.items()},flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):collect();models();evaluate()
