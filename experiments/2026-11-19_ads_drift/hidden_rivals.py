"""Discriminate same-ranking service rivals using hidden directions invisible to all 53 log-odds."""
from shared import *
from hidden_state import active,hidden
from graph_scan import scan
from scipy.linalg import eigh
import lightgbm as lgb

ANCHOR='aligned_mid'
D=P/'hidden_rivals';D.mkdir(exist_ok=True)
SOURCES=('spare','trainplus','train')
RANKS=6

def parts(part,select=None):
    root=P/'cache'/part;rows=read(root,'hidden_rows')
    ix=np.arange(len(rows)) if select is None else select
    rr=rows[ix];arrays=[]
    for key in ('score','z','v'):arrays.append(read(root,key)[rr].astype('f4'))
    return rr,arrays,read(root,'hidden')[ix].astype('f4')
def shortlists(scores):
    score=scores[0];top=np.argsort(-score,axis=1,kind='stable')[:,:RANKS]
    q= np.take_along_axis(score,top,axis=1);q-=q[:,:1]
    return top,q
def local_features(scores,top,q):
    parts=[top,q]
    for z in scores:
        n=z-z.max(1,keepdims=True);parts.extend([np.take_along_axis(n,top,axis=1),np.log(np.exp(n).sum(1))])
    return np.column_stack(parts).astype('f4')
def basis():
    path=D/'basis.npz'
    if path.exists():return
    hs=[];top=[];ys=[];marg=[];rng=np.random.default_rng(558129)
    for p in SOURCES:
        n=len(read(P/'cache'/p,'hidden_rows'));ids=np.sort(rng.choice(n,min(65000,n),replace=False))
        rr,scores,h=parts(p,ids);rank,q=shortlists(scores);hs.append(h);top.append(rank[:,:2]);ys.append(read(P/'cache'/p,'y')[rr]);marg.append(-q[:,1])
    h=np.concatenate(hs);del hs
    rank=np.concatenate(top);targets=np.concatenate(ys);margin=np.concatenate(marg)
    net=ApplicationClassifier().public
    w=net.classifier.weight.detach().numpy().astype('f8');w-=w.mean(0,keepdims=True)
    _,sig,vt=np.linalg.svd(w,full_matrices=True);r=int((sig>sig.max()*1.e-6).sum());null=vt[r:].T
    mu=h.mean(0);h-=mu;h=(h@null.astype('f4')).astype('f4');size=h.shape[1]
    cov=(h.T@h).astype('f8')/len(h);cov+=np.eye(size)*max(.0001,.12*np.trace(cov)/size)
    _,v=np.linalg.eigh(cov)
    groups=(rank[:,0]*53+rank[:,1])*3+np.searchsorted([1.,3.],margin);directions=[]
    for key in np.unique(groups):
        rows=np.flatnonzero(groups==key);i,j=rank[rows[0]]
        a=rows[targets[rows]==i];b=rows[targets[rows]==j];n=min(len(a),len(b))
        if n<10:continue
        directions.append((h[a].mean(0)-h[b].mean(0))*np.sqrt(n/(n+50)))
    means=np.stack(directions).astype('f8');scatter=means.T@means/len(means)
    _,conditional=eigh(scatter,cov)
    matrices={'null':null@conditional[:,-48:],'variance':null@v[:,-48:],'visible':vt[:48].T}
    for k,val in matrices.items():matrices[k]=(val/np.maximum(1.e-9,np.linalg.norm(val,axis=0))).astype('f4')
    leak={k:float(np.max(abs(w@matrices[k]))) for k in ['null','variance']}
    assert max(leak.values())<.00002,leak
    np.savez(path,mu=mu,**matrices)
    dump(D/'subspace.json',dict(width=len(mu),centered_logit_rank=r,null_dim=size,predictors=48,
        rival_strata=len(directions),rows=len(targets),max_absolute_change_in_pair_centered_weights=leak,
        construction='Rival mean differences within identical top two order and margin bin, generalized against within-training covariance; no evaluation labels.'))
def extra_features(mode,h,fit):
    if mode=='score':return None
    return (h-fit['mu'])@fit[mode]
def prepare_train(mode,fit):
    features=[];truth=[];weights=[];start=[];cell=[];own=[]
    rng=np.random.default_rng(882311)
    info=json.loads((P/'cache/spare/cohort_ready.json').read_text());rs=np.array(info['all_eligible'])/info['support']
    for part in SOURCES:
        root=P/'cache'/part;n=len(read(root,'hidden_rows'))
        sel=np.sort(rng.choice(n,min(n,240000),replace=False))
        for ids in np.array_split(sel,max(1,len(sel)//8192)):
            rows,scores,h=parts(part,ids);top,q=shortlists(scores);y=read(root,'y')[rows]
            match=top==y[:,None];ok=match.any(1)
            x=local_features(scores,top,q);new=extra_features(mode,h,fit)
            if new is not None:x=np.column_stack([x,new])
            features.append(x[ok]);start.append(q[ok]);labels=match[ok].argmax(1);truth.append(labels)
            cell.append((y[ok].astype('i4')*RANKS+labels)*3+np.searchsorted([1.,3.],-q[ok,1]))
            own.append(np.full(ok.sum(),part=='spare'));weights.append(rs[y[ok]] if part=='spare' else np.ones(ok.sum()))
    c=np.concatenate(cell);sp=np.concatenate(own);w=np.concatenate(weights);slots=53*RANKS*3
    target=np.bincount(c[sp],weights=w[sp],minlength=slots);count=np.bincount(c,minlength=slots)
    # Use the independent natural reference for observed cells and modest shrinkage for rare positions.
    ratio=(target/target.sum()*len(c)+15)/(count+15)
    return np.concatenate(features),np.concatenate(start),np.concatenate(truth),ratio[c].clip(.12,9)
def fetch_eval(part,mode,fit):
    scan(part,ANCHOR);rt=P/'cache'/part
    a=read(rt,'hidden_rows');rows=[];tops=[];base=[];deltas=[];f=[]
    for ix in np.array_split(np.arange(len(a)),max(1,len(a)//8192)):
        rr,sc,h=parts(part,ix);t,q=shortlists(sc);v=local_features(sc,t,q);extra=extra_features(mode,h,fit)
        if extra is not None:v=np.column_stack([v,extra])
        rows.append(rr);tops.append(t);base.append(q);f.append(v);deltas.append(read(rt,'graph_'+ANCHOR+'_choice')[rr])
    return [np.concatenate(chunks) for chunks in (rows,tops,base,deltas,f)]
def choose(top,base,corr,delta,blend,gain):
    z=base.copy();z[:,:4]+=gain*corr;z[:,4:]+=z[:,:4].max(1,keepdims=True)
    return top[np.arange(len(top)),(z+blend*delta).argmax(1)]
def fit_mode(mode):
    name='hidden_'+mode;dst=P/'runs'/name;dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    basis()
    with np.load(D/'basis.npz') as data:fit=dict(data)
    x,b,y,weight=prepare_train(mode,fit)
    ds=lgb.Dataset(x,label=y,init_score=b,weight=weight/weight.mean(),categorical_feature=list(range(RANKS)))
    net=lgb.train(dict(objective='multiclass',num_class=RANKS,num_leaves=35,max_bin=95,min_data_in_leaf=95,
        cat_smooth=38,learning_rate=.05,feature_fraction=.86,bagging_fraction=.88,bagging_freq=1,
        force_col_wise=True,verbosity=-1,num_threads=3,seed=51298),ds,num_boost_round=205)
    net.save_model(str(dst/'model.txt'));n=len(y);del x,b,y,ds
    root=P/'cache/valid';rows,top,b,cor,v=fetch_eval('valid',mode,fit);y=read(root,'y');raw=read(root,'score').argmax(1)
    opts=[]
    for it in (75,145,205):
        delta=net.predict(v,raw_score=True,num_threads=2,num_iteration=it)
        for g in (.65,.9,1.,1.2):
            for mix in (0.,.22,.45,.7,1.,1.25):
                pp=raw.copy();pp[rows]=choose(top,b,cor,delta,mix,g);m=measure(y,pp)
                opts.append(dict(trees=it,gain=g,blend=mix,acc=m['accuracy'],f1=m['macro_f1']))
    opt=max(opts,key=lambda q:(q['acc'],q['f1']))
    # Only the selected 48 columns are needed for prediction.
    if mode!='score':np.savez(dst/'basis.npz',mu=fit['mu'],projection=fit[mode])
    dump(dst/'lock.json',dict(anchor=ANCHOR,mode=mode,rows=n,choice=opt,options=opts));print('hidden state',mode,opt,flush=True)
def load(dst):
    cfg=json.loads((dst/'lock.json').read_text());basis=None
    if cfg['mode']!='score':
        with np.load(dst/'basis.npz') as z:basis=(z['mu'],z['projection'])
    return cfg,lgb.Booster(model_file=str(dst/'model.txt')),basis
def direct(scores,corr,h,cfg,net,basis):
    top,q=shortlists(scores);v=local_features(scores,top,q)
    if basis is not None:v=np.column_stack([v,(h.astype('f2').astype('f4')-basis[0])@basis[1]])
    o=cfg['choice'];delta=net.predict(v,raw_score=True,num_iteration=o['trees'],num_threads=1)
    return choose(top,q,corr,delta,o['blend'],o['gain'])
def apply(part,mode):
    dst=P/'runs'/('hidden_'+mode);cfg,net,projection=load(dst)
    root=P/'cache'/part
    if not (root/'hidden_ready.json').exists():
        from hidden_state import extract
        extract(part,ApplicationClassifier().public.eval(),'cpu')
    scan(part,ANCHOR);rows=read(root,'hidden_rows');p=read(root,'score').argmax(1)
    for ix in np.array_split(np.arange(len(rows)),max(1,len(rows)//8192)):
        r,sc,h=parts(part,ix);p[r]=direct(sc,read(root,'graph_'+ANCHOR+'_choice')[r],h,cfg,net,projection)
    return p
if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        if sys.argv[1]=='basis':basis()
        else:
            for mode in sys.argv[1:]:
                with fit_slot():fit_mode(mode)
