"""Remove mining-induced class-odds shifts conditional on the candidate pair's exposure."""
from crossfit import *

def context(z,i,j):
    # All boundaries are fixed in original service-score units. Use base score
    # differences and relative ranks only, all observable before any correction.
    a=z[:,i];b=z[:,j];m=a-b
    rank=np.minimum(2,np.maximum((z>a[:,None]).sum(1),(z>b[:,None]).sum(1))-1).clip(0)
    return np.digitize(m,[-4,-2,-.75,0,.75,2,4])+8*rank

def prior_shift(y,bin,anchor_y,anchor_bin,regime):
    if regime=='weighted':return np.zeros(len(y),'f4')
    n=24
    def count(y,k):return np.bincount(2*k+y.astype('i4'),minlength=2*n).reshape(n,2).astype('f8')
    target=count(anchor_y,anchor_bin);src=count(y,bin)
    def odds(table):
        marginal=(table.sum(0)+1)/(table.sum()+2)
        q=(table+100*marginal)/(table.sum(1,keepdims=True)+100)
        return np.log(q[:,1]/q[:,0]),np.log(marginal[1]/marginal[0])
    s,sg=odds(src);t,tg=odds(target)
    diff=s-t if regime=='conditional' else np.full(n,sg-tg)
    return diff[bin].clip(-5,5).astype('f4')

def fit(kind,regime,depth=42,tag=None,cap_limit=None,trees=290):
    name=kind+'_'+(tag or regime);dst=P/'runs'/('fold_'+name);dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    fallback='aligned_mid' if kind=='aligned' else 'tls_mid' if (P/'runs/fold_tls_mid/lock.json').exists() else 'tls'
    ref=P/'runs'/('fold_'+fallback);cfg=json.loads((ref/'lock.json').read_text())
    parts=['train','trainplus','mine_middle'];data={p:exposed(p) for p in parts};sets={p:read(P/'cache'/p,'y') for p in parts}
    rates=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate']);rng=np.random.default_rng(145861)
    models=[];notes=[];skip=0
    for j,prev in enumerate(cfg['models']):
        k=prev['key'];l,r=divmod(k,53);fn=dst/f'{k}.txt'
        if j>=depth:
            if not fn.exists():fn.symlink_to(ref/f'{k}.txt')
            models.append(prev);continue
        fv=[];yy=[];cc=[];weights=[]
        for p in parts:
            row,ids,z,loc,col,ori,beg=data[p];y=sets[p];a=np.arange(beg[k],beg[k+1]);ix=loc[a];truth=y[row[ix]]
            a=a[(truth==l)|(truth==r)];cap=190000 if p!='mine_middle' else 260000
            if cap_limit is not None:cap=min(cap,cap_limit)
            if len(a)>cap:a=np.sort(rng.choice(a,cap,replace=False))
            ix=loc[a];g=row[ix];target=y[g]==l
            if p=='mine_middle' and min(target.sum(),len(target)-target.sum())<25:
                skip+=1;continue
            if not len(g):continue
            sub=[];gc=[];b=read(P/'cache'/p,'score')
            for lo in range(0,len(a),8192):
                sl=slice(lo,lo+8192);ii=g[sl];aa=a[sl]
                sub.append(np.column_stack([features(p,ii,l,r,kind),extra(z,ix[sl],col[aa],ori[aa])]).astype('f4'))
                gc.append(context(b[ii],l,r))
            fv.append(np.concatenate(sub));cc.append(np.concatenate(gc));yy.append(target)
            w=(1/rates[y[g]]) if p=='mine_middle' and regime=='weighted' else np.ones(len(g));weights.append(w/w.mean())
        if len(yy)==3:
            offset=prior_shift(yy[2],cc[2],np.r_[yy[0],yy[1]],np.r_[cc[0],cc[1]],regime)
            notes.append(dict(edge=k,mined_rows=len(offset),offset_q=np.quantile(offset,[.1,.5,.9])))
        else:offset=np.empty(0,'f4')
        label=np.concatenate(yy);x=np.concatenate(fv);del fv,sub
        init=x[:,0].astype('f8')
        if len(offset):init[-len(offset):]+=offset
        minor=min(label.sum(),(~label).sum());models.append(dict(key=k,n=len(label),minor=int(minor)))
        if not fn.exists():
            ds=lgb.Dataset(x,label=label.astype('i4'),weight=np.concatenate(weights),init_score=init)
            net=lgb.train(dict(objective='binary',num_leaves=53,min_data_in_leaf=max(55,min(170,len(x)//200)),
                max_bin=111,num_threads=2,learning_rate=.055,feature_fraction=.72,bagging_fraction=.85,bagging_freq=1,
                verbosity=-1,force_col_wise=True,seed=42277),ds,num_boost_round=trees)
            tmp=fn.with_suffix('.tmp');net.save_model(str(tmp));tmp.replace(fn);del ds,net
        del x
        if j%6==0:print('offset',name,j,len(label),flush=True)
    del data
    pieces=edge_scores('valid',name,models,kind);y=read(P/'cache/valid','y');base=read(P/'cache/valid','score').argmax(1);opts=[]
    for rule in ['closest','attenuate','all']:
        for reg in [.15,.6,2.]:
            delta=solve(pieces,rule,reg)
            for w in [.7,1.,1.2,1.5]:
                pred=apply_delta(base,pieces,delta,w);m=measure(y,pred);opts.append(dict(rule=rule,reg=reg,w=w,acc=m['accuracy'],f1=m['macro_f1']))
    best=max(opts,key=lambda o:o['acc']);fair=max(opts,key=lambda o:o['f1'])
    dump(dst/'lock.json',dict(choice=best,balanced=fair,feature_kind=kind,models=models,options=opts,
        training_sources=parts,changed_edges=depth,source_cap=cap_limit,trees=trees,sampling_offset=regime,source_pairs_suppressed=skip,offset_diagnostics=notes,fallback=fallback))
    print(name,best,fair,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:fit(*name.split('_'))
