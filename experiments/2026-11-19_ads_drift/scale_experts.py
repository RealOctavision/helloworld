"""Train the shortlist graph on up to nine million independent training rows."""
from crossfit import *

def fit_large(kind,scale):
    small=scale=='mid';name=kind+'_'+scale;dst=P/'runs'/('fold_'+name);dst.mkdir(exist_ok=True)
    orig=json.loads((P/'runs/fold_aligned/lock.json').read_text())
    # A fixed edge list makes this a matched learning-curve comparison.
    sets=['train','trainplus'] if small else ['train','mine_stage'] if scale=='stage' else ['train','trainplus','mined']
    data={part:exposed(part) for part in sets};truth={part:read(P/'cache'/part,'y') for part in sets}
    rates=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate'])
    models=[];rng=np.random.default_rng(286264)
    for cnt,prior in enumerate(orig['models']):
        k=prior['key'];i,j=divmod(k,53);arrays=[];ys=[];weights=[]
        if scale=='stage' and cnt>=36:
            ref=P/'runs'/('fold_'+kind)/f'{k}.txt';local=dst/f'{k}.txt'
            if not local.exists():local.symlink_to(ref)
            models.append(prior);continue
        for part in sets:
            rows,ids,z,loc,col,ori,beg=data[part];y=truth[part]
            a=np.arange(beg[k],beg[k+1]);ix=loc[a];yy=y[rows[ix]]
            a=a[(yy==i)|(yy==j)]
            maxrows=110000 if part=='train' else 200000 if small else 300000
            if len(a)>maxrows:a=np.sort(rng.choice(a,maxrows,replace=False))
            if not len(a):continue
            ix=loc[a];glob=rows[ix];yy=y[glob]
            # Sample imbalance in new training rows is known by construction.
            w=1/rates[yy] if part.startswith('mine') else np.ones(len(yy))
            weights.append(w/w.mean());ys.append(yy==i)
            for lo in range(0,len(ix),8192):
                sl=slice(lo,lo+8192);aa=a[sl];f=features(part,glob[sl],i,j,kind)
                arrays.append(np.column_stack([f,extra(z,ix[sl],col[aa],ori[aa])]).astype('f4'))
        x=np.concatenate(arrays);y=np.concatenate(ys);w=np.concatenate(weights)
        del arrays
        positive=int(y.sum());minor=min(positive,len(y)-positive);models.append(dict(key=k,n=len(y),minor=minor))
        if not (dst/f'{k}.txt').exists():
            ds=lgb.Dataset(x,label=y.astype('i4'),weight=w,init_score=x[:,0].astype('f8'))
            net=lgb.train(dict(objective='binary',num_leaves=31 if small else 47,
                min_data_in_leaf=max(32,min(160,len(x)//180)),max_bin=127,num_threads=3,
                learning_rate=.05,feature_fraction=.70,bagging_fraction=.85,bagging_freq=1,verbosity=-1,
                force_col_wise=True,seed=9449),ds,num_boost_round=230 if small else 300)
            tmp=dst/f'{k}.tmp';net.save_model(str(tmp));tmp.replace(dst/f'{k}.txt')
            del ds,net
        if scale=='large':
            progress=dst/'progress.tmp';dump(progress,dict(models=models));progress.replace(dst/'progress.json')
        if cnt%25==0:print(name,cnt,len(x),flush=True)
        del x
    del data
    p=edge_scores('valid',name,models,kind);root=P/'cache/valid';b=read(root,'score').argmax(1);y=read(root,'y');opts=[]
    for rule in ['closest','all','attenuate']:
        for reg in [.15,1,4]:
            d=solve(p,rule,reg)
            for w in [.5,.85,1.2,1.6]:
                pred=apply_delta(b,p,d,w);v=measure(y,pred);opts.append(dict(rule=rule,reg=reg,w=w,acc=v['accuracy'],f1=v['macro_f1']))
    best=max(opts,key=lambda o:o['acc']);baseline=float((y==b).mean());qual=[o for o in opts if o['acc']>=baseline]
    fair=max(qual or opts,key=lambda o:o['f1'])
    dump(dst/'lock.json',dict(feature_kind=kind,choice=best,balanced=fair,models=models,options=opts))
    print(name,best,fair,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):
        for mode in sys.argv[1:]:
            kind,scale=mode.split('_');fit_large(kind,scale)
