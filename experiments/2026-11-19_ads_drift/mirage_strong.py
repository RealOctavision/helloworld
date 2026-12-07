"""Compare the pair graph with directly supervised multiclass trees on real Android labels."""
from mirage_transfer import DEST,features,embedding,fit_edges,corrections,meas
from shared import *
import lightgbm as lgb

def train(x,y,nclass,steps):
    ds=lgb.Dataset(x,label=y)
    return lgb.train(dict(objective='multiclass',num_class=nclass,num_leaves=23,learning_rate=.07,min_data_in_leaf=30,
        feature_fraction=.52,bagging_fraction=.85,bagging_freq=1,max_bin=63,num_threads=2,verbosity=-1,
        force_col_wise=True,seed=82414),ds,num_boost_round=steps)

def run():
    with np.load(DEST/'flows.npz') as d:x,y,dev,cap=[d[k] for k in ('X','y','device','capture')]
    n=int(y.max())+1;basic,aligned=features(x);h=embedding(x,'old')
    base_features=np.column_stack([h,basic]);full=np.column_stack([base_features,aligned])
    keys=np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel();rng=np.random.default_rng(91132)
    ref=json.loads((DEST/'results.json').read_text());results={}
    for held in np.unique(dev):
        test=np.flatnonzero(dev==held);pool=np.flatnonzero(dev!=held);pool=pool[~np.isin(keys[pool],np.unique(keys[test]))]
        groups=np.unique(cap[pool]);rng.shuffle(groups);hold=groups[:max(1,int(.22*len(groups)))]
        v=pool[np.isin(cap[pool],hold)];tr=pool[~np.isin(cap[pool],hold)];tr=tr[~np.isin(keys[tr],np.unique(keys[v]))]
        g=np.unique(cap[tr]);rng.shuffle(g);fold=np.zeros(len(tr),'i4')
        for j,a in enumerate(np.array_split(g,3)):fold[np.isin(cap[tr],a)]=j
        assert len(tr)==ref[str(held)]['train'] and len(v)==ref[str(held)]['valid']
        record={}
        for name,vec in [('global_geometry',base_features),('global_aligned',full)]:
            dst=DEST/f'strong_{held}_{name}.npz'
            if not dst.exists():
                model=train(vec[tr],y[tr],n,125);opts=[]
                for trees in (45,85,125):
                    z=model.predict(vec[v],raw_score=True,num_iteration=trees,num_threads=2);m=meas(y[v],z.argmax(1),n)
                    opts.append(dict(trees=trees,acc=m['accuracy'],f1=m['macro_all']))
                choice=max(opts,key=lambda o:o['f1']);limit=choice['trees'];vv=model.predict(vec[v],raw_score=True,num_iteration=limit,num_threads=2)
                zz=model.predict(vec[test],raw_score=True,num_iteration=limit,num_threads=2)
                np.savez(dst,v=vv.astype('f4'),test=zz.astype('f4'),trees=limit);print('android global',int(held),name,choice,flush=True)
            with np.load(dst) as st:vv,zz,limit=st['v'],st['test'],int(st['trees'])
            pred=zz.argmax(1);record[name]=meas(y[test],pred,n);record[name]['source_selected_trees']=limit;np.save(DEST/f'device_{held}_{name}.npy',pred.astype('u1'))
        oof=np.zeros((len(tr),n),'f4')
        for j in range(3):
            f=DEST/f'strong_{held}_oof_{j}.npy';used=fold==j
            if not f.exists():
                m=train(full[tr[~used]],y[tr[~used]],n,limit)
                np.save(f,m.predict(full[tr[used]],raw_score=True,num_threads=2).astype('f4'))
            oof[used]=np.load(f)
        for mode,shape in [('global_aligned_graph_geometry',basic),('global_aligned_graph_aligned',np.column_stack([basic,aligned]))]:
            trained=fit_edges(oof,y[tr],shape[tr],n);t,z,d=corrections(vv,shape[v],n,trained);options=[]
            for w in (0,.35,.7,1.,1.3):
                p=t[np.arange(len(v)),(z+w*d).argmax(1)];q=meas(y[v],p,n);options.append(dict(w=w,acc=q['accuracy'],f1=q['macro_all']))
            choice=max(options,key=lambda a:a['f1']);t,z,d=corrections(zz,shape[test],n,trained)
            pred=t[np.arange(len(test)),(z+choice['w']*d).argmax(1)];record[mode]=meas(y[test],pred,n);record[mode]['choice']=choice
            np.save(DEST/f'device_{held}_{mode}.npy',pred.astype('u1'))
        results[str(held)]=record;dump(DEST/'strong_results.json',results);print('strong Android',held,[(k,round(v['macro_all'],4)) for k,v in record.items()],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
