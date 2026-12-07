"""Complete missing pair coverage with historical labels while retaining observed cell mass."""
from crossfit import *
from exposure_bias import context
import os

def priorities(anchor,data,truth,rate,existing,rare):
    row,ids,z,loc,col,ori,beg=data;out=[]
    for k in range(53*53):
        i,j=divmod(k,53)
        if i>=j or (k in existing and i not in rare and j not in rare):continue
        a=loc[beg[k]:beg[k+1]];target=truth[row[a]]
        if min((target==i).sum(),(target==j).sum())<22:continue
        other=np.where(target==i,j,i)
        use=((target==i)|(target==j))&(ids[a,0]==other)
        benefit=rate[target[use]].sum()
        if benefit>=9:out.append((benefit,k))
    return [k for _,k in sorted(out,reverse=True)[:72]]

def sample(part,k,data,kind,rng):
    row,ids,z,loc,col,ori,beg=data;i,j=divmod(k,53);root=P/'cache'/part;y=read(root,'y')
    a=np.arange(beg[k],beg[k+1]);q=y[row[loc[a]]];a=a[(q==i)|(q==j)]
    if len(a)>120000:a=np.sort(rng.choice(a,120000,replace=False))
    if not len(a):return None
    h=loc[a];g=row[h];target=y[g]==i;fs=[];bins=[];base=read(root,'score')
    for lo in range(0,len(a),6144):
        sl=slice(lo,lo+6144);ss=g[sl];aa=a[sl]
        f=features(part,ss,i,j,kind);fs.append(np.column_stack([f,extra(z,h[sl],col[aa],ori[aa])]).astype('f4'))
        bins.append(2*context(base[ss],i,j)+target[sl].astype('i4'))
    return np.concatenate(fs),target,np.concatenate(bins)

def training_weights(cells,ys,rate,i,j):
    # Estimate the natural joint mass using the independent fully supported
    # source. Distribute each cell's mass across its available feature samples.
    y=ys[0];weight=rate[np.where(y,i,j)]
    counts=[np.bincount(c,minlength=48) for c in cells]
    observed=np.bincount(cells[0],weights=weight,minlength=48)
    # Half an effective observation per occupied cell prevents isolated zeros.
    mass=observed+.5*weight.mean()
    # Limit weak-only source influence to one historical sample pool per cell.
    capacities=[]
    for h in counts:
        capacities.append(np.minimum(h,max(40,len(y)//5)))
    capacities[0]=np.maximum(capacities[0],np.minimum(sum(capacities[1:]),counts[0]*1.5))
    shares=np.stack(capacities);shares=shares/np.maximum(1,shares.sum(0))
    w=[(mass*shares[k]/np.maximum(1,counts[k]))[c] for k,c in enumerate(cells)]
    return np.concatenate(w)

def fit(kind,regime):
    name=kind+'_support'+regime;dst=P/'runs'/('fold_'+name);dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    ref=P/'runs'/('fold_'+kind+'_mid');cfg=json.loads((ref/'lock.json').read_text());old={r['key']:r for r in cfg['models']}
    source=['spare','train','trainplus']
    if regime in ('weak','half','year'):source.append({'weak':'rare_early','half':'rare_half','year':'rare_year'}[regime])
    data={p:exposed(p) for p in source};cfgsp=json.loads((P/'cache/spare/cohort_ready.json').read_text())
    rate=np.array(cfgsp['all_eligible'])/cfgsp['support'];truth=read(P/'cache/spare','y')
    rare=set(np.flatnonzero(np.bincount(read(P/'cache/mined','y'),minlength=53)==0))
    changed=priorities('spare',data['spare'],truth,rate,old,rare)
    fixed=[m for k,m in old.items() if k not in changed];models=fixed.copy();stats=[]
    for record in fixed:
        k=record['key'];local=dst/f'{k}.txt'
        if not local.exists():os.link(ref/f'{k}.txt',local)
    for index,k in enumerate(changed):
        rng=np.random.default_rng(83115+k);i,j=divmod(k,53)
        pieces=[(p,q) for p in source if (q:=sample(p,k,data[p],kind,rng)) is not None]
        x,y,c=zip(*[v for _,v in pieces]);w=training_weights(c,y,rate,i,j);labels=np.concatenate(y);xx=np.concatenate(x)
        minority=min(labels.sum(),(~labels).sum());netfile=dst/f'{k}.txt'
        if not netfile.exists():
            ds=lgb.Dataset(xx,label=labels.astype('i4'),weight=w/w.mean(),init_score=xx[:,0].astype('f8'))
            model=lgb.train(dict(num_leaves=31,objective='binary',learning_rate=.045,num_threads=2,
                min_data_in_leaf=max(18,min(95,len(labels)//180)),feature_fraction=.72,
                bagging_fraction=.86,bagging_freq=1,max_bin=95,verbosity=-1,force_col_wise=True,seed=5227),
                ds,num_boost_round=220);model.save_model(str(netfile));del ds,model
        # Reliability is anchored to the verified gold source in both arms.
        support=min(y[0].sum(),(~y[0]).sum())
        models.append(dict(key=k,n=len(labels),minor=int(support)))
        stats.append(dict(key=k,existing=k in old,source={p:len(v[1]) for p,v in pieces}))
        del x,xx,pieces
        if index%12==0:print('complete coverage',name,index,len(changed),flush=True)
    del data
    pieces=edge_scores('valid',name,models,kind);y=read(P/'cache/valid','y');b=read(P/'cache/valid','score').argmax(1);opts=[]
    for rule in ('closest','attenuate'):
        for reg in (.15,.6,1.5):
            delta=solve(pieces,rule,reg)
            for w in (.75,1.,1.2,1.5):
                z=measure(y,apply_delta(b,pieces,delta,w));opts.append(dict(rule=rule,reg=reg,w=w,acc=z['accuracy'],f1=z['macro_f1']))
    best=max(opts,key=lambda o:o['acc']);fair=max(opts,key=lambda o:o['f1'])
    dump(dst/'lock.json',dict(feature_kind=kind,choice=best,balanced=fair,models=models,options=opts,
        source=source,changed_edge_sources=stats,changed=len(changed),new=sum(k not in old for k in changed),fallback=ref.name))
    print(name,best,fair,flush=True)
if __name__=='__main__':
    with fit_slot(),threadpool_limits(limits=2):fit(*sys.argv[1:])
