"""Learn when to recall ranks five to eight after the training-only four-way graph."""
from shared import *
from exchange import design
from graph_scan import scan
import lightgbm as lgb

def vectors(base,team,public,correction,packet):
    top=np.argsort(-base,axis=1,kind='stable')[:,:8]
    original=np.take_along_axis(base,top,axis=1)
    lifted=original-original[:,:1]
    lifted[:,:4]+=correction
    columns=[top,lifted,correction]
    for a in (base,team,public):
        d=a-a.max(1,keepdims=True)
        columns.extend([np.take_along_axis(d,top,axis=1),np.log(np.exp(d).sum(1))])
    if packet is not None:columns.append(packet)
    return top,np.column_stack(columns).astype('f4'),lifted

def task(part,kind,anchor,scores_only,need_y):
    scan(part,anchor);root=P/'cache'/part
    score,team,pub,corr=[read(root,k) for k in ('score','z','v','graph_'+anchor+'_choice')]
    y=read(root,'y') if need_y else None
    for lo in range(0,len(score),6144):
        sl=slice(lo,min(len(score),lo+6144));b=score[sl];c=corr[sl]
        first=np.partition(b,-2,axis=1)[:,-2:]
        active=np.flatnonzero((first[:,1]-first[:,0]<8)|(np.abs(c).max(1)>0))
        ids=lo+active
        if len(active):
            shape=design(part,ids,kind) if not scores_only else None
            top,f,z=vectors(b[active],team[ids],pub[ids],c[active],shape)
            yield ids,top,f,z,(y[ids] if need_y else None)

def fit(name):
    dst=P/'runs'/('repair_'+name);dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    kind,variant=name.split('_');anchor=kind+'_mid';scores_only=variant=='score'
    data=json.loads((P/'cache/spare/cohort_ready.json').read_text());rate=np.asarray(data['all_eligible'])/data['support']
    features=[];initial=[];labels=[];weights=[]
    for rows,top,f,z,y in task('spare',kind,anchor,scores_only,True):
        found=top==y[:,None];keep=found.any(1)
        features.append(f[keep]);initial.append(z[keep]);labels.append(found[keep].argmax(1));weights.append(rate[y[keep]])
    x=np.concatenate(features);init=np.concatenate(initial);w=np.concatenate(weights);target=np.concatenate(labels);del features,initial
    ds=lgb.Dataset(x,label=target,weight=w/w.mean(),init_score=init,categorical_feature=list(range(8)))
    net=lgb.train(dict(objective='multiclass',num_class=8,num_leaves=27,min_data_in_leaf=105,
        learning_rate=.041,max_bin=71,feature_fraction=.70,bagging_fraction=.84,bagging_freq=1,
        cat_smooth=35,min_data_per_group=60,num_threads=2,verbosity=-1,force_col_wise=True,seed=48178),ds,num_boost_round=180)
    net.save_model(str(dst/'weights.txt'));del ds,x
    root=P/'cache/valid';y=read(root,'y');base=read(root,'score').argmax(1)
    # The prior graph can only alter the gated rows below.
    settings=[(it,w) for it in (35,90,180) for w in (0,.35,.7,1.,1.35)]
    pp={s:base.copy() for s in settings}
    for ix,top,f,z,_ in task('valid',kind,anchor,scores_only,False):
        for it in (35,90,180):
            delta=net.predict(f,raw_score=True,num_iteration=it,num_threads=2)
            for count,weight in settings:
                if it==count:pp[(it,weight)][ix]=top[np.arange(len(top)),(z+weight*delta).argmax(1)]
    opts=[]
    for (it,w),p in pp.items():
        m=measure(y,p);opts.append(dict(trees=it,w=w,acc=m['accuracy'],f1=m['macro_f1']))
    choice=max(opts,key=lambda a:(a['acc'],a['f1']));balanced=max(opts,key=lambda a:a['f1'])
    dump(dst/'lock.json',dict(feature_kind=kind,anchor=anchor,scores_only=scores_only,choice=choice,balanced=balanced,
        opts=opts,training='338001 spare official flows, all 53 represented, unexposed to the anchor and excluded from validation by signed patterns',
        fitted_rows=len(target),target_ranks=np.bincount(target,minlength=8)))
    print('rank recall',name,choice,balanced,flush=True)

def apply(part,spec):
    name,_,variant=spec.partition('-');dst=P/'runs'/('repair_'+name);cfg=json.loads((dst/'lock.json').read_text())
    opt=cfg['balanced' if variant=='balanced' else 'choice'];net=lgb.Booster(model_file=str(dst/'weights.txt'))
    p=read(P/'cache'/part,'score').argmax(1)
    for ix,top,f,z,_ in task(part,cfg['feature_kind'],cfg['anchor'],cfg['scores_only'],False):
        delta=net.predict(f,raw_score=True,num_iteration=opt['trees'],num_threads=2)
        p[ix]=top[np.arange(len(ix)),(z+opt['w']*delta).argmax(1)]
    return p
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for spec in sys.argv[1:]:
            with fit_slot():fit(spec)
