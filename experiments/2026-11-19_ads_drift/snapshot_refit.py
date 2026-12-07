"""Refit the frequent shortlist edges with complete class support and calibrated source mass."""
from support_completion import *
import fcntl,time
def subset():
    root=P/'cache/mined';folder=P/'cache/frequent_snapshot';folder.mkdir(exist_ok=True);dst=folder/'rows.npy'
    with (folder/'selection.lck').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if dst.exists():return np.load(dst,mmap_mode='r')
        n=len(read(root,'y'));beg=np.arange(0,n-2048,2048);month=read(root,'day')[beg+1024].astype('datetime64[D]').astype('datetime64[M]').astype('i4')
        months,counts=np.unique(month,return_counts=True);total=1500
        alloc=np.floor(total*counts/counts.sum()).astype('i4');alloc[np.argsort(alloc-total*counts/counts.sum())[:total-alloc.sum()]]+=1
        tie=np.random.default_rng(938241).random(len(beg))
        while True:
            ok=np.ones(len(beg),bool)
            for k in ('score','z','v'):
                q=read(root,k);ok &= (np.max(abs(q[beg,:3]),axis=1)>.002)&(np.max(abs(q[beg+2047,:3]),axis=1)>.002)
            groups=[np.flatnonzero(ok&(month==mo)) for mo in months]
            if all(len(g)>=num for g,num in zip(groups,alloc)):break
            time.sleep(10)
        blocks=np.sort(np.concatenate([beg[g[np.argsort(tie[g])[:num]]] for num,g in zip(alloc,groups)]))
        rows=(blocks[:,None]+np.arange(2048)).ravel().astype('i4')
        for k in ('score','z','v'):
            arr=read(root,k)
            for lo in range(0,len(rows),16384):assert np.all(np.max(abs(arr[rows[lo:lo+16384]]),axis=1)>.001)
        np.save(dst,rows);dump(folder/'selection.json',dict(rows=len(rows),blocks=total,months=list(map(str,months)),quotas=alloc,
            selected='chronologically proportional precomputed blocks, without inspecting class labels or prediction accuracy'))
        return rows

def finish(name,kind,records):
    dst=P/'runs'/('fold_'+name);p=edge_scores('valid',name,records,kind);root=P/'cache/valid'
    b=read(root,'score').argmax(1);y=read(root,'y');opts=[]
    for rule in ('closest','attenuate','all'):
        for reg in (.15,.7,2):
            de=solve(p,rule,reg)
            for gain in (.75,1.,1.2,1.5):
                m=measure(y,apply_delta(b,p,de,gain));opts.append(dict(rule=rule,reg=reg,w=gain,acc=m['accuracy'],f1=m['macro_f1']))
    return dict(feature_kind=kind,models=records,choice=max(opts,key=lambda v:v['acc']),balanced=max(opts,key=lambda v:v['f1']),options=opts)

def run(kind):
    chosen=subset();src=['spare','train','trainplus','mined'];dataset={k:exposed(k,chosen if k=='mined' else None) for k in src}
    pop=json.loads((P/'cache/spare/cohort_ready.json').read_text());rate=np.array(pop['all_eligible'])/pop['support']
    ref=P/'runs'/('fold_'+kind+'_mid');base=json.loads((ref/'lock.json').read_text())['models']
    main=P/'runs'/('frequent_'+kind);main.mkdir(exist_ok=True);trained=[];sources=[]
    for pos,prior in enumerate(base[:24]):
        k=prior['key'];i,j=divmod(k,53);rng=np.random.default_rng(134822+k);fn=main/f'{k}.txt'
        pieces=[(s,p) for s in src if (p:=sample(s,k,dataset[s],kind,rng)) is not None]
        raw,target,cells=zip(*[v for _,v in pieces]);w=training_weights(cells,target,rate,i,j)
        y=np.concatenate(target);x=np.concatenate(raw);del raw,pieces
        if not fn.exists():
            ds=lgb.Dataset(x,label=y.astype('i4'),init_score=x[:,0].astype('f8'),weight=w/w.mean())
            net=lgb.train(dict(objective='binary',num_leaves=95,min_data_in_leaf=95,learning_rate=.052,
                max_bin=109,feature_fraction=.58,bagging_fraction=.8,bagging_freq=1,num_threads=3,verbosity=-1,force_col_wise=True,seed=58142),ds,num_boost_round=325)
            temp=fn.with_suffix('.tmp');net.save_model(str(temp));temp.replace(fn);del net,ds
        n=min(y.sum(),(~y).sum());trained.append(dict(key=k,n=len(y),minor=int(n)));sources.append([len(v) for v in target])
        del x,y
        print('frequent complete',kind,pos+1,flush=True)
        if pos+1 in (4,10,24):
            name=kind+'_frequent'+str(pos+1);dst=P/'runs'/('fold_'+name);dst.mkdir(exist_ok=True)
            if (dst/'lock.json').exists():continue
            rec=trained+base[pos+1:]
            for idx,m in enumerate(rec):
                file=f"{m['key']}.txt";path=dst/file
                if not path.exists():os.link((main if idx<=pos else ref)/file,path)
            cfg=finish(name,kind,rec);cfg.update(source=src,mined_available=len(chosen),refit=pos+1,per_edge_training_counts=sources.copy(),
                note='Within each true-class, rank and margin stratum, preserve estimated natural mass using an independent all-service source.')
            dump(dst/'lock.json',cfg);print('frequent locked',name,cfg['choice'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):run(sys.argv[1])
