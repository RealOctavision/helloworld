"""Let an individually supported application enter from the first eight candidates.

One-versus-rest odds start at the old 53-class posterior. Learn errors in these
odds only on training flows where that service was a realistic candidate. A
separate development fold decides how much to reconcile with the four-way graph.
"""
from shared import *
from exchange import design
from graph_scan import scan
from scipy.special import logsumexp,log_expit
import lightgbm as lgb

def source_rows(part):
    d=P/'cache'/part;z=read(d,'score');y=read(d,'y');groups=[[] for _ in range(53)]
    for lo in range(0,len(z),12288):
        v=z[lo:lo+12288];o=np.argsort(-v,kind='stable')[:,:8];top=np.take_along_axis(v,o,1);ok=top[:,0,None]-top<13
        row,col=np.nonzero(ok);k=o[row,col];order=np.argsort(k,kind='stable');idx=np.searchsorted(k[order],np.arange(54))
        for c in range(53):
            if idx[c+1]>idx[c]:groups[c].append((lo+row[order[idx[c]:idx[c+1]]]).astype('i4'))
    return [np.concatenate(a) if a else np.array([],'i4') for a in groups]

def info(z,c):
    b=z[:,c];mx=z.max(1);higher=(z>b[:,None]).sum(1)
    a=z.copy();a[:,c]=-1.e8;other=np.argsort(-a,kind='stable')[:,:3];t=np.take_along_axis(a,other,1)
    logit=b-logsumexp(a,1)
    return np.column_stack([logit,b-mx,b[:,None]-t,higher,other]),logit

def vectors(part,rows,c,kind):
    d=P/'cache'/part;cols=[]
    for a in ('score','v','z'):
        f,p=info(read(d,a)[rows],c);cols.append(f)
        if a=='score':old=p
    cols.append(design(part,rows,kind))
    return np.column_stack(cols).astype('f4'),old

def train(kind,scale):
    name=kind+'_'+scale;d=P/'runs'/('odds_'+name);d.mkdir(exist_ok=True)
    parts=['train','trainplus']+(['mine_stage'] if scale=='stage' else ['mined'] if scale=='large' else [])
    groups={p:source_rows(p) for p in parts};ys={p:read(P/'cache'/p,'y') for p in parts}
    rate=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate']);rng=np.random.default_rng(14301)
    trained=[]
    for c in range(53):
        xx=[];tt=[];ww=[]
        for p in parts:
            rows=groups[p][c];y=ys[p][rows]
            if not len(rows):continue
            # Preserve conditional class odds under the per-service mining sampler.
            w=(1/rate[y]) if p.startswith('mine') else np.ones(len(rows));w=w/w.mean()
            if len(rows)>125000:
                at=np.sort(rng.choice(len(rows),125000,replace=False));rows=rows[at];w=w[at]
            yy=ys[p][rows]==c
            for i in range(0,len(rows),8192):
                sl=slice(i,i+8192);f,raw=vectors(p,rows[sl],c,kind);xx.append(f)
            tt.append(yy);ww.append(w)
        if not tt:continue
        lab=np.concatenate(tt)
        if min(lab.sum(),(~lab).sum())<100:continue
        x=np.concatenate(xx);w=np.concatenate(ww)
        if not (d/f'{c}.txt').exists():
            ds=lgb.Dataset(x,label=lab.astype('i4'),weight=w,init_score=x[:,0].astype('f8'))
            net=lgb.train(dict(objective='binary',num_leaves=37,min_data_in_leaf=max(32,min(160,len(x)//240)),
              learning_rate=.055,max_bin=95,num_threads=2,feature_fraction=.75,bagging_fraction=.9,bagging_freq=1,
              verbosity=-1,force_col_wise=True,seed=23711),ds,num_boost_round=240)
            net.save_model(str(d/f'{c}.txt'));del ds,net
        trained.append(dict(c=c,rows=len(lab),pos=int(lab.sum())));print('service odds',name,c,len(x),int(lab.sum()),flush=True)
    cfg=dict(kind=kind,classes=trained,basis='eight ranks with gap below 13')
    cache('valid',name,cfg);opts=[]
    y=read(P/'cache/valid','y')
    for w in [.4,.75,1.,1.3]:
        for g in [0,.4,.75,1.]:
            for support in [False,True]:
                p=pred('valid',name,w,g,support)
                m=measure(y,p);opts.append(dict(w=w,g=g,support=support,acc=m['accuracy'],f1=m['macro_f1']))
    choice=max(opts,key=lambda v:v['acc']);cfg.update(choice=choice,options=opts);dump(d/'lock.json',cfg)
    print('odds',name,choice,flush=True)

def cache(part,name,cfg):
    root=P/'cache'/part;flag=root/('odds_'+name+'_ready.json')
    if flag.exists():return
    d=P/'runs'/('odds_'+name);nets={r['c']:lgb.Booster(model_file=str(d/f"{r['c']}.txt")) for r in cfg['classes']}
    scores=read(root,'score');st={}
    for lo in range(0,len(scores),12288):
        v=scores[lo:lo+12288];o=np.argsort(-v,kind='stable')[:,:8];b=np.take_along_axis(v,o,1);g=b[:,:1]-b;delta=np.zeros_like(b)
        for c,net in nets.items():
            rows,ranks=np.nonzero((o==c)&(g<13))
            if not len(rows):continue
            f,z=vectors(part,lo+rows,c,cfg['kind']);corr=net.predict(f,raw_score=True,num_threads=1)
            delta[rows,ranks]=log_expit(z+corr)-log_expit(z)
        save_block(st,root,'odds_'+name,lo,delta.astype('f4'),len(scores))
    st['odds_'+name].flush();dump(flag,dict(rows=len(scores)))

def pred(part,name,w,g,support):
    root=P/'cache'/part;z=read(root,'score');delta=read(root,'odds_'+name);scan(part,'aligned')
    graph=read(root,'graph_aligned_choice');p=np.empty(len(z),'u1')
    for lo in range(0,len(z),8192):
        sl=slice(lo,lo+8192);v=z[sl];o=np.argsort(-v,kind='stable')[:,:8];b=np.take_along_axis(v,o,1);b-=b[:,:1]
        extra=delta[sl]*w
        if support:extra=extra*(.35+.65*np.exp(np.clip(b/8,-9,0)))
        b+=extra;b[:,:4]+=g*graph[sl];p[sl]=o[np.arange(len(b)),b.argmax(1)]
    return p

def apply(part,name):
    cfg=json.loads((P/'runs'/('odds_'+name)/'lock.json').read_text());opt=cfg['choice']
    cache(part,name,cfg);return pred(part,name,opt['w'],opt['g'],opt['support'])

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for v in sys.argv[1:]:train(*v.split('_'))
