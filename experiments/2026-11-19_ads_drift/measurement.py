"""Learn the observed packet signatures of analytics endpoints on both sides of the label boundary."""
from shared import *
from metadata import hcodes
from duels import features
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

def family(sub,y):
    def h(value,c):return hcodes(np.array([value],dtype='S50'))[0,c]
    out=np.zeros(len(y),'i4')
    groups=[(GROUP[0],0,b'app-measurement.com'),(GROUP[2],1,b'region1.analytics.google.com'),
            (GROUP[1],0,b'app-analytics-services.com'),(GROUP[1],0,b'adtrafficquality.google')]
    for j,(parent,col,name) in enumerate(groups,1):out[(y==parent)&(sub[:,col]==h(name,col))]=j
    return out

def shortlist(part):
    root=P/'cache'/part;z=read(root,'score');rows=[]
    for lo in range(0,len(z),8192):
        v=z[lo:lo+8192];ix=v.argmax(1);gap=v.max(1)-np.partition(v[:,GROUP],-2,axis=1)[:,-2]
        rows.append(lo+np.flatnonzero(np.isin(ix,GROUP)&(gap<9)))
    return np.concatenate(rows)

def matrices(part,ii,kind):
    path=P/'cache'/part;z=read(path,'score')[ii]
    extra=[]
    for key in ('score','z','v'):
        v=read(path,key)[ii];extra.append(v[:,GROUP]-v.max(1,keepdims=True))
    f=features(part,ii,int(GROUP[0]),int(GROUP[1]),kind)
    return np.column_stack([*extra,f]),z[:,GROUP]

def fit(mode,kind,large=False):
    name=kind+'_'+mode+('_large' if large else '');dst=P/'runs'/('family_'+name);dst.mkdir(exist_ok=True)
    parts=['train','mined'] if large else ['train'];allf=[];ally=[];allb=[];fine=[];weights=[];rng=np.random.default_rng(82716)
    for part in parts:
        root=P/'cache'/part;sel=shortlist(part);y=read(root,'y');sel=sel[np.isin(y[sel],GROUP)]
        if len(sel)>700000:sel=np.sort(rng.choice(sel,700000,replace=False))
        for rows in np.array_split(sel,max(1,(len(sel)+8191)//8192)):
            f,b=matrices(part,rows,kind);allf.append(f);allb.append(b);ally.append(y[rows])
            fine.append(family(read(root,'subtype')[rows],y[rows]))
        rate=np.array(json.loads((root/'cohort_ready.json').read_text())['rate']) if part=='mined' else np.ones(53)
        w=1/rate[y[sel]];weights.append(w/w.mean())
    x=np.concatenate(allf);b=np.concatenate(allb);y=np.concatenate(ally);sub=np.concatenate(fine);del allf
    # Rows outside the selected domain families get their own component in
    # each parent label. Sum those components back to 3 exact original classes.
    local=(y[:,None]==GROUP).argmax(1);parent=np.array([0,1,2,0,2,1,1])
    yy=np.where(sub>0,sub+2,local)
    if mode=='flat':yy=local;parent=parent[:3]
    if mode=='shuffle':
        for c in range(3):
            ix=np.flatnonzero(local==c);yy[ix]=rng.permutation(yy[ix])
    count=np.bincount(yy,weights=np.concatenate(weights),minlength=len(parent))+.3
    prior=np.log(count/np.bincount(parent,weights=count)[parent])
    ds=lgb.Dataset(x,label=yy,weight=np.concatenate(weights),init_score=b[:,parent]+prior)
    model=lgb.train(dict(objective='multiclass',num_class=len(parent),num_leaves=31,min_data_in_leaf=95,
         learning_rate=.05,num_threads=3,max_bin=95,feature_fraction=.7,bagging_fraction=.9,bagging_freq=1,
         verbosity=-1,force_col_wise=True,seed=3475),ds,num_boost_round=230)
    model.save_model(str(dst/'net.txt'));cfg=dict(kind=kind,parent=parent.tolist(),prior=prior.tolist())
    rows,base,b,v=parts_for('valid',model,cfg);truth=read(P/'cache/valid','y');opts=[]
    for w in [0,.35,.65,.9,1.15,1.4]:
        for cut in [2,4,8]:
            p=select(base,rows,b,v,w,cut);m=measure(truth,p);opts.append(dict(w=w,cut=cut,acc=m['accuracy'],f1=m['macro_f1']))
    cfg['choice']=max(opts,key=lambda o:o['acc']);cfg['opts']=opts;dump(dst/'lock.json',cfg)
    print('measurement',name,cfg['choice'],flush=True)

def parts_for(part,net,cfg):
    rows=shortlist(part);b=[];delta=[];parent=np.array(cfg['parent']);prior=np.array(cfg['prior'])
    for lo in range(0,len(rows),4096):
        ix=rows[lo:lo+4096];x,z=matrices(part,ix,cfg['kind']);ch=net.predict(x,raw_score=True,num_threads=2)+prior
        b.append(z);delta.append(np.column_stack([logsumexp(ch[:,parent==c],1) for c in range(3)]))
    return rows,read(P/'cache'/part,'score').argmax(1),np.concatenate(b),np.concatenate(delta)

def select(base,rows,z,d,w,cut):
    p=base.copy();sort=np.sort(z,axis=1);ix=(sort[:,-1]-sort[:,-2])<=cut
    p[rows[ix]]=GROUP[(z[ix]+w*d[ix]).argmax(1)];return p

def apply(part,name):
    dst=P/'runs'/('family_'+name);cfg=json.loads((dst/'lock.json').read_text());model=lgb.Booster(model_file=str(dst/'net.txt'))
    rows,base,z,d=parts_for(part,model,cfg);opt=cfg['choice'];return select(base,rows,z,d,opt['w'],opt['cut'])

if __name__=='__main__':
    with threadpool_limits(limits=3):
        for name in sys.argv[1:]:
            kind,mode,*rest=name.split('_');fit(mode,kind,bool(rest))
