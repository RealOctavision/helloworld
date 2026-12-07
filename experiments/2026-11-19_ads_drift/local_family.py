"""Model competing measurement and background families explicitly, then infer when their evidence applies."""
from shared import *
from motif import risks,adjusted
from explain_pairs import landmarks
from measurement import family
from sequence import source
from scipy.special import expit
import lightgbm as lgb
import fcntl
H=P/'family_evidence';H.mkdir(exist_ok=True)
DEFS=[(1,13),(1,14),(1,22),(0,13),(0,22),(1,10),(1,20),(1,0),(13,10),(14,10),(22,20)]
PARENTS={'mid':'cycle_aligned_mid_local','frequent':'cycle_aligned_frequent10_local','tls':'cycle_tls_mid_local','cond':'cycle_aligned_conditional_local'}
def extract(x,s):return landmarks(x,s)[0]
def train_bank(mode):
    folder=H/mode;folder.mkdir(exist_ok=True);lock=folder/'ready.json'
    with (folder/'build.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if lock.exists():return
        bank=[]
        for part in ('train','trainplus'):
            root=P/'cache'/part;y=read(root,'y');aux=family(read(root,'subtype'),y);tag=np.full(len(y),-100,'i2')
            for k,label in enumerate(GROUP):
                rows=np.flatnonzero(y==label);aux0=aux[rows]
                if mode=='shuffle':aux0=np.random.default_rng(78153+k).permutation(aux0)
                tag[rows]=k*10+aux0
            idx,x,s,_=source(part);bank.append((tag,idx,x,s))
        for t,(ca,cb) in enumerate(DEFS):
            f=[];yy=[];rng=np.random.default_rng(81393+t)
            for tag,idx,x,s in bank:
                for c in (ca,cb):
                    ix=np.flatnonzero(tag==c)
                    if len(ix)>28000:ix=np.sort(rng.choice(ix,28000,False))
                    for jj in range(0,len(ix),6000):
                        rows=idx[ix[jj:jj+6000]];f.append(extract(x[rows],s[rows]));yy.append(np.full(len(rows),c==ca))
            xx=np.concatenate(f);y=np.concatenate(yy);n=np.bincount(y.astype('i4'),minlength=2);assert n.min()>40
            w=len(y)/2/n[y.astype('i4')]
            model=lgb.train(dict(objective='binary',learning_rate=.055,num_leaves=13,max_bin=63,feature_fraction=.8,
                min_data_in_leaf=75,bagging_fraction=.85,bagging_freq=1,num_threads=2,force_col_wise=True,seed=87251,verbosity=-1),lgb.Dataset(xx,label=y,weight=w),num_boost_round=125)
            model.save_model(str(folder/f'{t}.txt'));print('family odds',mode,t,n.tolist(),flush=True)
        dump(lock,dict(definitions=DEFS,source='only train and trainplus; equal class weights within each comparison'))
def bank(mode):
    if mode in ('none','rank','joint'):return []
    return [lgb.Booster(model_file=str(H/mode/f'{j}.txt')) for j in range(len(DEFS))]
def groupkeys():return sorted({int(min(a,b)*53+max(a,b)) for a,b in zip(GROUP[[0,0,1]],GROUP[[1,2,2]])})
def mat(x,s,pair,gap,third,nets,mode):
    signed=np.where(pair[:,0]<pair[:,1],gap,-gap);raw=extract(x,s)
    if mode in ('rank','joint'):
        from order_controls import reassign
        ordered=extract(reassign(x,'ascending',None),s)
        raw=ordered if mode=='rank' else np.column_stack([raw,ordered[:,9:]])
    odds=[n.predict(raw,raw_score=True,num_threads=1).clip(-9,9) for n in nets]
    return np.column_stack([signed,third,raw]+odds).astype('f4')
def collected(part,parent,models,mode):
    top,z=adjusted(part,parent);pair,key,gap,third=risks(top,z);rr=np.flatnonzero(np.isin(key,groupkeys())&(gap<6))
    ix,x,s,_=source(part);ff=[]
    for start in range(0,len(rr),4096):
        r=rr[start:start+4096];ids=ix[r];ff.append(mat(x[ids],s[ids],pair[r],gap[r],third[r],models,mode))
    return top[np.arange(len(top)),z.argmax(1)],rr,key[rr],np.concatenate(ff)
def fit(anchor,mode):
    path=P/'runs'/('calfamily_'+anchor+'_'+mode);path.mkdir(exist_ok=True)
    if (path/'lock.json').exists():return
    if mode in ('actual','shuffle'):train_bank(mode)
    parent=PARENTS[anchor];net=bank(mode);used=[];target='fresh_calibration'
    base,rr,k,ff=collected(target,parent,net,mode);truth=read(P/'cache'/target,'y')[rr]
    vbase,vr,vk,vf=collected('valid',parent,net,mode);vy=read(P/'cache/valid','y')
    cfg=read(P/'cache'/target,'y');freq=np.bincount(cfg,minlength=53).astype('f8');freq/=freq.sum();sp=json.loads((P/'cache/spare/cohort_ready.json').read_text());p=np.array(sp['all_eligible']);p=p/p.sum()
    rate=p/np.maximum(1.e-7,freq);preds={(nt,w):vbase.copy() for nt in (45,110,225) for w in (0.,.25,.6,1.,1.4)}
    for key in groupkeys():
        i,j=divmod(key,53);ii=np.flatnonzero((k==key)&((truth==i)|(truth==j)));y=truth[ii]==i
        if min(y.sum(),(~y).sum())<40:continue
        x=ff[ii];w=rate[truth[ii]];model=lgb.train(dict(objective='binary',learning_rate=.04,num_leaves=19,max_bin=79,
            min_data_in_leaf=65,feature_fraction=.8,bagging_fraction=.86,bagging_freq=1,num_threads=2,force_col_wise=True,seed=29251,verbosity=-1),
            lgb.Dataset(x,label=y.astype('i4'),init_score=x[:,0].astype('f8'),weight=w/w.mean()),num_boost_round=225)
        used.append(key);model.save_model(str(path/f'{key}.txt'));jv=np.flatnonzero(vk==key)
        for nt in (45,110,225):
            dv=model.predict(vf[jv],raw_score=True,num_threads=1,num_iteration=nt)
            for w in (.25,.6,1.,1.4):preds[(nt,w)][vr[jv]]=np.where(vf[jv,0]+w*dv>0,i,j)
    opts=[]
    for (nt,w),pr in preds.items():
        m=measure(vy,pr);opts.append(dict(trees=nt,mix=w,acc=m['accuracy'],f1=m['macro_f1']))
    o=max(opts,key=lambda m:(m['acc'],m['f1']))
    dump(path/'lock.json',dict(mode=mode,parent=parent,anchor=json.loads((P/'runs'/parent/'lock.json').read_text())['anchor'],
         used=used,choice=o,options=opts,training=target,training_rows=len(truth)))
    print('family probabilities',anchor,mode,o,flush=True)
def load(path):
    c=json.loads((path/'lock.json').read_text());return c,bank(c['mode']),{k:lgb.Booster(model_file=str(path/f'{k}.txt')) for k in c['used']}
def direct(x,s,top,z,c,nets,heads):
    pair,k,gap,third=risks(top,z);pr=pair[:,0].copy();rr=np.flatnonzero(np.isin(k,c['used'])&(gap<6))
    if not len(rr) or c['choice']['mix']==0:return pr
    f=mat(x[rr],s[rr],pair[rr],gap[rr],third[rr],nets,c['mode'])
    for key,head in heads.items():
        use=np.flatnonzero(k[rr]==key)
        if not len(use):continue
        i,j=divmod(key,53);v=head.predict(f[use],raw_score=True,num_threads=1,num_iteration=c['choice']['trees'])
        pr[rr[use]]=np.where(f[use,0]+v*c['choice']['mix']>0,i,j)
    return pr
def apply(part,spec):
    c,nets,heads=load(P/'runs'/('calfamily_'+spec));top,z=adjusted(part,c['parent']);ix,x,s,_=source(part);pr=np.empty(len(ix),'u1')
    for lo in range(0,len(ix),4096):
        sl=slice(lo,lo+4096);i=ix[sl];pr[sl]=direct(x[i],s[i],top[sl],z[sl],c,nets,heads)
    return pr
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='bank':
            for m in sys.argv[2:]:train_bank(m)
        else:
            for m in sys.argv[2:]:fit(sys.argv[1],m)
