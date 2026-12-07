"""Fit the same four-label packet-relationship graph using December and January only."""
from forward_pairs_data import DIR,MONTHS
from shared import *
from crossfit import EDGES,extra,solve
from forward_choices import estimates
import lightgbm as lgb
import time
def wait(mo):
    while not (DIR/mo/'ready.json').exists():time.sleep(7)
def dataset(months):
    for m in months:wait(m)
    sz=[len(read(DIR/m,'y')) for m in months]
    allz=np.concatenate([read(DIR/m,'score') for m in months]);y=np.concatenate([read(DIR/m,'y') for m in months])
    tag=np.repeat(np.arange(len(months)),sz);fields=[read(DIR/m,'features') for m in months]
    top=np.argsort(-allz,axis=1,kind='stable')[:,:4];z=np.take_along_axis(allz,top,1);z-=z[:,:1]
    keys=[];loc=[];edges=[];signs=[]
    for e,(a,b) in enumerate(EDGES):
        rows=np.flatnonzero((z[:,1]>-10)&(z[:,b]>-12))
        left=top[rows,a];right=top[rows,b];keys.append(np.minimum(left,right)*53+np.maximum(left,right));loc.append(rows)
        edges.append(np.full(len(rows),e,'u1'));signs.append(np.where(left<right,1,-1))
    k=np.concatenate(keys);o=np.argsort(k,kind='stable');beg=np.r_[0,np.bincount(k,minlength=2809).cumsum()]
    return dict(y=y,mo=tag,fields=fields,begin=np.r_[0,np.cumsum(sz)],top=top,z=z,score=allz,loc=np.concatenate(loc)[o],edge=np.concatenate(edges)[o],sign=np.concatenate(signs)[o],beg=beg)
def positions(data,k,fit=False):
    ss=np.arange(*data['beg'][k:k+2]);rows=data['loc'][ss];e=data['edge'][ss];sg=data['sign'][ss];i,j=divmod(k,53)
    if fit:
        y=data['y'][rows];u=np.flatnonzero((y==i)|(y==j))
        if len(u)>85000:u=np.sort(np.random.default_rng(91274+k).choice(u,85000,False))
        rows,e,sg=rows[u],e[u],sg[u]
    return rows,e,sg

def features(data,k,rows,e,sg,selected):
    i,j=divmod(k,53);s=data['score'][rows];hi=s.max(1)
    base=np.column_stack([s[:,i]-s[:,j],s[:,i]-hi,s[:,j]-hi,np.log(np.exp(s-hi[:,None]).sum(1)),extra(data['z'],rows,e,sg)])
    if selected is not None and not len(selected):return base.astype('f4')
    pieces=[]
    for b,f in enumerate(data['fields']):
        ix=np.flatnonzero(data['mo'][rows]==b);z=f[rows[ix]-data['begin'][b]]
        pieces.append(z if selected is None else z[:,selected])
    return np.column_stack([base,np.concatenate(pieces)]).astype('f4') if len(pieces)==1 or np.all(data['mo'][rows][1:]>=data['mo'][rows][:-1]) else _ordered(base,pieces,data['mo'][rows])
def _ordered(base,values,months):
    mat=np.empty((len(base),values[0].shape[1]),'f4')
    for m,v in enumerate(values):mat[months==m]=v
    return np.column_stack([base,mat]).astype('f4')

def select_fields(data,k,rows,e,sg,mode):
    nf=data['fields'][0].shape[1]
    if mode=='score':return np.array([],'i4')
    if mode=='basic':return np.arange(35)
    if mode=='aligned':return None
    rng=np.random.default_rng(16731+k);ix=np.sort(rng.choice(len(rows),min(10000,len(rows)),False))
    rows,e,sg=rows[ix],e[ix],sg[ix];f=features(data,k,rows,e,sg,None);x=f[:,-nf:];y=data['y'][rows]==k//53;mo=data['mo'][rows]
    margin=np.digitize(f[:,0],[-3.,-.7,.7,3.]);q=[]
    for m in (0,1):
        parts=[];weights=[]
        for rank in range(5):
            mask=(mo==m)&(margin==rank);a=x[mask&y];b=x[mask&~y];n=min(len(a),len(b))
            if n<6:continue
            # Robust standardized two-class differences after matching original confidence.
            scale=np.std(np.r_[a,b],axis=0)+1.e-3
            parts.append(((a.mean(0)-b.mean(0))/scale).clip(-3,3));weights.append(np.sqrt(n))
        q.append(np.average(parts,weights=weights,axis=0) if parts else np.zeros(nf))
    a,b=q
    if mode=='stable':importance=np.where(a*b>0,np.minimum(abs(a),abs(b)),0)
    elif mode=='pooled':importance=(abs(a)+abs(b))*.5
    else:importance=rng.random(nf)
    return np.sort(np.argsort(-importance,kind='stable')[:64])

def score_all(data,path,records):
    n=len(data['y']);delta=np.zeros((n,6),'f4');weight=np.zeros_like(delta)
    for r in records:
        k=r['key'];net=lgb.Booster(model_file=str(path/f'{k}.txt'));rows,e,sg=positions(data,k)
        selected=np.array(r['fields'],'i4') if r['fields'] is not None else None
        for lo in range(0,len(rows),8192):
            sl=slice(lo,lo+8192);rr,ee,ss=rows[sl],e[sl],sg[sl]
            f=features(data,k,rr,ee,ss,selected);delta[rr,ee]=ss*net.predict(f,raw_score=True,num_threads=1)
            weight[rr,ee]=r['minor']/(r['minor']+100)
    pieces=(np.arange(n),data['top'],data['z'],delta,weight)
    return {lam:solve(pieces,'closest',lam) for lam in (.2,1.)}

def predict(data,corr,w):
    return data['top'][np.arange(len(data['y'])),(data['z']+w*corr).argmax(1)].astype('u1')
def run(mode):
    path=DIR/mode;path.mkdir(exist_ok=True);lock=path/'lock.json'
    if not lock.exists():
        tr=dataset(MONTHS[:2]);hist=np.zeros(2809)
        for k in np.flatnonzero(np.diff(tr['beg'])):
            r,e,sg=positions(tr,int(k),True);t=tr['y'][r];i,j=divmod(int(k),53)
            if min((t==i).sum(),(t==j).sum())>=40:
                top=tr['top'][r,0];hist[k]=((top!=t)&((top==i)|(top==j))).sum()
        records=[]
        for k in np.argsort(-hist)[:85]:
            k=int(k)
            if hist[k]<12:break
            r,e,sg=positions(tr,k,True);yy=tr['y'][r]==k//53;sel=select_fields(tr,k,r,e,sg,mode)
            f=features(tr,k,r,e,sg,sel);ds=lgb.Dataset(f,label=yy.astype('i4'),init_score=f[:,0].astype('f8'))
            net=lgb.train(dict(objective='binary',learning_rate=.045,num_leaves=19,min_data_in_leaf=max(20,min(85,len(r)//160)),max_bin=63,
                bagging_fraction=.85,bagging_freq=1,feature_fraction=.74,num_threads=2,verbosity=-1,force_col_wise=True,seed=34707),ds,num_boost_round=155)
            net.save_model(str(path/f'{k}.txt'));records.append(dict(key=k,n=len(r),minor=int(min(yy.sum(),(~yy).sum())),fields=None if sel is None else sel.tolist()))
        del tr
        va=dataset(['202502']);adj=score_all(va,path,records);opts=[]
        for lam,d in adj.items():
            for w in (0.,.4,.75,1.,1.4,1.8):
                v=measure(va['y'],predict(va,d,w));opts.append(dict(reg=lam,w=w,acc=v['accuracy'],f1=v['macro_f1']))
        eligible=[v for v in opts if v['f1']>=opts[0]['f1']]
        opt=max(eligible,key=lambda v:(v['acc'],v['f1']))
        dump(lock,dict(choice=opt,options=opts,records=records,fit=['202412','202501'],development='202502',feature_scheme=mode));print('forward graph lock',mode,opt,flush=True)
    cfg=json.loads(lock.read_text());result={};opt=cfg['choice']
    for m in MONTHS[3:]:
        d=dataset([m]);y=d['y'];day=read(DIR/m,'day');z=score_all(d,path,cfg['records'])[opt['reg']]
        p=predict(d,z,opt['w']);old=d['top'][:,0];t=len(np.unique(day));draw=np.vstack([np.ones(t),np.random.default_rng(74461+int(m)).multinomial(t,np.full(t,1/t),size=1000)])
        a=estimates(y,p[None,:],day,draw);b=estimates(y,old[None,:],day,draw);delta=100*(a-b)
        result[m]=dict(rows=len(p),classes=len(np.unique(y)),acc=a[0,0],f1=a[0,1],base_acc=b[0,0],base_f1=b[0,1],delta_pp=delta[0],day95_pp=np.quantile(delta[1:],[.025,.975],axis=0).T)
        np.save(path/(m+'_pred.npy'),p);dump(path/'future.json',result);print('forward graph',mode,m,result[m]['acc'],result[m]['f1'],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[1:]:run(mode)
