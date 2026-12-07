"""Cross-fitted candidate ranking with competing apps' encrypted exchange signatures."""
from shared import *
from metadata import CONF
from sequence import source
from tokens import BINS,tokens,Evidence,update_table
from flights import geometry,ledger,headers
from scipy.special import expit
import lightgbm as lgb
def split_train():
    ix,x,s,e=source('train')
    # Keep exact directional-size patterns disjoint across lookup and ranker training.
    key=hashes(x,ix);return ((key//5)%2)==0
def build_tables(mask):
    p=P/'runs';p.mkdir(exist_ok=True)
    f=P/'cache/train';day=read(f,'day');mid=int(np.median(day[mask]))
    tables=[np.zeros((BINS,53),'u4') for _ in range(2)]
    counts=np.zeros((2,53),'i8')
    ix,x,s,e=source('train');truth=read(f,'y')
    for rows in np.array_split(np.flatnonzero(mask),160):
        jj=ix[rows];tok,valid=tokens(x[jj],s[jj],e[jj]);y=truth[rows]
        for k,m in enumerate([day[rows]<=mid,day[rows]>mid]):
            counts[k]+=np.bincount(y[m],minlength=53);update_table(tables[k],tok[m],valid[m],y[m])
    np.savez(p/'evidence_tables.npz',early=tables[0],late=tables[1],counts=counts)
def evidence():
    with np.load(P/'runs/evidence_tables.npz') as f:return Evidence(f['early'],f['late'],f['counts'])
def design(rows,part,obj,kind):
    fold=P/'cache'/part;ix,x,s,e=source(part);ii=ix[rows];xx=x[ii];ss=s[ii];ee=e[rows if part=='confirm' else ii]
    b=read(fold,'score')[rows];z=read(fold,'z')[rows];v=read(fold,'v')[rows]
    ids=np.argsort(-b,axis=1,kind='stable')[:,:6]
    gaps=np.take_along_axis(b,ids,axis=1);gaps-=gaps[:,:1]
    use=(gaps[:,1]>-6)|(z.argmax(1)!=v.argmax(1))
    ids=ids[use];gaps=gaps[use];n=len(ids);ii=rows[use]
    if not n:return ii,ids,gaps,None
    parts=[ids, np.broadcast_to(np.arange(6),(n,6))]
    for logits in [b[use],z[use],v[use]]:
        val=np.take_along_axis(logits,ids,axis=1)
        parts.extend([val-val.max(1,keepdims=True),val-val.mean(1,keepdims=True)])
    xx,ss,ee=xx[use],ss[use],ee[use]
    if kind!='scores':
        keys,mask=tokens(xx,ss,ee);ev=obj.compare(keys,mask,ids)
        parts.extend(ev.transpose(2,0,1))
        f=np.column_stack([shape_features(xx,ss,ee),ledger(xx,ss)[:,::3]])
        if 'header' in kind:f=np.column_stack([f,headers(read(fold,'header')[ii],read(fold,'events')[ii])])
        parts.extend(np.broadcast_to(col[:,None],ids.shape) for col in f.T)
    out=np.column_stack([a.ravel() for a in parts]).astype('f4')
    return ii,ids,gaps,out
def chunks(rows,n=1200):
    for lo in range(0,len(rows),n):yield rows[lo:lo+n]
def fit(kind,obj,rows):
    path=P/'runs';dest=P/'cache'/('design_'+kind+'.npy');trainlabels=read(P/'cache/train','y')
    # Preallocate by the number of eligible rows to avoid a second in-memory copy.
    bb=read(P/'cache/train','score');zz=read(P/'cache/train','z');vv=read(P/'cache/train','v')
    count=0
    for a in chunks(rows,4096):
        z=bb[a];vv2=np.partition(z,-2,axis=1)[:,-2:]
        count+=int(((vv2.max(1)-vv2.min(1)<6)|(zz[a].argmax(1)!=vv[a].argmax(1))).sum())
    count*=6;off=0;arr=None;label=np.empty(count,'u1')
    for r in chunks(rows):
        ii,ids,gaps,f=design(r,'train',obj,kind)
        if f is None:continue
        if arr is None:arr=np.lib.format.open_memmap(dest,mode='w+',dtype='f4',shape=(count,f.shape[1]))
        arr[off:off+len(f)]=f;label[off:off+len(f)]=(ids==trainlabels[ii,None]).ravel();off+=len(f)
    assert off==count
    ds=lgb.Dataset(arr,label=label,categorical_feature=[0],free_raw_data=True)
    net=lgb.train(dict(objective='binary',num_leaves=47,min_data_in_leaf=95,learning_rate=.055,max_bin=95,
        feature_fraction=.85,bagging_fraction=.9,bagging_freq=1,verbosity=-1,num_threads=3,force_col_wise=True,seed=48425),ds,num_boost_round=320)
    net.save_model(str(path/f'evidence_{kind}.txt'))
    del ds,arr
    pred=pred_parts(net,obj,kind,'valid')
    truth=read(P/'cache/valid','y');base=read(P/'cache/valid','score').argmax(1);opts=[]
    for mix in [0,.25,.5,.75,1,1.25]:
        for bias in [-.12,0,.12]:
            p=choose(base,pred,mix,bias)
            opts.append(dict(mix=mix,bias=bias,acc=float((p==truth).mean()),f1=measure(truth,p)['macro_f1']))
    choice=max(opts,key=lambda r:r['acc']);dump(path/f'evidence_{kind}.json',dict(choice=choice,options=opts));print(kind,choice,flush=True)
def pred_parts(net,obj,kind,part):
    n=len(read(P/'cache'/part,'y'));pieces=[[] for _ in range(4)]
    for r in chunks(np.arange(n)):
        ii,ids,gaps,f=design(r,part,obj,kind)
        if f is None:continue
        score=net.predict(f,raw_score=True,num_threads=3).reshape(-1,6)
        for a,v in zip(pieces,[ii,ids,gaps,score]):a.append(v)
    return [np.concatenate(a) for a in pieces]
def choose(base,pieces,mix,bias):
    ii,ids,gaps,score=pieces
    prior=np.load(PREV/'cache/adapt/eligible_prior.npy')+1;lp=np.log(prior/prior.sum())
    val=(1-mix)*gaps+mix*(score-score.max(1,keepdims=True))-bias*lp[ids]
    p=base.copy();p[ii]=ids[np.arange(len(ids)),val.argmax(1)];return p
def apply(part,kind):
    o=evidence() if kind!='scores' else None
    model=lgb.Booster(model_file=str(P/'runs'/f'evidence_{kind}.txt'));choice=json.loads((P/'runs'/f'evidence_{kind}.json').read_text())['choice']
    return choose(read(P/'cache'/part,'score').argmax(1),pred_parts(model,o,kind,part),choice['mix'],choice['bias'])
if __name__=='__main__':
    with threadpool_limits(limits=3):
        split=split_train()
        if not (P/'runs/evidence_tables.npz').exists():build_tables(split)
        o=evidence()
        for kind in sys.argv[1:]:fit(kind,o,np.flatnonzero(~split))
