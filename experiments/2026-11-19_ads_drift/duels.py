"""Pair-specific residual decisions on flows whose leading two services disagree.

Train only on examples exposed to each particular decision. Use a third class as
an explicit neither-label in diagnostics; flipping the top two cannot fix those.
"""
from shared import *
from exchange import design
import lightgbm as lgb

def gate(part):
    path=P/'cache'/part;z=read(path,'score');keys=np.empty(len(z),'i4')
    lead=np.empty(len(z),'u1');gap=np.empty(len(z),'f4')
    for lo in range(0,len(z),10000):
        sub=z[lo:lo+10000];idx=np.argsort(-sub,kind='stable')[:,:2];sl=slice(lo,lo+len(idx))
        keys[sl]=np.min(idx,1)*53+np.max(idx,1);lead[sl]=idx[:,0];gap[sl]=sub[np.arange(len(idx)),idx[:,0]]-sub[np.arange(len(idx)),idx[:,1]]
    return keys,lead,gap

def features(part,rows,i,j,kind):
    path=P/'cache'/part;scores=[]
    for key in ['score','z','v']:
        zz=read(path,key)[rows];m=zz.max(1)
        scores.extend([zz[:,i]-zz[:,j],zz[:,i]-m,zz[:,j]-m,np.log(np.exp(zz-m[:,None]).sum(1))])
    return np.column_stack([*scores,design(part,rows,kind)]).astype('f4')

def fit(kind):
    tr=P/'cache/train';va=P/'cache/valid';dst=P/'runs'/('duel_'+kind);dst.mkdir(exist_ok=True,parents=True)
    key,bs,gap=gate('train');truth=read(tr,'y')
    vk,base,vg=gate('valid');vy=read(va,'y')
    eligible=(truth!=bs)&(gap<6);u,counts=np.unique(key[eligible],return_counts=True)
    selected=u[np.argsort(-counts,kind='stable')[:90]]
    vmargin=np.zeros(len(vy),'f4');vsign=np.zeros(len(vy),'i2');pairs=[]
    for k in selected:
        i,j=map(int,divmod(k,53))
        ix=np.flatnonzero((key==k)&(gap<9)&((truth==i)|(truth==j)))
        label=(truth[ix]==i).astype('i4')
        if min(label.sum(),len(label)-label.sum())<80:continue
        inp=features('train',ix,i,j,kind)
        ds=lgb.Dataset(inp,label=label,init_score=inp[:,0].astype('f8'))
        net=lgb.train(dict(objective='binary',learning_rate=.04,num_leaves=15,min_data_in_leaf=max(20,min(100,len(ix)//110)),
            feature_fraction=.7,bagging_fraction=.9,bagging_freq=1,max_bin=63,seed=75119,verbosity=-1,
            num_threads=2,force_col_wise=True),ds,num_boost_round=150)
        net.save_model(str(dst/f'{int(k)}.txt'))
        rows=np.flatnonzero((vk==k)&(vg<9));inp=features('valid',rows,i,j,kind)
        vmargin[rows]=net.predict(inp,raw_score=True,num_threads=2)
        vsign[rows]=np.where(base[rows]==i,1,-1)
        pairs.append(dict(k=int(k),count=len(ix),minor=int(min(label.sum(),len(label)-label.sum()))))
    # Preserve all 53 outputs. Rank candidates by population accuracy. The
    # additional conservative choice is locked on macro-F1 subject to parity.
    opts=[]
    for w in [0,.2,.4,.6,.8,1,1.25]:
        for cut in [1,2,4,8]:
            p=adjust(base,vk,vg,vmargin,vsign,w,cut);v=measure(vy,p)
            opts.append(dict(weight=w,cut=cut,acc=v['accuracy'],f1=v['macro_f1']))
    choice=max(opts,key=lambda v:v['acc'])
    fair=max([v for v in opts if v['acc']>=opts[0]['acc']],key=lambda v:v['f1'])
    dump(dst/'lock.json',dict(pairs=pairs,choice=choice,balanced=fair,options=opts))
    print(kind,len(pairs),choice,fair,flush=True)

def adjust(base,key,gap,residual,sign,w,cut):
    p=base.copy();flip=(sign!=0)&(gap<=cut)&(gap+sign*w*residual<0)
    p[flip]=key[flip]//53+key[flip]%53-base[flip]
    return p

def apply(part,kind):
    name,_,strategy=kind.partition('-');path=P/'runs'/('duel_'+name)
    cfg=json.loads((path/'lock.json').read_text());setg=cfg['balanced' if strategy=='balanced' else 'choice']
    keys,base,gaps=gate(part);margin=np.zeros(len(base),'f4');sign=np.zeros(len(base),'i2')
    for pair in cfg['pairs']:
        k=pair['k'];i,j=divmod(k,53)
        ii=np.flatnonzero((keys==k)&(gaps<=setg['cut']))
        if not len(ii):continue
        net=lgb.Booster(model_file=str(path/f'{k}.txt'))
        for rows in np.array_split(ii,max(1,(len(ii)+8191)//8192)):
            margin[rows]=net.predict(features(part,rows,i,j,name),raw_score=True,num_threads=2)
            sign[rows]=np.where(base[rows]==i,1,-1)
    return adjust(base,keys,gaps,margin,sign,setg['weight'],setg['cut'])

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for k in sys.argv[1:]:fit(k)
