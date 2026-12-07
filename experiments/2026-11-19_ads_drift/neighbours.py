"""Learn a service metric and retrieve independently labelled, similar flow shapes.

The metric and the reference bank use only the mined training fold. A different
training fold calibrates neighbour evidence against the frozen shortlist.
"""
from shared import *
from exchange import design as packet_design
from graph_scan import scan
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
import lightgbm as lgb
import fcntl
import os
import time

ROOT=P/'neighbours';ROOT.mkdir(exist_ok=True)
def faiss_lib():
    try:import faiss
    except ImportError:
        sys.path.insert(0,'/private/tmp/quic53_neighbour_lib');import faiss
    faiss.omp_set_num_threads(2);return faiss

class PacketMetric(nn.Module):
    def __init__(self,width,variant):
        super().__init__();self.variant=variant
        self.project=nn.Sequential(nn.Linear(width,240),nn.LayerNorm(240),nn.SiLU(),
            nn.Linear(240,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,48))
        self.cell=nn.Parameter(torch.randn(53,6,48)*.1)

    def forward(self,x):
        h=F.normalize(self.project(x),dim=1)
        z=(h@F.normalize(self.cell,dim=2).flatten(0,1).T).reshape(-1,53,6)*17
        return h,torch.logsumexp(z,2),z

def normalization(mode):
    root=P/'cache/mined';ix=np.arange(0,len(read(root,'y')),103)
    f=packet_design('mined',ix,mode)
    a=f.mean(0,dtype='f8').astype('f4');b=np.maximum(.015,f.std(0,dtype='f8')).astype('f4')
    return a,b

def targets(mode):
    p=P/'cache/mined';y=read(p,'y');h=read(p,'subtype')[:,1];v=np.zeros(len(y),'u1')
    for c in range(53):
        rows=np.flatnonzero(y==c);vals=h[rows];k,n=np.unique(vals,return_counts=True)
        for j,i in enumerate(np.argsort(-n)[:5],1):
            if n[i]>=75:v[rows[vals==k[i]]]=j
    return v

def input_features(name,rows,mode,mean,sd):
    return torch.from_numpy(np.clip((packet_design(name,rows,mode)-mean)/sd,-8,8))

@torch.inference_mode()
def feature(net,part,rows,kind,mean,sd):
    net.eval();h,z,_=net(input_features(part,rows,kind,mean,sd));return h.numpy(),z.numpy()

def fit_metric(name):
    kind,variant=name.split('_');dst=ROOT/name;dst.mkdir(exist_ok=True)
    if (dst/'metric_ready.json').exists():return
    torch.manual_seed(54623);rng=np.random.default_rng(1974);a,s=normalization(kind)
    m=PacketMetric(len(a),variant);op=torch.optim.AdamW(m.parameters(),lr=.0013,weight_decay=.016)
    y=read(P/'cache/mined','y');vy=read(P/'cache/valid','y')
    vix=np.sort(rng.choice(len(vy),80000,replace=False))
    sub=targets(variant) if variant=='subtype' else None
    rates=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate'])
    lograte=torch.from_numpy(np.log(rates).astype('f4'));best=-1.
    groups=np.arange(0,len(y),6144)
    for ep,number in enumerate([90,115,140,160,200,210,240,245]):
        m.train();op.param_groups[0]['lr']=.0011*(1-.88*ep/8)
        for start in rng.choice(groups,size=number,replace=False):
            ix=np.arange(start,min(start+6144,len(y)));rng.shuffle(ix)
            for rows in np.array_split(ix,max(1,len(ix)//768)):
                f=input_features('mined',rows,kind,a,s);yy=torch.from_numpy(y[rows].astype('i8'))
                h,z,cells=m(f);loss=F.cross_entropy(z+lograte,yy)
                if variant=='subtype':
                    fine=cells[torch.arange(len(yy)),yy]
                    loss+=.23*F.cross_entropy(fine,torch.from_numpy(sub[rows].astype('i8')))
                op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),4);op.step()
        pred=np.concatenate([feature(m,'valid',ix,kind,a,s)[1].argmax(1) for ix in np.array_split(vix,35)])
        met=measure(vy[vix],pred);choice=dict(epoch=ep+1,acc=met['accuracy'],f1=met['macro_f1'])
        if choice['acc']>best:
            best=choice['acc'];torch.save(dict(state=m.state_dict(),mean=torch.from_numpy(a),sd=torch.from_numpy(s)),dst/'metric.pt')
            dump(dst/'dev.json',choice)
        print('metric',name,choice,flush=True)
    dump(dst/'metric_ready.json',dict(reference=len(y),development=len(vix)))

def encoder(name):
    kind,variant=name.split('_');d=ROOT/name;q=torch.load(d/'metric.pt',weights_only=True)
    a=q['mean'].numpy();s=q['sd'].numpy();m=PacketMetric(len(a),variant);m.load_state_dict(q['state'])
    return lambda part,rows:feature(m,part,rows,kind,a,s)

def reference_parts(name):
    return ['mined','train','old_archive'] if name.endswith('_balanced') else ['mined']

def index(name):
    d=ROOT/name
    if (d/'index_ready.json').exists():return
    enc=encoder(name);faiss=faiss_lib();p=P/'cache/mined';y=read(p,'y');rng=np.random.default_rng(7324)
    sample=np.sort(rng.choice(len(y),120000,replace=False))
    hh=np.concatenate([enc('mined',b)[0] for b in np.array_split(sample,40)])
    # Unit vectors and squared L2 share the same sorted neighbours. Scalar
    # quantization compresses the reference, preserving the distance scale.
    nlist=2048;idx=faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(48),48,nlist,faiss.ScalarQuantizer.QT_8bit)
    idx.cp.niter=12;idx.train(hh)
    reference_rows=0
    for part in reference_parts(name):
        n=len(read(P/'cache'/part,'y'))
        for lo in range(0,n,8192):
            rows=np.arange(lo,min(lo+8192,n));h,z=enc(part,rows);idx.add(h)
            if lo%1048576==0:print('index',name,part,lo,n,flush=True)
        reference_rows+=n
    assert idx.ntotal==reference_rows;faiss.write_index(idx,str(d/'bank.faiss'));dump(d/'index_ready.json',dict(rows=reference_rows,vectors=48,lists=nlist))

def query_rows(part):
    root=P/'cache'/part;b=read(root,'score');lst=[]
    for lo in range(0,len(b),8192):
        z=b[lo:lo+8192];v=np.partition(z,-2,axis=1)[:,-2:]
        lst.append(lo+np.flatnonzero(v[:,1]-v[:,0]<13))
    return np.concatenate(lst)

def cache(part,name):
    d=ROOT/name;dest=d/part;dest.mkdir(exist_ok=True)
    with (dest/'query.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        if (dest/'ready.json').exists():return
        enc=encoder(name);faiss=faiss_lib();idx=faiss.read_index(str(d/'bank.faiss'));idx.nprobe=4
        r=P/'cache'/part;rows=query_rows(part);bank=P/'cache/mined'
        parts=reference_parts(name)
        labels=np.concatenate([read(P/'cache'/p,'y') for p in parts]);days=np.concatenate([read(P/'cache'/p,'day') for p in parts])
        mid=np.median(days[::23]);b=read(r,'score');st={}
        if len(parts)==1:rate=np.array(json.loads((bank/'cohort_ready.json').read_text())['rate'])
        else:
            target=np.asarray(read(PREV/'cache/adapt','eligible_prior'),'f8')+1;target=target/target.sum()
            rate=np.bincount(labels,minlength=53)/len(labels)/target
        for lo in range(0,len(rows),4096):
            at=rows[lo:lo+4096];v=b[at];ids=np.argsort(-v,kind='stable')[:,:4]
            h,z=enc(part,at);dist,near=idx.search(h,32);assert (near>=0).all()
            match=labels[near,None]==ids[:,None,:]
            weights=np.exp(-np.maximum(0,dist-dist[:,:1])/(.0001+np.maximum(.00015,dist[:,-1:])*.28))
            # Correct different class inclusion probabilities in the reference.
            weights=weights/rate[labels[near]];sums=weights.sum(1).clip(1.e-9)
            f=[dist[:,[0,3,11,31]],np.take_along_axis(z,ids,1)-z.max(1,keepdims=True)]
            early=days[near]<=mid
            for k in (4,12,32):
                w=weights[:,:k];eq=match[:,:k];f.append((w[:,:,None]*eq).sum(1)/w.sum(1)[:,None])
            for mask in (early,~early):
                w=weights*mask;f.append((w[:,:,None]*match).sum(1)/np.maximum(1.e-7,w.sum(1)[:,None]))
            f.append(np.where(match,dist[:,:,None],4).min(1))
            save_block(st,dest,'feature',lo,np.column_stack(f).astype('f4'),len(rows))
        st['feature'].flush();np.save(dest/'rows.npy',rows);dump(dest/'ready.json',dict(rows=len(rows)))

def dataset(part,name,mode):
    cache(part,name);scan(part,'aligned');d=ROOT/name/part;r=P/'cache'/part
    rows=read(d,'rows');cor=read(r,'graph_aligned_choice');b=read(r,'score');f=read(d,'feature');xx=[];gg=[];ii=[]
    for lo in range(0,len(rows),8192):
        sl=slice(lo,lo+8192);at=rows[sl];v=b[at];ids=np.argsort(-v,kind='stable')[:,:4];z=np.take_along_axis(v,ids,1);z-=z[:,:1]
        g=z+cor[at];parts=[z,cor[at],ids];ff=f[sl]
        parts.append(ff[:,4:8] if mode=='param' else ff)
        xx.append(np.column_stack(parts).astype('f4'));gg.append(g);ii.append(ids.astype('u1'))
    return rows,np.concatenate(xx),np.concatenate(gg),np.concatenate(ii)

def learn(name,mode):
    d=ROOT/name;rows,x,z,ids=dataset('trainplus',name,mode);y=read(P/'cache/trainplus','y')[rows];inside=ids==y[:,None];ok=inside.any(1)
    ds=lgb.Dataset(x[ok],label=inside[ok].argmax(1),init_score=z[ok].astype('f8'))
    nt=lgb.train(dict(objective='multiclass',num_class=4,num_leaves=25,min_data_in_leaf=120,
        max_bin=95,num_threads=2,learning_rate=.05,feature_fraction=.8,bagging_fraction=.87,
        bagging_freq=1,seed=97141,verbosity=-1,force_col_wise=True),ds,num_boost_round=155)
    nt.save_model(str(d/(mode+'.txt')));del x,ds
    rows,x,z,ids=dataset('valid',name,mode);y=read(P/'cache/valid','y');base=read(P/'cache/valid','score').argmax(1);opts=[]
    for trees in (55,105,155):
        delta=nt.predict(x,raw_score=True,num_iteration=trees,num_threads=2)
        for w in (.4,.75,1.,1.3):
            p=base.copy();p[rows]=ids[np.arange(len(rows)),(z+w*delta).argmax(1)];v=measure(y,p)
            opts.append(dict(trees=trees,w=w,acc=v['accuracy'],f1=v['macro_f1']))
    best=max(opts,key=lambda q:q['acc']);dump(d/(mode+'.json'),dict(choice=best,options=opts))
    print('neighbour',name,mode,best,flush=True)

def apply(part,spec):
    name,mode=spec.rsplit('_',1);d=ROOT/name;rows,x,z,ids=dataset(part,name,mode)
    cfg=json.loads((d/(mode+'.json')).read_text())['choice'];m=lgb.Booster(model_file=str(d/(mode+'.txt')))
    p=read(P/'cache'/part,'score').argmax(1).astype('u1');delta=m.predict(x,raw_score=True,num_iteration=cfg['trees'],num_threads=2)
    p[rows]=ids[np.arange(len(rows)),(z+cfg['w']*delta).argmax(1)];return p

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:
            if name.endswith('_balanced'):
                from support_metric import fit_balanced
                fit_balanced(name)
            else:fit_metric(name)
            index(name)
            for mode in ('knn','param'):learn(name,mode)
