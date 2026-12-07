"""Hierarchical residual logits for services that contain distinct domain families.

Domain sublabels supervise the training loss only. At prediction time the
network estimates every component from packet and optional handshake features.
"""
from shared import *
from sequence import tokenize,source
from flights import headers
from torch import nn
from torch.nn import functional as F
import math

def partition(y,hashed,mode):
    children=[];parent=[];priors=[];target=np.zeros(len(y),'i8');rng=np.random.default_rng(67010)
    for c in range(53):
        rows=np.flatnonzero(y==c);v=hashed[rows,1]
        keys,count=np.unique(v,return_counts=True);order=np.argsort(-count,kind='stable')
        limit=64 if c in GROUP else 12
        vocab=keys[order[:limit]][count[order[:limit]]>=70] if mode!='flat' else []
        local=np.zeros(len(rows),'i8')
        for j,k in enumerate(vocab,1):local[v==k]=j
        if mode=='shuffle':rng.shuffle(local)
        nsub=len(vocab)+1;offset=len(parent)
        parent.extend([c]*nsub);target[rows]=local+offset
        prior=np.bincount(local,minlength=nsub)+.5;priors.extend(np.log(prior/prior.sum()))
        children.append(nsub)
    return target,np.array(parent,'i8'),np.array(priors,'f4'),children

def features(part,rows,kind):
    p=P/'cache'/part;ix,x,s,e=source(part);xx=x[ix[rows]]
    f=read(p,'exchange')[rows].astype('f4')
    cols=[f]
    if kind in ('header','tls'):cols.append(headers(read(p,'header')[rows],read(p,'events')[rows]))
    if kind=='tls':cols.append(read(p,'tls_type')[rows])
    a=np.column_stack(cols) if len(cols)>1 else f
    return tokenize(xx),a

class Experts(nn.Module):
    def __init__(self,width,parent,prior):
        super().__init__();self.register_buffer('parent',parent);self.register_buffer('prior',prior)
        self.emb=nn.ModuleList(nn.Embedding(n,24,padding_idx=0) for n in [3003,513,33,65])
        self.pos=nn.Parameter(torch.randn(30,24)*.02)
        self.conv=nn.Sequential(nn.Conv1d(24,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,32,3,padding=2,dilation=2),nn.SiLU())
        self.meta=nn.Sequential(nn.Linear(width,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,112),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(192+112+53,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.10),nn.Linear(192,128),nn.SiLU())
        self.coarse=nn.Linear(128,53);self.sub=nn.Linear(128,len(parent))
        nn.init.zeros_(self.coarse.weight);nn.init.zeros_(self.coarse.bias)
        nn.init.zeros_(self.sub.weight);nn.init.zeros_(self.sub.bias)

    def forward(self,t,f,b):
        m=t[:,:,0]!=0;h=(self.pos+sum(emb(t[:,:,i]) for i,emb in enumerate(self.emb)))*m[:,:,None]
        h=self.conv(h.transpose(1,2)).transpose(1,2)*m[:,:,None]
        h=h.reshape(-1,3,10,32);num=m.reshape(-1,3,10,1).sum(2).clamp_min(1)
        h=torch.cat([h.sum(2)/num,h.amax(2)],2).flatten(1)
        enc=self.fuse(torch.cat([h,self.meta(f),b.clamp(-30,0)/5],1))
        # One stable logsumexp per parent using segment sums, including rare apps.
        child=self.sub(enc)+self.prior
        index=self.parent.expand(len(child),-1)
        top=torch.full_like(b,-1.e8).scatter_reduce(1,index,child.detach(),reduce='amax')
        val=torch.zeros_like(b).scatter_add(1,index,(child-top.gather(1,index)).exp()).clamp_min(1.e-8).log()+top
        return self.coarse(enc)+val,child-val[:,self.parent]

def normalization(kind):
    n=len(read(P/'cache/train','y'));rows=np.arange(0,n,13)
    pieces=[features('train',a,kind)[1] for a in np.array_split(rows,20)]
    f=np.concatenate(pieces);return f.mean(0,dtype='f8').astype('f4'),np.maximum(.02,f.std(0,dtype='f8')).astype('f4')

def group_batches(part,kind,avg,std):
    cache=P/'cache'/part;n=len(read(cache,'y'));key=cache/('mix_'+kind)
    token=cache/'mix_tok.npy';fpath=key.with_suffix('.npy');marker=key.with_suffix('.ready')
    if not marker.exists():
        # File-backed tensors avoid transient memory spikes during full evaluation.
        dst=np.lib.format.open_memmap(fpath,mode='w+',dtype='f2',shape=(n,len(avg)))
        write_tok=not token.exists();tgt=np.lib.format.open_memmap(token,mode='w+',dtype='i2',shape=(n,30,4)) if write_tok else None
        for start in range(0,n,4096):
            rows=np.arange(start,min(n,start+4096));t,f=features(part,rows,kind)
            dst[rows]=np.clip((f-avg)/std,-8,8).astype('f2')
            if write_tok:tgt[rows]=t
        dst.flush()
        if write_tok:tgt.flush()
        marker.touch()
    return np.load(token,mmap_mode='r'),np.load(fpath,mmap_mode='r'),read(cache,'score')

def inputs(t,f,b,rows):
    ss=np.array(b[rows],dtype='f4');ss-=ss.max(1,keepdims=True)
    return torch.from_numpy(np.array(t[rows],dtype='i4')),torch.from_numpy(np.array(f[rows],dtype='f4')),torch.from_numpy(ss)

@torch.inference_mode()
def predict_deltas(net,data):
    t,f,b=data;ds=np.empty((len(t),53),'f4');net.eval()
    for lo in range(0,len(t),768):
        sl=slice(lo,lo+768);ts,fs,bs=inputs(t,f,b,sl)
        ds[sl]=net(ts,fs,bs)[0].numpy()
    return ds

def fit(name,epochs=8):
    kind,mode=name.split('_');path=P/'runs'/('mixture_'+name)
    avg,std=normalization(kind)
    train=group_batches('train',kind,avg,std);valid=group_batches('valid',kind,avg,std)
    y=np.asarray(read(P/'cache/train','y'),'i8');vy=read(P/'cache/valid','y')
    sy,parent,prior,_=partition(y,read(P/'cache/train','subtype'),mode)
    target=torch.from_numpy(y);fine=torch.from_numpy(sy)
    torch.manual_seed(73987);rng=np.random.default_rng(76210)
    net=Experts(len(avg),torch.from_numpy(parent),torch.from_numpy(prior));opt=torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.02)
    best=-np.inf;vb=valid[2];control=float((vb.argmax(1)==vy).mean())
    for epoch in range(epochs):
        net.train();opt.param_groups[0]['lr']=.0009*(.12+.88*(1+math.cos(epoch*math.pi/epochs))/2)
        order=rng.permutation(len(y))
        for lo in range(0,len(y),768):
            ids=order[lo:lo+768];tt,ff,bb=inputs(*train,ids);res,cond=net(tt,ff,bb)
            loss=F.cross_entropy(bb+res,target[ids])
            if mode!='flat':loss=loss-.36*cond[torch.arange(len(ids)),fine[ids]].mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);opt.step()
        if epoch in [1,3,5,epochs-1]:
            d=predict_deltas(net,valid);options=[]
            for w in [0,.35,.65,1,1.3]:
                pred=(vb+w*d).argmax(1);m=measure(vy,pred);options.append(dict(w=w,acc=m['accuracy'],f1=m['macro_f1']))
            choice=max(options,key=lambda q:q['acc'])
            if choice['acc']>best:
                best=choice['acc'];ck=dict(state=net.state_dict(),avg=torch.from_numpy(avg),std=torch.from_numpy(std),
                   parent=torch.from_numpy(parent),prior=torch.from_numpy(prior),mix=choice['w'],epoch=epoch+1)
                torch.save(ck,path.with_suffix('.pt'));dump(path.with_suffix('.json'),dict(choice=choice,options=options,baseline=control))
            print(name,epoch+1,choice,flush=True)
    dump(path.with_suffix('.done.json'),dict(epochs=epochs))

def apply(part,name):
    kind,mode=name.split('_');ck=torch.load(P/'runs'/('mixture_'+name+'.pt'),weights_only=True)
    net=Experts(len(ck['avg']),ck['parent'],ck['prior']);net.load_state_dict(ck['state']);net.eval()
    path=P/'cache'/part;b=read(path,'score');p=np.empty(len(b),'u1')
    with torch.inference_mode():
        for lo in range(0,len(p),2048):
            rows=np.arange(lo,min(lo+2048,len(p)));t,f=features(part,rows,kind)
            ff=torch.from_numpy(np.clip((f-ck['avg'].numpy())/ck['std'].numpy(),-8,8).astype('f2').astype('f4'))
            bb=np.asarray(b[rows],'f4');bb-=bb.max(1,keepdims=True)
            delta=net(torch.from_numpy(t.astype('i4')),ff,torch.from_numpy(bb))[0].numpy()
            p[rows]=(bb+ck['mix']*delta).argmax(1)
    return p

if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        for name in sys.argv[1:]:fit(name)
