"""Dual coordinates for relative packet size and direction changes, with train-only sublabels."""
from shared import *
from metadata import CONF
from flights import geometry,ledger,headers
from torch import nn
from torch.nn import functional as F
import math
def tokenize(x):
    size=x[:,2].astype('i4');sign=x[:,1].astype('i4');dt=x[:,0].astype('f4');mask=sign!=0
    direction=sign<0
    mtu=np.where(direction,np.where(sign<0,size,0).max(1,keepdims=True),np.where(sign>0,size,0).max(1,keepdims=True))
    relative=np.minimum(255,np.maximum(0,mtu-size))
    turns=np.cumsum(np.pad((sign[:,1:]!=sign[:,:-1])&mask[:,1:],((0,0),(1,0))),axis=1).clip(0,15)
    timed=np.minimum(63,np.rint(np.log1p(dt)*6)).astype('i4')
    vals=[1+size+1501*direction,1+relative+256*direction,1+turns+16*direction,1+timed]
    return np.stack([v*mask for v in vals],axis=-1).astype('i2')
def source(part):
    root=CONF if part=='confirm' else folder(part)
    ix=read(P/'cache'/part,'ix')
    x,s=read(root,'X'),read(root,'s');e=read(P/'cache'/part,'extra') if part=='confirm' else read(root,'extra')
    return ix,x,s,e
def build(part,rows,head=False):
    fold=P/'cache'/part;ix,x,s,e=source(part)
    qs=read(fold,'header') if head else None;ev=read(fold,'events') if head else None
    out={}
    for lo in range(0,len(rows),8192):
        sub=rows[lo:lo+8192];i=ix[sub]
        xx=x[i];ss=s[i];ee=e[sub if part=='confirm' else i]
        f=[geometry(xx,ss,ee),ledger(xx,ss)]
        if head:f.append(headers(qs[sub],ev[sub]))
        for k,a in [('tok',tokenize(xx)),('f',np.column_stack(f).astype('f4'))]:
            if k not in out:out[k]=np.empty((len(rows),*a.shape[1:]),dtype=a.dtype)
            out[k][lo:lo+len(a)]=a
    return out
def sublabels(y,keys,mode,limit):
    target=np.empty(len(y),'i8');parent=[];rng=np.random.default_rng(1743)
    for c in range(int(y.max())+1):
        ids=np.flatnonzero(y==c)
        val=keys[ids,0 if mode=='root' else 1]
        uni,counts=np.unique(val,return_counts=True)
        top=uni[np.argsort(-counts)[:limit]] if mode!='none' else []
        top=[j for j in top if np.sum(val==j)>=75]
        label=np.full(len(ids),len(parent),dtype='i8');parent.append(c)
        for j in top:
            label[val==j]=len(parent);parent.append(c)
        if mode=='shuffle':rng.shuffle(label)
        target[ids]=label
    return target,np.array(parent,'i8')
class PacketNet(nn.Module):
    def __init__(self,width,count,subcount):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(n,32,padding_idx=0) for n in [3003,513,33,65]])
        self.pos=nn.Parameter(torch.randn(30,32)*.03)
        self.conv=nn.Sequential(nn.Conv1d(32,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,32,3,padding=2,dilation=2))
        self.meta=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,96),nn.SiLU())
        self.fuse=nn.Sequential(nn.Linear(32*6+96+count,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.12),nn.Linear(192,128),nn.SiLU())
        self.head=nn.Linear(128,count);self.fine=nn.Linear(128,subcount)
        nn.init.zeros_(self.head.bias);nn.init.zeros_(self.head.weight)
    def forward(self,t,f,b):
        mask=t[:,:,0]!=0
        h=sum(layer(t[:,:,j]) for j,layer in enumerate(self.emb))+self.pos
        h=h*mask[:,:,None];h=(h+self.conv(h.transpose(1,2)).transpose(1,2))*mask[:,:,None]
        p=[]
        for left in [0,10,20]:
            hh=h[:,left:left+10];mm=mask[:,left:left+10]
            p.extend([hh.sum(1)/mm.sum(1,keepdim=True).clamp_min(1),hh.amax(1)])
        joint=self.fuse(torch.cat([*p,self.meta(f),b.clamp(-24,0)/5],1));return self.head(joint),self.fine(joint)
def prep(part,allclasses,head,training=False):
    fold=P/'cache'/part;y=np.asarray(read(fold,'y'),'i8');z=read(fold,'score')
    group=np.arange(53) if allclasses else GROUP
    if allclasses:rows=np.arange(len(y))
    else:rows=np.flatnonzero(np.isin(y if training else z.argmax(1),group))
    d=build(part,rows,head);b=z[rows][:,group].copy()
    b-=b.max(1,keepdims=True)
    d.update(b=b,y=y[rows],rows=rows);return d
def ready(batch,avg,std):
    return [torch.from_numpy(batch['tok']),torch.from_numpy(np.clip((batch['f']-avg)/std,-8,8)),torch.from_numpy(batch['b'])]
@torch.inference_mode()
def output(net,inp):
    net.eval()
    return torch.cat([net(t.long(),f,b)[0] for t,f,b in zip(*(v.split(768) for v in inp))]).numpy()
def fit(name,epochs):
    allclasses=name.startswith('all');head='hdr' in name; mode=name.split('_')[-1]
    a=prep('train',allclasses,head,True);v=prep('valid',allclasses,head)
    group=np.arange(53) if allclasses else GROUP
    yy=np.argmax(a['y'][:,None]==group,1)
    keys=read(P/'cache/train','subtype')[a['rows']]
    fy,parent=sublabels(yy,keys,mode,12 if allclasses else 36)
    avg=a['f'][::5].mean(0,dtype='f8').astype('f4');std=np.maximum(.01,a['f'][::5].std(0,dtype='f8')).astype('f4')
    train=ready(a,avg,std);valid=ready(v,avg,std);del a['f'],v['f']
    y=torch.from_numpy(yy);fine=torch.from_numpy(fy)
    torch.manual_seed(3802);gen=torch.Generator().manual_seed(6034)
    model=PacketNet(len(avg),len(group),len(parent));opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.015)
    path=P/'runs';path.mkdir(exist_ok=True);best=-np.inf
    base=read(P/'cache/valid','score').argmax(1);truth=read(P/'cache/valid','y')
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(y),generator=gen)
        for g in opt.param_groups:g['lr']=.0008*(.16+.84*(1+math.cos(epoch*math.pi/epochs))/2)
        for ids in order.split(512):
            t,f,b=(vv[ids] for vv in train)
            residual,sub=model(t.long(),f,b)
            loss=F.cross_entropy(b+residual,y[ids])
            if mode!='none':loss=loss+.32*F.cross_entropy(sub,fine[ids])
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
        if epoch in {1,3,5,epochs-1}:
            delta=output(model,valid);opts=[]
            for w in [0,.25,.5,.75,1.]:
                p=base.copy();p[v['rows']]=group[(v['b']+w*delta).argmax(1)]
                opts.append(dict(mix=w,acc=float((p==truth).mean()),net=int((p==truth).sum()-(base==truth).sum())))
            choice=max(opts,key=lambda z:z['acc'])
            if choice['acc']>best:
                best=choice['acc']
                ck=dict(state=model.state_dict(),mean=torch.from_numpy(avg),std=torch.from_numpy(std),group=torch.tensor(group),
                    subcount=len(parent),choice=choice,epoch=epoch+1,header=head)
                torch.save(ck,path/(name+'.pt'));dump(path/(name+'.json'),dict(choice=choice,epoch=epoch+1))
            print(name,epoch+1,choice,flush=True)
def apply(part,name):
    ck=torch.load(P/'runs'/(name+'.pt'),map_location='cpu',weights_only=True)
    group=ck['group'].numpy();d=prep(part,len(group)==53,ck['header'])
    inp=ready(d,ck['mean'].numpy(),ck['std'].numpy())
    model=PacketNet(len(ck['mean']),len(group),ck['subcount']);model.load_state_dict(ck['state'])
    delta=output(model,inp);p=read(P/'cache'/part,'score').argmax(1);p[d['rows']]=group[(d['b']+ck['choice']['mix']*delta).argmax(1)]
    return p
if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        for name in sys.argv[1:]:fit(name,6 if name.startswith('all') else 8)
