"""A small standalone classifier with two packet clocks and an optional training-only subtype loss."""
from shared import *
from sequence import source
from slim import PacketOrder
from torch import nn
from torch.nn import functional as F
import math

HERE=P/'packet_transformer';HERE.mkdir(exist_ok=True)
class Attention(nn.Module):
    def __init__(self,width):
        super().__init__();self.pre=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width)
        self.merge=nn.Linear(width,width);self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x,valid):
        n,l,d=x.shape
        qim=self.qkv(self.pre(x)).reshape(n,l,3,4,d//4).permute(2,0,3,1,4)
        q,k,v=qim[0],qim[1],qim[2]
        score=(q@k.transpose(-1,-2))*(d//4)**-.5
        weights=score.masked_fill(~valid[:,None,None,:],-10000.).softmax(-1)
        x=x+self.merge((weights@v).transpose(1,2).reshape(n,l,d));return x+self.ff(x)

class DualClock(nn.Module):
    def __init__(self,aux,width=64):
        super().__init__();self.aux=aux;self.width=width
        self.size=nn.Embedding(3003,width,padding_idx=0);self.relative=nn.Embedding(258,width,padding_idx=0)
        self.gap=nn.Embedding(65,width,padding_idx=0);self.sent=nn.Embedding(31,width);self.received=nn.Embedding(31,width)
        self.seqpos=nn.Parameter(torch.randn(30,width)*.03)
        self.stats=nn.Sequential(nn.Linear(307,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,width))
        self.ord=PacketOrder();self.layers=nn.ModuleList([Attention(width),Attention(width)])
        self.final=nn.Sequential(nn.LayerNorm(width*4),nn.Linear(width*4,160),nn.GELU(),nn.Dropout(.12))
        self.out=nn.Linear(160,53);self.fine=nn.Linear(160,53*8)
    def forward(self,x,s):
        sg=x[:,1];sz=x[:,2].long();on=sg!=0;direction=sg<0
        a=(sg>0).long().cumsum(1);b=(sg<0).long().cumsum(1)
        mtu=torch.where(direction,torch.where(sg<0,sz,0).amax(1,keepdim=True),torch.where(sg>0,sz,0).amax(1,keepdim=True))
        r=(mtu-sz).clamp(0,256)+1;t=(torch.log1p(x[:,0].clamp_min(0))*6).round().long().clamp(0,63)+1
        h=self.size((sz.clamp(0,1500)+1501*direction+1)*on)+self.gap(t*on)+self.seqpos
        if self.aux!='absolute':h=h+self.sent(a)+self.received(b)+self.relative(r*on)
        context=self.stats(self.ord(x,s));h=torch.cat([context[:,None,:],h],1)
        valid=torch.cat([torch.ones_like(on[:,:1]),on],1)
        for layer in self.layers:h=layer(h,valid)
        seq=h[:,1:];p=[h[:,0],context]
        for d in (1,-1):
            mask=(sg==d)[:,:,None];p.append((seq*mask).sum(1)/mask.sum(1).clamp_min(1))
        joint=self.final(torch.cat(p,1));return self.out(joint),self.fine(joint).reshape(-1,53,8)

def source_arrays(part):
    root=P/'cache'/part
    if part=='mined':
        return np.arange(len(read(root,'y'))),read(root,'X'),read(root,'s')
    ix,x,s,e=source(part);return ix,x,s

def subtype_labels(parts,limit=7):
    out={};lookup={}
    for part in parts:
        root=P/'cache'/part;y=read(root,'y');h=read(root,'subtype')[:,1];v=np.zeros(len(y),'u1')
        for c in range(53):
            rows=np.flatnonzero(y==c);key=h[rows]
            if part==parts[0]:
                uni,count=np.unique(key,return_counts=True);top=np.argsort(-count)[:limit]
                lookup[c]=[uni[i] for i in top if count[i]>=80]
            for j,k in enumerate(lookup[c],1):v[rows[key==k]]=j
        out[part]=v
    return out

def inputs(part,rows,dev):
    ix,x,s=source_arrays(part);at=ix[rows]
    return torch.from_numpy(x[at].astype('f4')).to(dev),torch.from_numpy(s[at].astype('f4')).to(dev)

@torch.inference_mode()
def scores(net,part,rows,dev):
    net.eval();ix,x,s=source_arrays(part);chunks=[]
    for lo in range(0,len(rows),768):
        at=ix[rows[lo:lo+768]]
        xx=torch.from_numpy(x[at].astype('f4')).to(dev);ss=torch.from_numpy(s[at].astype('f4')).to(dev)
        chunks.append(net(xx,ss)[0].cpu().numpy())
    return np.concatenate(chunks)

def fit(mode,dev):
    torch.manual_seed(26841);rng=np.random.default_rng(657381)
    net=DualClock(mode).to(dev);op=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.025)
    val=read(P/'cache/valid','y');take=np.sort(rng.choice(len(val),100000,replace=False))
    pri=np.bincount(read(P/'cache/train','y'),minlength=53)+1;lp=np.log(pri/pri.sum()).astype('f4')
    rates=np.array(json.loads((P/'cache/mined/cohort_ready.json').read_text())['rate'])
    adjust=torch.tensor(np.log(rates),dtype=torch.float32,device=dev)
    cfg=[('mined',420000),('mined',550000),('mined',550000),('mined',650000),('mined',650000),
         ('trainplus',380000),('trainplus',420000),('trainplus',450000),('trainplus',500000)]
    xx={k:source_arrays(k) for k in ['mined','trainplus']}
    labels={k:read(P/'cache'/k,'y') for k in xx}
    subs=subtype_labels(list(xx)) if mode=='subtype' else {}
    teacher=read(P/'cache/trainplus','score');correction=read(P/'cache/trainplus','graph_aligned_choice')
    best=-1;dst=HERE/mode
    for ep,(part,num) in enumerate(cfg):
        net.train();ix,x,s=xx[part];y=labels[part];selection=rng.choice(len(y),min(num,len(y)),replace=False)
        # Preserve disk locality by shuffling contiguous groups of a few thousand
        # selected rows. Within a group both packet and label order are random.
        selection.sort();groups=np.array_split(selection,max(1,len(selection)//4096));order=rng.permutation(len(groups))
        op.param_groups[0]['lr']=.0009*(.12+.88*(1+math.cos(ep*math.pi/len(cfg)))/2)
        for bidx in order:
            group=groups[bidx];rng.shuffle(group)
            for lo in range(0,len(group),384):
                rows=group[lo:lo+384];at=ix[rows];X=torch.from_numpy(x[at].astype('f4')).to(dev);S=torch.from_numpy(s[at].astype('f4')).to(dev)
                yy=torch.from_numpy(y[rows].astype('i8')).to(dev);out,sub=net(X,S)
                loss=F.cross_entropy(out+(adjust if part=='mined' else 0),yy)
                if part=='trainplus':
                    tz=teacher[rows].copy();ids=np.argsort(-tz,kind='stable')[:,:4]
                    from scipy.special import logsumexp
                    q=np.take_along_axis(tz,ids,1);new=q+correction[rows]
                    new+=logsumexp(q,axis=1,keepdims=True)-logsumexp(new,axis=1,keepdims=True)
                    np.put_along_axis(tz,ids,new,1)
                    soft=torch.from_numpy(tz).to(dev);loss=.36*loss-.64*4*((soft/2).softmax(1)*(out/2).log_softmax(1)).sum(1).mean()
                if mode=='subtype':loss+=.13*F.cross_entropy(sub[torch.arange(len(rows),device=dev),yy],torch.from_numpy(subs[part][rows].astype('i8')).to(dev))
                op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);op.step()
        pred=scores(net,'valid',take,dev);opts=[]
        for tilt in [-.25,0,.2,.4]:
            p=(pred-tilt*lp).argmax(1);v=measure(val[take],p);opts.append(dict(tilt=tilt,acc=v['accuracy'],f1=v['macro_f1']))
        c=max(opts,key=lambda o:o['acc'])
        if c['acc']>best:
            best=c['acc'];torch.save(dict(state={k:v.cpu() for k,v in net.state_dict().items()},lp=torch.from_numpy(lp),choice=c,epoch=ep+1),dst.with_suffix('.pt'))
        dump(HERE/(mode+f'_ep{ep+1}.json'),dict(choice=c,options=opts,rows=num,source=part))
        print(mode,ep+1,c,flush=True)
    dump(dst.with_suffix('.done.json'),dict(epochs=len(cfg),validation_rows=len(take)))

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[2:]:fit(mode,sys.argv[1])
