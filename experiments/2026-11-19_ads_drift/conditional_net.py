"""Candidate-conditioned packet evidence, trained directly on the four-way decision."""
from shared import *
from exchange import design
from torch import nn
from torch.nn import functional as F
import math

def selected(part,training):
    root=P/'cache'/part;z=read(root,'score');rows=[];ids=[];scores=[]
    for lo in range(0,len(z),8192):
        q=z[lo:lo+8192];order=np.argsort(-q,kind='stable')[:,:4];gap=np.take_along_axis(q,order,1);gap-=gap[:,:1]
        take=gap[:,1]>-9
        if training:take &= (order==read(root,'y')[lo:lo+len(q),None]).any(1)
        sel=lo+np.flatnonzero(take);rows.append(sel);ids.append(order[take])
        channels=[gap[take]]
        for k in ['z','v']:
            zz=read(root,k)[sel];channels.append(np.take_along_axis(zz,order[take],1)-zz.max(1,keepdims=True))
        scores.append(np.stack(channels,axis=-1))
    return np.concatenate(rows),np.concatenate(ids).astype('i8'),np.concatenate(scores).astype('f4')

def subtype_dict(part,rows):
    y=read(P/'cache'/part,'y')[rows];key=read(P/'cache'/part,'subtype')[rows,1];out={}
    for c in np.unique(y):
        u,n=np.unique(key[y==c],return_counts=True);order=np.argsort(-n,kind='stable');out[int(c)]=u[order[n[order]>=80][:15]]
    return out

def trainset(part,kind,mapping,aux,limit):
    rows,ids,scores=selected(part,True);root=P/'cache'/part;rng=np.random.default_rng(73472)
    if limit and len(rows)>limit:
        rr=np.sort(rng.choice(len(rows),limit,replace=False));rows,ids,scores=rows[rr],ids[rr],scores[rr]
    y=read(root,'y')[rows];target=(ids==y[:,None]).argmax(1);sub=np.zeros(len(y),'i8');key=read(root,'subtype')[rows,1]
    for c,keys in mapping.items():
        inds=np.flatnonzero(y==c)
        for j,k in enumerate(keys,1):sub[inds[key[inds]==k]]=j
        if aux=='shuffle':sub[inds]=rng.permutation(sub[inds])
    if part=='mined':
        rate=np.asarray(json.loads((root/'cohort_ready.json').read_text())['rate'])
        w=1/rate[y];w/=w.mean()
    else:w=np.ones(len(rows))
    return rows,ids,scores,target,sub,w.astype('f4')

class RankNet(nn.Module):
    def __init__(self,width):
        super().__init__();self.body=nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.SiLU(),
            nn.Dropout(.09),nn.Linear(256,160),nn.LayerNorm(160),nn.SiLU())
        self.emb=nn.Embedding(53,48)
        self.context=nn.Sequential(nn.Linear(48+3+4,96),nn.SiLU(),nn.Linear(96,160))
        self.pair=nn.Sequential(nn.Linear(160*2+48+12+4,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,80),nn.SiLU())
        self.coarse=nn.Linear(80,1);self.fine=nn.Linear(80,16)
        nn.init.zeros_(self.coarse.weight);nn.init.zeros_(self.coarse.bias)
    def forward(self,f,ids,scores):
        n=f.shape[0];shape=self.body(f)[:,None,:]
        rank=torch.eye(4,device=f.device).expand(n,4,4);em=self.emb(ids);s=scores.clamp(-30,0)/5
        gate=self.context(torch.cat([em,s,rank],2)).tanh()+1
        evidence=shape*gate
        centered=evidence-evidence.mean(1,keepdim=True)
        h=self.pair(torch.cat([evidence,centered,em,s.reshape(n,1,12).expand(n,4,12),rank],2))
        return self.coarse(h).squeeze(-1),self.fine(h)

def scaled(part,rows,kind,avg,std):
    return np.clip((design(part,rows,kind)-avg)/std,-8,8).astype('f4')

def materialize(part,rows,kind,avg,std):
    # The shortlisted rows fit in a compact RAM array. Full-test inference is
    # streamed through the same transformation instead.
    mat=np.empty((len(rows),len(avg)),'f2')
    for lo in range(0,len(rows),8192):
        ix=rows[lo:lo+8192];mat[lo:lo+len(ix)]=scaled(part,ix,kind,avg,std)
    return mat

@torch.inference_mode()
def delta(net,f,ids,scores):
    net.eval();out=[]
    for lo in range(0,len(f),1024):
        sl=slice(lo,lo+1024);out.append(net(torch.from_numpy(f[sl].astype('f4')),torch.from_numpy(ids[sl]),torch.from_numpy(scores[sl]))[0].numpy())
    return np.concatenate(out)

def fit(name):
    kind,aux,size=name.split('_');sets=['train'] if size=='small' else ['train','mined']
    rows,*_=selected('train',True)
    f=design('train',rows[::12],kind);avg=f.mean(0,dtype='f8').astype('f4');std=np.maximum(.02,f.std(0,dtype='f8')).astype('f4')
    mp=subtype_dict('train',rows);dst=P/'runs'/('net_'+name);ds=[]
    for part in sets:
        r,ids,s,y,sub,w=trainset(part,kind,mp,aux,1600000 if part=='mined' else 0)
        ds.append((materialize(part,r,kind,avg,std),ids,s,y,sub,w))
    f,ids,s,y,sub,w=[np.concatenate(v) for v in zip(*ds)];del ds
    vr,vi,vs=selected('valid',False);vf=materialize('valid',vr,kind,avg,std);root=P/'cache/valid';base=read(root,'score').argmax(1);vy=read(root,'y')
    torch.manual_seed(54170);rng=np.random.default_rng(314810);net=RankNet(len(avg))
    op=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.025);best=-1.;epochs=14 if size=='small' else 11
    for ep in range(epochs):
        net.train();ix=rng.permutation(len(y));op.param_groups[0]['lr']=.0007*(.12+.88*(1+math.cos(ep*math.pi/epochs))/2)
        for lo in range(0,len(ix),768):
            a=ix[lo:lo+768];ff=torch.from_numpy(f[a].astype('f4'));ii=torch.from_numpy(ids[a]);ss=torch.from_numpy(s[a])
            yy=torch.from_numpy(y[a]);weight=torch.from_numpy(w[a]);d,fine=net(ff,ii,ss)
            loss=F.cross_entropy(ss[:,:,0]+d,yy,reduction='none')
            if aux!='plain':
                loss+=.23*F.cross_entropy(fine[torch.arange(len(a)),yy],torch.from_numpy(sub[a]),reduction='none')
            loss=(loss*weight).sum()/weight.sum();op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),4);op.step()
        if ep in (1,3,6,9,epochs-1):
            de=delta(net,vf,vi,vs);opts=[]
            for mix in [.25,.5,.75,1,1.25]:
                for cut in [4,9]:
                    p=base.copy();take=vs[:,1,0]>-cut;win=vi[np.arange(len(vi)),(vs[:,:,0]+mix*de).argmax(1)]
                    p[vr[take]]=win[take];m=measure(vy,p);opts.append(dict(mix=mix,cut=cut,acc=m['accuracy'],f1=m['macro_f1']))
            c=max(opts,key=lambda o:o['acc'])
            if c['acc']>best:
                best=c['acc'];torch.save(dict(state=net.state_dict(),avg=torch.from_numpy(avg),std=torch.from_numpy(std),choice=c),dst.with_suffix('.pt'))
                dump(dst.with_suffix('.json'),dict(choice=c,options=opts,trained_rows=len(y),epoch=ep+1))
            print(name,ep+1,c,flush=True)
    dump(dst.with_suffix('.done.json'),dict(epochs=epochs))

def apply(part,name):
    kind,*_=name.split('_');ck=torch.load(P/'runs'/('net_'+name+'.pt'),weights_only=True);avg=ck['avg'].numpy();std=ck['std'].numpy()
    net=RankNet(len(avg));net.load_state_dict(ck['state']);net.eval();r,i,s=selected(part,False)
    o=ck['choice'];p=read(P/'cache'/part,'score').argmax(1)
    for lo in range(0,len(r),4096):
        sl=slice(lo,lo+4096);f=scaled(part,r[sl],kind,avg,std).astype('f2');v=delta(net,f,i[sl],s[sl])
        take=s[sl,1,0]>-o['cut'];win=i[sl][np.arange(len(f)),(s[sl,:,0]+o['mix']*v).argmax(1)]
        p[r[sl][take]]=win[take]
    return p

if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        for name in sys.argv[1:]:fit(name)
