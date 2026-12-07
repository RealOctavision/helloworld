"""Approximate the large teacher forest separately on its real tabular inputs."""
from models import *
from torch.nn import functional as F
from learn import measure
import json,math

def encode(s,knots):
    out=np.empty(s.shape,dtype='u1')
    for j,col in enumerate(s.T):out[:,j]=np.searchsorted(knots[j],col,side='right')
    return out

class ForestStudent(nn.Module):
    def __init__(self,quantiles,wide=False):
        super().__init__();self.quantiles=quantiles
        if quantiles:
            self.table=nn.Embedding(69*33,6)
            nn.init.normal_(self.table.weight,std=.06)
        first,second=(512,282) if wide else (256,192)
        self.head=nn.Sequential(nn.Linear(69*(7 if quantiles else 1),first),nn.LayerNorm(first),nn.SiLU(),
                                nn.Linear(first,second),nn.LayerNorm(second),nn.SiLU(),nn.Linear(second,53))
    def forward(self,s,code):
        if self.quantiles:
            em=self.table(code.long()+33*torch.arange(69,device=s.device))
            s=torch.cat([s,em.flatten(1)],1)
        return self.head(s)

def get(part):
    d=HERE/'cache'/part
    return {k:np.load(d/(k+'.npy'),mmap_mode='r') for k in ['bf','n','z','ix','y']}
def prep():
    import xgboost as xgb
    cache=HERE/'cache/forest';cache.mkdir(exist_ok=True)
    d=DATA/'train';s=np.load(d/'s.npy',mmap_mode='r')
    ix=np.sort(np.random.default_rng(36911).choice(len(s),600000,replace=False))
    meta=json.loads((BUNDLE/'manifest.json').read_text())['models']['whole_flow_with_ipt']
    tree=xgb.Booster();tree.load_model(BUNDLE/'runs'/meta['run']/'model.ubj');tree.set_param({'nthread':3})
    data=np.empty((len(ix),69),'f4');target=np.empty((len(ix),53),'f4')
    for i in range(0,len(ix),8192):
        st=stats69(s[ix[i:i+8192]],'with_ipt');data[i:i+len(st)]=st
        target[i:i+len(st)]=tree.inplace_predict(st,predict_type='margin')
    knots=np.quantile(data[::3],np.arange(1,33)/33,axis=0).T.astype('f4')
    for k,v in dict(data=data,target=target,code=encode(data,knots),knots=knots).items():np.save(cache/(k+'.npy'),v)
    print('forest targets',len(ix),flush=True)

def branch_bias(part):
    d=DATA/('selection' if part in ('adapt','valid') else part)
    x=np.load(d/'X.npy',mmap_mode='r')
    ix=np.load(HERE/'cache'/part/'ix.npy')
    m=json.loads((BUNDLE/'manifest.json').read_text())['models']['whole_flow_with_ipt']
    rec=json.loads((BUNDLE/m['bias_file']).read_text())
    idx=np.concatenate([np.searchsorted(rec['length_boundaries'],(x[ix[i:i+8192],1]!=0).sum(1)) for i in range(0,len(ix),8192)])
    return np.array(rec['bias'],dtype='f4')[idx]

def combine(model,knots,part):
    d=get(part);s=np.array(d['bf'][:,-69:]);st=torch.from_numpy(s);code=torch.from_numpy(encode(s,knots))
    with torch.inference_mode():p=np.concatenate([model(a,b).numpy() for a,b in zip(st.split(2048),code.split(2048))])
    return .75*d['n']+.25*(p+branch_bias(part)),d['n'],d['y']

def fit(kind):
    tdir=HERE/'cache/forest'
    load=lambda k:np.load(tdir/(k+'.npy'))
    raw,tt,code=map(torch.from_numpy,[load('data'),load('target'),load('code')])
    tt-=tt.mean(1,keepdim=True);soft=F.softmax(tt/2,1)
    knots=load('knots');torch.manual_seed(811);gen=torch.Generator().manual_seed(779)
    model=ForestStudent(kind=='bins',wide=kind=='wide');opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    for epoch in range(16):
        for g in opt.param_groups:g['lr']=.0015*(.12+.88*(1+math.cos(math.pi*epoch/16))/2)
        for ix in torch.randperm(len(raw),generator=gen).split(1024):
            z=model(raw[ix],code[ix]);z=z-z.mean(1,keepdim=True)
            loss=-3*(soft[ix]*F.log_softmax(z/2,1)).sum(1).mean()+.25*F.smooth_l1_loss(z,tt[ix])
            opt.zero_grad();loss.backward();opt.step()
        if epoch in [3,7,15]:print(kind,epoch+1,round(float(loss.detach()),3),flush=True)
    z,b,y=combine(model,knots,'valid');opts=[]
    p=np.load(HERE/'cache/adapt/eligible_prior.npy');lp=np.log(p/p.sum())
    for mix in [.5,.75,1,1.25]:
        for tilt in [-.15,0,.15]:
            r=measure(y,(b+mix*(z-b)-tilt*lp).argmax(1))
            opts.append(dict(mix=mix,alpha=tilt,macro_f1=r['macro_f1'],accuracy=r['accuracy']))
    arms={k:max(opts,key=lambda a:a[k]) for k in ['macro_f1','accuracy']}
    torch.save(dict(state=model.state_dict(),knots=torch.from_numpy(knots),kind=kind,lp=torch.from_numpy(lp.astype('f4')),arms=arms),HERE/'runs'/f'forest_{kind}.pt')
    (HERE/'runs'/f'forest_{kind}.json').write_text(json.dumps(dict(arms=arms,parameters=sum(p.numel() for p in model.parameters())),indent=2))
    print(kind,arms,flush=True)
if __name__=='__main__':
    setup(3)
    for mode in sys.argv[1:]:
        if mode=='prep':prep()
        else:fit(mode)
