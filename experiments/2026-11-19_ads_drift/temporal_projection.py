"""Suppress historical within-service month shifts in a 2022-pretrained QUIC representation."""
from chron_model import HIST,DEV,FUTURE,OUT
from chron_data import month
from shared import *
from v2 import model as public2022,transform
from torch import nn
from torch.nn import functional as F
from scipy.linalg import eigh
import math

DEST=P/'temporal_projection';DEST.mkdir(exist_ok=True)
def get_raw(mo,rng):
    if mo in HIST:
        d=month(mo,'train');ix=np.sort(rng.choice(len(d['y']),min(139000,len(d['y'])),replace=False))
    else:
        d=month(mo,'valid' if mo in DEV else 'test',True);ix=np.arange(len(d['y']))
    assert np.array_equal(d['key'][ix],read(OUT/mo,'key'))
    return d,ix

@torch.inference_mode()
def extract(device):
    rng=np.random.default_rng(42980);torch.manual_seed(8082);net=public2022().eval().to(device)
    for mo in HIST+DEV+FUTURE:
        dest=DEST/mo;dest.mkdir(exist_ok=True)
        d,ids=get_raw(mo,rng)
        if (dest/'ready.json').exists():continue
        store={}
        for lo in range(0,len(ids),1024):
            ix=ids[lo:lo+1024];x,s=transform(d['x'][ix],d['s'][ix],d['e'][ix])
            h=net.forward_features(torch.from_numpy(x).to(device),torch.from_numpy(s).to(device))
            z=net.classifier(h)
            for k,a in [('h',h.cpu().numpy().astype('f2')),('z',z.cpu().numpy().astype('f2')),('y',d['y'][ix]),('day',d['day'][ix])]:
                save_block(store,dest,k,lo,a,len(ids))
        for a in store.values():a.flush()
        dump(dest/'ready.json',{'rows':len(ids),'device':device});print('public 2022 encoder',mo,len(ids),flush=True)
    dump(DEST/'ready.json',dict(weights='mmv2_CESNET_QUIC22_Week44.pth',no_2024_or_2025_pretraining=True))

def load(months):
    values=[np.concatenate([read(DEST/mo,k) for mo in months]) for k in ['h','z','y']]
    return *values,np.concatenate([np.full(len(read(DEST/mo,'y')),j,'i2') for j,mo in enumerate(months)])

def basis(h,y,dates):
    standard=h[::5].astype('f4');mu=standard.mean(0,dtype='f8').astype('f4');sd=np.maximum(.04,standard.std(0,dtype='f8')).astype('f4')
    sample=np.clip((h[::3].astype('f4')-mu)/sd,-8,8);y=y[::3];dates=dates[::3];D=sample.shape[1]
    means=[];shifts=[]
    for c in range(53):
        idx=y==c
        if idx.sum()<8:continue
        center=sample[idx].mean(0);means.append(center)
        for m in range(6):
            s=idx&(dates==m);n=int(s.sum())
            if n>=8:shifts.append((sample[s].mean(0)-center)*np.sqrt(n/(n+40)))
    means=np.stack(means);shifts=np.stack(shifts)
    B=np.cov(means.T);W=(shifts.T@shifts)/len(shifts)
    # The generalized ratio discounts axes that also separate service means.
    B+=np.eye(D)*(.3*np.trace(B)/D+1e-3)
    vals,q=eigh(W,B,check_finite=False)
    cond=np.linalg.qr(q[:,::-1][:,:24])[0].astype('f4')
    global_month=np.stack([sample[dates==m].mean(0) for m in range(6)])
    _,_,v=np.linalg.svd(global_month-global_month.mean(0),full_matrices=False)
    ran=np.linalg.qr(np.random.default_rng(14360).normal(size=(D,24)))[0].astype('f4')
    return mu,sd,dict(cond=cond,global_month=v.T.astype('f4'),random=ran)

def project(h,mu,sd,U,mode):
    x=np.clip((h.astype('f4')-mu)/sd,-8,8)
    if mode=='original':return x
    key,num=mode.split('-');q=U[key][:,:int(num)]
    return x-(x@q)@q.T

class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,224),nn.LayerNorm(224),nn.SiLU(),nn.Dropout(.15),nn.Linear(224,53))
    def forward(self,h,z):return self.net(h)+.25*z

def score(net,x,z):
    with torch.inference_mode():
        net.eval();return torch.cat([net(a,b) for a,b in zip(torch.from_numpy(x).split(2048),torch.from_numpy(z.astype('f4')).split(2048))]).numpy()

def fit(mode,seed):
    h,z,y,mo=load(HIST);v,vz,vy,months=load(DEV);mu,sd,U=basis(h,y,mo)
    x=project(h,mu,sd,U,mode);dev=project(v,mu,sd,U,mode);del h,v
    counts=np.bincount(y,minlength=53)+1;prior=np.log(counts/counts.sum()).astype('f4')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);head=Head(x.shape[1]);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.02)
    prefix=DEST/f'{mode}_{seed}';best=-1
    for ep in range(14):
        head.train();order=rng.permutation(len(y));opt.param_groups[0]['lr']=.001*(.1+.9*(1+math.cos(ep*math.pi/14))/2)
        for lo in range(0,len(order),1024):
            ix=order[lo:lo+1024];pred=head(torch.from_numpy(x[ix]),torch.from_numpy(z[ix].astype('f4')))
            loss=F.cross_entropy(pred,torch.from_numpy(y[ix].astype('i8')))
            opt.zero_grad();loss.backward();opt.step()
        if ep not in [1,3,6,9,13]:continue
        pred=score(head,dev,vz);opts=[]
        for tilt in [-.35,0,.2,.4,.6,.8]:
            pp=(pred-tilt*prior).argmax(1)
            metric=[measure(vy[months==j],pp[months==j]) for j in range(2)]
            opts.append(dict(tilt=tilt,f1=float(np.mean([v['macro_f1'] for v in metric])),acc=float(np.mean([v['accuracy'] for v in metric]))))
        choice=max(opts,key=lambda a:a['f1'])
        if choice['f1']>best:
            best=choice['f1'];torch.save(dict(state=head.state_dict(),choice=choice,epoch=ep+1),prefix.with_suffix('.pt'))
    ck=torch.load(prefix.with_suffix('.pt'),weights_only=True);head.load_state_dict(ck['state']);res={}
    for m in DEV+FUTURE:
        h,z,y,_=load([m]);x=project(h,mu,sd,U,mode);pred=score(head,x,z)-ck['choice']['tilt']*prior
        p=pred.argmax(1).astype('u1');res[m]=measure(y,p);np.savez(DEST/f'{mode}_{seed}_{m}.npz',pred=p,score=pred.astype('f2'))
    dump(prefix.with_suffix('.json'),dict(development=ck['choice'],epoch=ck['epoch'],months=res))
    print(mode,seed,ck['choice'],[(m,round(res[m]['macro_f1'],3)) for m in FUTURE],flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        action,*args=sys.argv[1:]
        if action=='extract':extract(args[0])
        else:
            for mode in args:fit(mode,int(action))
