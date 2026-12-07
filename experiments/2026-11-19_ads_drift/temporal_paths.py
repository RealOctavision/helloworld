"""Time-ordered comparison of directional byte crossings and cumulative-curve controls."""
from temporal_projection import DEST as EMB,get_raw
from chron_model import HIST,DEV,FUTURE,OUT
from byte_path import path
from exchange import aligned
from shared import *
from torch import nn
from torch.nn import functional as F
import math

D=P/'temporal_paths';D.mkdir(exist_ok=True)
def cumulative(x):
    direction=x[:,1];size=x[:,2].astype('f4');active=direction!=0
    a=np.cumsum(size*active,1);c=np.cumsum(size*direction,1);out=[];rows=np.arange(len(x))[:,None]
    for sl in np.array_split(np.arange(1,101),5):
        steps=a[:,-1:]*(sl/100);at=(a[:,:,None]>=steps[:,None,:]).argmax(1)
        prev=np.maximum(at-1,0);ap=np.where(at>0,a[rows,prev],0);cp=np.where(at>0,c[rows,prev],0)
        out.append(cp+(steps-ap)*direction[rows,at])
    return np.column_stack([(direction>0).sum(1),(direction<0).sum(1),((direction>0)*size).sum(1),((direction<0)*size).sum(1),*out]).astype('f4')

def prepare():
    rng=np.random.default_rng(42980)
    for mo in HIST+DEV+FUTURE:
        d,ids=get_raw(mo,rng);dst=D/mo;dst.mkdir(exist_ok=True)
        if (dst/'ready.json').exists():continue
        vals={}
        for lo in range(0,len(ids),2048):
            x=d['x'][ids[lo:lo+2048]]
            for k,v in [('curve',cumulative(x)),('mass',path(x)),('order',aligned(x))]:
                # The source PPI has at most 30 payloads of 1500 B.
                save_block(vals,dst,k,lo,v.astype('f2'),len(ids))
        for h in vals.values():h.flush()
        dump(dst/'ready.json',dict(rows=len(ids)))

def load(months,mode):
    inputs=[];scores=[];y=[];domain=[]
    for j,mo in enumerate(months):
        f=[read(EMB/mo,'h').astype('f4')]
        base=read(OUT/mo,'f');f.append(base[:,:min(47,base.shape[1])].astype('f4'))
        for k in mode.split('+'):
            if k!='base':f.append(read(D/mo,k).astype('f4'))
        inputs.append(np.column_stack(f));scores.append(read(EMB/mo,'z').astype('f4'));y.append(read(OUT/mo,'y'));domain.append(np.full(len(f[0]),j,'i4'))
    return [np.concatenate(a) for a in (inputs,scores,y,domain)]

class Head(nn.Module):
    def __init__(self,n):
        super().__init__();self.body=nn.Sequential(nn.Linear(n,224),nn.LayerNorm(224),nn.SiLU(),nn.Dropout(.16),nn.Linear(224,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,53))
    def forward(self,x,z):return self.body(x)+.24*z

def forward(m,x,z):
    with torch.inference_mode():
        m.eval();return torch.cat([m(torch.from_numpy(x[i:i+2048]),torch.from_numpy(z[i:i+2048])) for i in range(0,len(x),2048)]).numpy()

def fit(mode,seed):
    train,z,y,month=load(HIST,mode);vx,vz,vy,vm=load(DEV,mode)
    mu=train[::4].mean(0,dtype='f8').astype('f4');sd=np.maximum(.02,train[::4].std(0,dtype='f8')).astype('f4')
    normal=lambda x:np.clip((x-mu)/sd,-8,8)
    x=normal(train);del train
    vx=normal(vx);cnt=np.bincount(y,minlength=53)+1;prior=np.log(cnt/cnt.sum()).astype('f4')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Head(x.shape[1]);op=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
    best=-1;tag=mode.replace('+','-')+'_'+str(seed)
    for ep in range(14):
        m.train();order=rng.permutation(len(y));op.param_groups[0]['lr']=.001*(.1+.9*(1+math.cos(ep*math.pi/14))/2)
        for lo in range(0,len(y),1024):
            ix=order[lo:lo+1024];out=m(torch.from_numpy(x[ix]),torch.from_numpy(z[ix]));loss=F.cross_entropy(out,torch.from_numpy(y[ix].astype('i8')))
            op.zero_grad();loss.backward();op.step()
        if ep not in [1,4,7,10,13]:continue
        v=forward(m,vx,vz);opts=[]
        for tilt in [-.35,-.15,0,.2,.4,.6]:
            pred=(v-tilt*prior).argmax(1);met=[measure(vy[vm==j],pred[vm==j]) for j in (0,1)]
            opts.append(dict(tilt=tilt,f1=np.mean([q['macro_f1'] for q in met]),acc=np.mean([q['accuracy'] for q in met])))
        sel=max(opts,key=lambda q:q['f1'])
        if sel['f1']>best:
            best=sel['f1'];torch.save(dict(state=m.state_dict(),tilt=sel['tilt'],epoch=ep+1),D/(tag+'.pt'));info=sel
    ck=torch.load(D/(tag+'.pt'),weights_only=True);m.load_state_dict(ck['state']);out={}
    for mo in DEV+FUTURE:
        q,zz,yy,_=load([mo],mode);v=forward(m,normal(q),zz);pred=(v-ck['tilt']*prior).argmax(1)
        out[mo]=measure(yy,pred);np.save(D/f'{tag}_{mo}.npy',pred.astype('u1'))
    dump(D/(tag+'.json'),dict(choice=info,epoch=ck['epoch'],months=out))
    print('time paths',tag,info,[round(out[mo]['macro_f1'],4) for mo in FUTURE],flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        prepare()
        for mode in sys.argv[1:]:fit(mode,41539)
