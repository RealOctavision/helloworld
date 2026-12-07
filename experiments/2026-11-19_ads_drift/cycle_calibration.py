"""Compare direct service-pair evidence to the two alternate paths through the shortlist."""
from shared import *
from graph_scan import scan
from crossfit import EDGES
from torch import nn
from torch.nn import functional as F
import math

B=np.zeros((6,4),'f4')
for k,(a,b) in enumerate(EDGES):B[k,a]=1;B[k,b]=-1

def compare_paths(d,w):
    n=len(d);matrix=np.zeros((n,4,4),'f4');support=np.zeros_like(matrix);out=[]
    for e,(a,b) in enumerate(EDGES):
        matrix[:,a,b]=d[:,e];matrix[:,b,a]=-d[:,e];support[:,a,b]=support[:,b,a]=w[:,e]
    for e,(a,b) in enumerate(EDGES):
        bridge=[k for k in range(4) if k not in (a,b)];vals=[]
        for k in bridge:
            pred=matrix[:,a,k]+matrix[:,k,b];trust=np.minimum(support[:,a,k],support[:,k,b])
            vals.extend([trust,np.clip(pred,-12,12)/6*trust,np.clip(pred-d[:,e],-12,12)/6*trust,
                (np.sign(pred)==np.sign(d[:,e]))*trust])
        out.append(np.column_stack(vals))
    return np.stack(out,axis=1).astype('f4')

def inputs(top,z,delta,weight):
    e=np.asarray(EDGES);a,b=e.T
    d=delta.clip(-10,10)
    features=np.stack([z[:,a]/8,z[:,b]/8,(z[:,a]-z[:,b])/8,d/6,abs(d)/6,weight,
        np.broadcast_to(a/3,d.shape),np.broadcast_to(b/3,d.shape)],axis=2).astype('f4')
    return [top.astype('i8'),z.astype('f4'),d.astype('f4'),weight.astype('f4'),features,compare_paths(d,weight)]

class Calibrator(nn.Module):
    def __init__(self):
        super().__init__();self.services=nn.Embedding(53,6);self.register_buffer('inc',torch.from_numpy(B));self.register_buffer('edge',torch.tensor(EDGES))
        self.gate=nn.Sequential(nn.Linear(28,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,top,z,d,w,local,cycles,mode,reg,gain):
        a,b=self.edge.T
        if mode=='local':cycles=cycles*0
        roles=self.services(top)
        x=torch.cat([roles[:,a],roles[:,b],local,cycles],2);out=self.gate(x)
        # Both multipliers begin at one, preserving the frozen solver exactly.
        trust=torch.exp(.95*torch.tanh(out[:,:,0]));scale=1+1.1*torch.tanh(out[:,:,1])
        wt=w*torch.exp(z[:,b].clip(-12,0)*.5)*trust
        lap=(self.inc.T.unsqueeze(0)*wt[:,None,:])@self.inc
        rhs=(wt*d*scale)@self.inc
        sol=torch.linalg.solve(lap+reg*torch.eye(4,device=z.device),rhs.unsqueeze(2)).squeeze(2)
        return z+gain*sol,out

def collected(part,anchor):
    scan(part,anchor,True);p=P/'cache'/part;bb=read(p,'score');da=read(p,'edge_'+anchor+'_delta');wt=read(p,'edge_'+anchor+'_weight')
    loc=[];values=[]
    for lo in range(0,len(bb),12288):
        sl=slice(lo,lo+12288);q=bb[sl];rr=np.flatnonzero(wt[sl].max(1)>0)
        top=np.argsort(-q[rr],axis=1,kind='stable')[:,:4];z=np.take_along_axis(q[rr],top,axis=1);z-=z[:,:1]
        vs=inputs(top,z,da[sl][rr],wt[sl][rr]);loc.append(lo+rr);values.append(vs)
    return np.concatenate(loc),[torch.from_numpy(np.concatenate(v)) for v in zip(*values)]
@torch.inference_mode()
def output(net,data,mode,reg,gain):
    net.eval();res=[]
    for v in zip(*(a.split(4096) for a in data)):res.append(net(*v,mode,reg,gain)[0].numpy())
    return np.concatenate(res)
def solve_np(net,mode,param,top,z,d,w,base):
    xs=[torch.from_numpy(a) for a in inputs(top,z,d,w)]
    zz=output(net,xs,mode,param['reg'],param['gain'])
    return base+param['mix']*(zz-base)

def fit(anchor,mode):
    name='cycle_'+anchor+'_'+mode;dst=P/'runs'/name;dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    cfg=json.loads((P/'runs'/('fold_'+anchor)/'lock.json').read_text());opt=cfg['choice'];assert opt['rule']=='closest'
    tr,data=collected('spare',anchor);va,valid=collected('valid',anchor)
    root=P/'cache/valid';vy=read(root,'y');original=read(root,'score').argmax(1);base=valid[1].numpy()+read(root,'graph_'+anchor+'_choice')[va]
    truth=read(P/'cache/spare','y')[tr];real=data[0].numpy()==truth[:,None];use=np.flatnonzero(real.any(1));labels=torch.from_numpy(real.argmax(1))
    pop=json.loads((P/'cache/spare/cohort_ready.json').read_text());rate=np.array(pop['all_eligible'])/pop['support'];w=torch.from_numpy(rate[truth].astype('f4'))
    torch.manual_seed(19314);rng=np.random.default_rng(19314);net=Calibrator();op=torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.012)
    # Break the correspondence between a flow and its cycles in the control,
    # preserving edge rank and every direct flow feature.
    if mode=='shuffle':data[-1]=data[-1][rng.permutation(len(tr))]
    best=-1.;history=[];chosen=None
    for epoch in range(16):
        net.train();order=rng.permutation(use);op.param_groups[0]['lr']=.0035*(.15+.85*(1+math.cos(epoch*math.pi/16))/2)
        for jj in np.array_split(order,max(1,(len(order)+767)//768)):
            zz,gate=net(*[v[jj] for v in data],mode,opt['reg'],opt['w'])
            ce=F.cross_entropy(zz,labels[jj],reduction='none');loss=(ce*w[jj]).sum()/w[jj].sum()+.0015*gate.square().mean()
            op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);op.step()
        if epoch not in (0,2,5,9,15):continue
        zz=output(net,valid,mode,opt['reg'],opt['w']);options=[]
        for mix in (0,.35,.7,1.,1.3):
            p=original.copy();p[va]=valid[0].numpy()[np.arange(len(va)),(base+mix*(zz-base)).argmax(1)]
            m=measure(vy,p);options.append(dict(epoch=epoch+1,mix=mix,acc=m['accuracy'],f1=m['macro_f1'],reg=opt['reg'],gain=opt['w']))
        choice=max(options,key=lambda q:(q['acc'],q['f1']));history.extend(options)
        if choice['acc']>best:
            torch.save(net.state_dict(),dst/'model.pt');chosen=choice;best=choice['acc']
    dump(dst/'lock.json',dict(choice=chosen,options=history,anchor=anchor,feature_kind=cfg.get('feature_kind',anchor),mode=mode,
        source='held out from pair specialists, 53 official labels, inverse selection weights',fit_rows=len(use)))
    print(name,chosen,flush=True)
def load_model(dst):
    net=Calibrator();net.load_state_dict(torch.load(dst/'model.pt',map_location='cpu',weights_only=True));net.eval();return net
def apply(part,name):
    dst=P/'runs'/('cycle_'+name);cfg=json.loads((dst/'lock.json').read_text());anchor=cfg['anchor'];net=load_model(dst);opt=cfg['choice']
    loc,data=collected(part,anchor);p=read(P/'cache'/part,'score').argmax(1)
    zz=output(net,data,cfg['mode'],opt['reg'],opt['gain']);base=data[1].numpy()+read(P/'cache'/part,'graph_'+anchor+'_choice')[loc]
    p[loc]=data[0].numpy()[np.arange(len(loc)),(base+opt['mix']*(zz-base)).argmax(1)];return p
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for mode in sys.argv[2:]:
            with fit_slot():fit(sys.argv[1],mode)
