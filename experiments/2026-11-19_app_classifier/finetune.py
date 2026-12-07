"""Transfer a validated two-teacher ensemble into a single packet CNN with flow statistics."""
import json,math
from torch.nn import functional as F
from models import *
from learn import measure
from context_model import ContextClassifier

def original():
    ck=torch.load(BUNDLE/'assets/context_stats_with_ipt.pt',map_location='cpu',weights_only=True)
    m=ContextClassifier(ck['config'],'with_ipt');m.load_state_dict(ck['state']);return m

class Compact(nn.Module):
    def __init__(self,backbone=None):
        super().__init__();self.base=backbone if backbone is not None else old_student()
        self.head=make_head(224+99+24)
    def forward(self,x,f):
        h=self.base.features(x)
        return self.base.head(h)+self.head(torch.cat([h,f],1))

def arrays(part,small):
    cache=HERE/'cache'/part;ids=np.load(cache/'ix.npy')
    d=DATA/('selection' if part in ('adapt','valid') else part)
    if part=='valid':
        ids=ids[::3]
    x=np.load(d/'X.npy',mmap_mode='r')[ids].astype('f4')
    bf=np.load(cache/'bf.npy',mmap_mode='r')
    if part=='valid':bf=bf[::3]
    inp=bf[:,-69:].copy()
    if small:inp=np.column_stack([inp,np.log1p(np.maximum(0,x[:,0]))/10,bf[:,256:280]]).astype('f4')
    val={k:np.load(cache/(k+'.npy'),mmap_mode='r') for k in ['z','y']}
    if part=='valid':val={k:a[::3] for k,a in val.items()}
    vdir=DATA/'v2';meta=json.loads((vdir/'frozen.json').read_text())
    if part=='train':
        public=val['z']
    else:
        split='test' if part=='test' else 'selection'
        public=np.load(vdir/f'{split}_logits.npy',mmap_mode='r')[ids]+np.array(meta['best']['bias'],dtype='f4')[np.searchsorted(meta['bounds'],(x[:,1]!=0).sum(1))]
    return tuple(torch.from_numpy(np.array(v)) for v in (x,inp,val['y'].astype('i8'),val['z'],public))

def parameters(net,small):
    if small:return list(net.parameters())
    for p in net.parameters():p.requires_grad_(False)
    mods=[net.base.backbone.cnn_ppi[-1],net.base.head,net.packet,net.metadata,net.residual]
    for mod in mods:
        for p in mod.parameters():p.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]

def loss(out,y,z,v,paired):
    # Distill a global 85:15 logit mixture; both training arms see these same targets.
    T=2.; target=.85*z+.15*v
    kd=-(F.softmax(target/T,1)*F.log_softmax(out/T,1)).sum(1)*T*T
    ce=F.cross_entropy(out,y,reduction='none')
    base=(.5*ce+.5*kd).mean()
    if not paired:return base
    a=z.argmax(1);b=v.argmax(1)
    keep=(a!=b)&((y==a)|(y==b))
    if not keep.any():return base
    rows=torch.where(keep)[0];margin=out[rows,a[rows]]-out[rows,b[rows]]
    pair=F.binary_cross_entropy_with_logits(margin,(y[rows]==a[rows]).float())
    return base+.18*pair

def run(mode):
    small=mode.startswith('small');paired=mode.endswith('pair')
    torch.manual_seed(9281);net=Compact() if small else original();ps=parameters(net,small)
    rate=.00018 if small else .000055
    opt=torch.optim.AdamW(ps,lr=rate,weight_decay=.006);gen=torch.Generator().manual_seed(92371)
    train=arrays('train',small);adapt=arrays('adapt',small);valid=arrays('valid',small)
    valprior=np.log(np.load(HERE/'cache/adapt/eligible_prior.npy')+1).astype('f4'); lp=torch.from_numpy(valprior-valprior.mean())
    best={};steps=1600
    for step in range(1,steps+1):
        # Same deterministic mixture and batches across the loss comparison. BN running statistics stay fixed.
        net.eval()
        data=adapt if step%3!=0 else train
        ix=torch.randint(len(data[2]),(128,),generator=gen);x,f,y,z,v=[k[ix] for k in data]
        for g in opt.param_groups:g['lr']=rate*min(step/100,1)*(.12+.88*(1+math.cos(math.pi*step/steps))*.5)
        out=net(x,f);err=loss(out,y,z,v,paired)
        opt.zero_grad();err.backward();nn.utils.clip_grad_norm_(ps,4);opt.step()
        if step in [400,900,1600]:
            net.eval()
            with torch.inference_mode():pred=torch.cat([net(x,f) for x,f in zip(valid[0].split(512),valid[1].split(512))])
            for alpha in [-.35,-.2,0,.2,.35,.5]:
                r=measure(valid[2],(pred-alpha*lp).argmax(1))
                for metric in ['accuracy','macro_f1']:
                    if metric not in best or r[metric]>best[metric][metric]:
                        record=dict(step=step,alpha=alpha,accuracy=r['accuracy'],macro_f1=r['macro_f1']);best[metric]=record
                        torch.save(dict(state=net.state_dict(),mode=mode,lp=lp,record=record),
                                   HERE/'runs'/f'{mode}_{metric}.pt')
            print(mode,step,{k:round(v[k],5) for k,v in best.items()},flush=True)
    (HERE/'runs'/f'{mode}.json').write_text(json.dumps(best,indent=2))
if __name__=='__main__':
    setup(3)
    for mode in sys.argv[1:]:run(mode)
