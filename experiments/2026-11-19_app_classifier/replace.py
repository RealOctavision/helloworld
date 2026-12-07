"""Distill teacher/competitor margin changes into a small residual head. Select on development only."""
from models import *
from torch.nn import functional as F
from learn import measure
import json,math

def inputs(part):
    folder=HERE/'cache'/part
    assert (folder/'branch_ready.json').is_file()
    return {k:torch.from_numpy(np.load(folder/(k+'.npy')).astype('i8' if k=='y' else 'f4')) for k in ('y','z','n','bf')}

class MarginHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,96),nn.SiLU(),nn.Linear(96,53))
        nn.init.zeros_(self.body[-1].bias);nn.init.zeros_(self.body[-1].weight)
    def forward(self,z,f):
        return z+self.body(torch.cat([z/6,f],dim=1))

def loss_fn(mode,out,base,teacher,y):
    ce=F.cross_entropy(out,y,reduction='none')
    if mode in ('full_ce','neural_ce'):return ce.mean()
    temp=2.
    soft=F.softmax(teacher/temp,1)
    kd=-(soft*F.log_softmax(out/temp,1)).sum(1)*temp**2
    if mode=='neural_kd':return (.25*ce+.75*kd).mean()
    # A compressed CNN should reproduce changes of order that matter to its top candidates.
    choices=base.detach().clone();choices.scatter_(1,y[:,None],-torch.inf)
    rivals=choices.topk(3).indices
    teacher_rival=teacher.clone();teacher_rival.scatter_(1,y[:,None],-torch.inf)
    rivals=torch.cat([rivals,teacher_rival.argmax(1,keepdim=True)],1)
    original_gap=base.gather(1,y[:,None])-base.gather(1,rivals)
    goal_gap=teacher.gather(1,y[:,None])-teacher.gather(1,rivals)
    pred_gap=out.gather(1,y[:,None])-out.gather(1,rivals)
    # Correctly reversed pairs receive more weight. A confidently wrong teacher yields to the supplied label.
    reliable=goal_gap.sigmoid()
    changes=(goal_gap-original_gap).abs().clamp(max=6)/6
    weight=(.35+reliable)*(1+changes)
    target=torch.maximum(torch.sigmoid(goal_gap/temp),torch.full_like(goal_gap,.5))
    pair=F.binary_cross_entropy_with_logits(pred_gap/temp,target,reduction='none')*temp**2
    return (.25*ce+.4*kd+.35*(pair*weight).sum(1)/weight.sum(1)).mean()

def logits(model,d,mode):
    base=d['z' if mode.startswith('full') else 'n']
    with torch.inference_mode():return torch.cat([model(a,b) for a,b in zip(base.split(4096),d['bf'].split(4096))])

def fit(mode,seed,train,adapt,valid):
    torch.manual_seed(seed); gen=torch.Generator().manual_seed(1709)
    k='z' if mode.startswith('full') else 'n'
    net=MarginHead(53+train['bf'].shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.003)
    # Both stages keep the same pretrained backbone. CE and KD see identical examples/initialization.
    for data,epochs,rate in [(train,15,.0013),(adapt,12,.0005)]:
        y=data['y'];base=data[k]
        for epoch in range(epochs):
            for g in opt.param_groups:g['lr']=rate*(.15+.85*(1+math.cos(math.pi*epoch/epochs))*.5)
            for ix in torch.randperm(len(y),generator=gen).split(768):
                out=net(base[ix],data['bf'][ix])
                loss=loss_fn(mode,out,base[ix],data['z'][ix],y[ix])
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
    z=logits(net,valid,mode);base=valid[k]
    # Evaluate both target metrics; store a single choice per metric before examining final test labels.
    lp=torch.log((torch.bincount(adapt['y'],minlength=53)+1).float()/len(adapt['y']))
    choices=[]
    for mix in [0,.25,.5,.75,1]:
        mixed=base+mix*(z-base)
        for alpha in [-.3,-.15,0,.15,.3,.45]:
            r=measure(valid['y'],(mixed-alpha*lp).argmax(1))
            choices.append(dict(mix=mix,alpha=alpha,accuracy=r['accuracy'],macro_f1=r['macro_f1']))
    arms={name:max(choices,key=lambda a:(a[name],-abs(a['alpha']),-a['mix'])) for name in ['accuracy','macro_f1']}
    folder=HERE/'runs';folder.mkdir(exist_ok=True)
    torch.save(dict(state=net.state_dict(),width=53+train['bf'].shape[1],mode=mode,lp=lp,arms=arms),folder/f'{mode}_{seed}.pt')
    (folder/f'{mode}_{seed}.json').write_text(json.dumps(dict(seed=seed,arms=arms,parameters=sum(v.numel() for v in net.parameters())),indent=2))
    print(mode,seed,arms,flush=True)

if __name__=='__main__':
    setup(3);train,adapt,valid=map(inputs,['train','adapt','valid'])
    for mode in sys.argv[1:]:fit(mode,811,train,adapt,valid)
