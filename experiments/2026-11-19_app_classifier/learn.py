"""Fit competing models on training/calibration. Selection data alone chooses operating points."""
from models import *
from torch.nn import functional as F
import json, math, argparse

def load(part):
    folder=HERE/"cache"/part
    assert (folder/"ready.json").exists()
    return {p.stem:torch.from_numpy(np.load(p)).float() if p.stem!="y" else torch.from_numpy(np.load(p).astype("i8")) for p in folder.glob("*.npy") if p.stem in ("h","z","old","base","turn","motif","y")}

def measure(y,p):
    y=np.asarray(y,dtype="i8"); p=np.asarray(p,dtype="i8")
    cm=np.bincount(y*53+p,minlength=53**2).reshape(53,53)
    f=2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))
    return {"accuracy":float(cm.trace()/cm.sum()),"macro_f1":float(f.mean()),"class_f1":f.tolist()}

def signals(d,mode):
    if mode.startswith("teacher"):
        b=d["z"]
        if mode=="teacher_scale":return b,b/5
        parts=[b/5,d["base"]]
        if mode in ("teacher_turn","teacher_motif"):parts.append(d["turn"])
        if mode=="teacher_motif":parts.append(d["motif"].flatten(1)/3)
    else:
        b=d["old"];parts=[d["h"],d["base"]]
        if mode not in ("student_basic_ce","student_basic_kd"):parts.append(d["turn"])
    return b,torch.cat(parts,dim=1)

class Residual(nn.Module):
    def __init__(self,width,mode):
        super().__init__();self.mode=mode
        self.net=make_head(width) if mode!="teacher_scale" else None
        self.scale=nn.Parameter(torch.zeros(53));self.bias=nn.Parameter(torch.zeros(53))
        if mode=="teacher_motif":self.motif=nn.Parameter(torch.zeros(3,53))
    def forward(self,b,x):
        z=b*(1+self.scale.tanh()*.5)+self.bias
        if self.net is not None:z=z+self.net(x)
        if self.mode=="teacher_motif":z=z+(x[:,-159:].reshape(-1,3,53)*self.motif[None]).sum(1)
        return z

def bias_fit(z,y):
    offset=nn.Parameter(torch.zeros(53));logscale=nn.Parameter(torch.zeros(()))
    opt=torch.optim.LBFGS([offset,logscale],lr=.8,max_iter=45,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();loss=F.cross_entropy(z*logscale.exp()+offset,y)+.00007*offset.square().mean()+.0002*logscale.square();loss.backward();return loss
    opt.step(closure)
    return logscale.detach().exp(),offset.detach()

def predict_model(model,d):
    b,x=signals(d,model.mode)
    with torch.no_grad():return torch.cat([model(b[i:i+4096],x[i:i+4096]) for i in range(0,len(b),4096)])

def target_loss(z,y,t,current,ev,mode):
    if mode.endswith("ce") or mode.startswith("teacher"):return F.cross_entropy(z,y)
    T=2.
    soft=F.softmax(t/T,1)
    kd=-(soft*F.log_softmax(z/T,1)).sum(1)*T*T
    ce=F.cross_entropy(z,y,reduction="none")
    if mode!="student_rival":return (.35*ce+.65*kd).mean()
    competitor=current.clone(); competitor.scatter_(1,y[:,None],-torch.inf);r=competitor.argmax(1)
    ar=torch.arange(len(y)); margin=t[ar,y]-t[ar,r]
    # The teacher and the independent training-flow motif lookup vote on this exact rival.
    v=ev.mean(1); local=v[ar,y]-v[ar,r]
    trust=.2+.6*torch.sigmoid(margin/T)*torch.sigmoid(local)
    student_margin=z[ar,y]-z[ar,r]
    pair=F.binary_cross_entropy_with_logits(student_margin/T,torch.sigmoid(margin/T),reduction="none")*T*T
    return ((1-trust)*ce+trust*(.7*kd+.3*pair)).mean()

def train_mode(mode,tr,cal,sel,seed):
    torch.manual_seed(seed)
    teach=mode.startswith("teacher")
    fit=cal if teach else tr
    # Separate samples used for fitting the teacher's residual and its final class priors.
    where=torch.arange(len(fit["y"]));train=where[where%4!=0] if teach else where
    b,x=signals(fit,mode); net=Residual(x.shape[1],mode)
    t=fit["z"]; y=fit["y"];opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001)
    epochs=15 if teach else 24
    gen=torch.Generator().manual_seed(1311)
    for epoch in range(epochs):
        order=train[torch.randperm(len(train),generator=gen)]
        for group in opt.param_groups:group["lr"]=.0015*(.15+.85*(1+math.cos(math.pi*epoch/epochs))/2)
        for ix in order.split(512):
            z=net(b[ix],x[ix])
            loss=target_loss(z,y[ix],t[ix],b[ix],fit["motif"][ix] if mode=="student_rival" else None,mode)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
    zc=predict_model(net,cal);zs=predict_model(net,sel)
    take=torch.arange(len(cal["y"]))%4==0 if teach else torch.ones(len(cal["y"]),dtype=torch.bool)
    scale,bias=bias_fit(zc[take],cal["y"][take])
    count=torch.bincount(cal["y"],minlength=53).float()+1;lp=(count/count.sum()).log()
    choices=[]
    for alpha in [0,.1,.2,.3,.4,.5,.6]:
        corrected=zs*scale+bias-alpha*lp
        result=measure(sel['y'],corrected.argmax(1));choices.append(dict(alpha=alpha,accuracy=result['accuracy'],macro_f1=result['macro_f1']))
    arms={k:max(choices,key=lambda r:r[k]) for k in ("accuracy","macro_f1")}
    out=HERE/"runs";out.mkdir(exist_ok=True)
    name=f"{mode}_{seed}"
    torch.save(dict(mode=mode,width=x.shape[1],weights=net.state_dict(),scale=scale,bias=bias,lp=lp,arms=arms),out/(name+".pt"))
    print(name,arms,flush=True)
    return dict(seed=seed,arms=arms,parameters=sum(v.numel() for v in net.parameters()),choices=choices)

if __name__=="__main__":
    setup(3);tr=load("train");cal=load("calibration");sel=load("selection")
    parser=argparse.ArgumentParser();parser.add_argument("modes",nargs="+");parser.add_argument("--seed",type=int,default=811);a=parser.parse_args()
    for mode in a.modes:
        result=train_mode(mode,tr,cal,sel,a.seed)
        (HERE/"runs"/f"{mode}_{a.seed}.json").write_text(json.dumps(result,indent=2))
