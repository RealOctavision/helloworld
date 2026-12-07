"""Matched monthly adaptation on strictly earlier labels, with March-only selection."""
from pathlib import Path
import sys,copy,json
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'2026-11-18_novelty_probe'))
import finetune as ft
from compare import load,prior,score,CACHE
from probe import SEEDS,day_counts
C=53
def draw_inputs(x,gen):
    # Use observed packet order but vary the latency scale per flow and direction.
    x=x.clone()
    scale=torch.exp(torch.randn((len(x),2),generator=gen)*.48).clamp(.25,4)
    factor=torch.where(x[:,1]>0,scale[:,0:1],scale[:,1:2])
    x[:,0]=(x[:,0]*factor).clamp(0,65000)
    return x
@torch.no_grad()
def logits(model,inputs):
    return torch.cat([b+.75*ft.neural(model,model.base.features(x),m) for x,m,b in zip(*(v.split(256) for v in inputs))]).numpy()
def update(base,s,inputs,method,recent):
    net=copy.deepcopy(base).eval();net.requires_grad_(False)
    for mod in (net.base.backbone.cnn_ppi[-1],net.base.head,net.residual):mod.requires_grad_(True)
    param=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(param,lr=.0002,weight_decay=.01)
    y=torch.from_numpy(s['y']);x,m,b=inputs;old=torch.from_numpy(s['z'])
    count=np.bincount(s['y'],minlength=C)+.1
    adj=torch.tensor(np.log(count/count.sum()/prior),dtype=torch.float32)
    gen=torch.Generator().manual_seed(97001);aug=torch.Generator().manual_seed(46192)
    # Per-app embedding movement shrinks toward zero when recent labels are scarce.
    h=s['h'];shift=np.zeros(C)
    for c in range(C):
        a=h[:recent][s['y'][:recent]==c];d=h[recent:][s['y'][recent:]==c]
        if len(a)>=2 and len(d)>=2:
            shift[c]=min(1.,np.linalg.norm(a.mean(0)-d.mean(0))/2)*len(a)/(len(a)+8)
    shift=torch.tensor(shift,dtype=torch.float32)
    for step in range(96):
        i=torch.randint(len(y),(128,),generator=gen)
        def forward(xx):
            return b[i]+.75*ft.neural(net,net.base.features(xx),m[i])
        z=forward(x[i]);ce=F.cross_entropy(z+adj,y[i],reduction='none')
        if method=='plain':loss=ce.mean()
        elif method=='warp':
            view=forward(draw_inputs(x[i],aug));loss=.5*ce.mean()+.5*F.cross_entropy(view+adj,y[i])+.2*F.kl_div((view/2).log_softmax(1),(z.detach()/2).softmax(1),reduction='batchmean')*4
        elif method=='anchor':
            # Trust old non-target relationships on archive examples and low-drift classes.
            tz=old[i].clone();sz=z.clone()
            tz.scatter_(1,y[i,None],-1e4);sz.scatter_(1,y[i,None],-1e4)
            kd=F.kl_div((sz/2).log_softmax(1),(tz/2).softmax(1),reduction='none').sum(1)*4
            strength=torch.where(i<recent,.3*(1-shift[y[i]]),torch.full_like(ce,.65))
            loss=(ce+strength*kd).mean()
        elif method=='conflict':
            a=ce[i<recent].mean();d=ce[i>=recent].mean()
            g=torch.autograd.grad(a,param,retain_graph=True);v=torch.autograd.grad(d,param)
            dot=sum((u*w).sum() for u,w in zip(g,v))
            norm=sum(w.square().sum() for w in v)+1e-10
            coeff=torch.minimum(dot/norm,torch.zeros_like(dot))
            opt.zero_grad()
            for p,u,w in zip(param,g,v):p.grad=.5*(u+w-coeff*w)
            torch.nn.utils.clip_grad_norm_(param,5);opt.step();continue
        elif method=='mix':
            # Train on interpolated packet representations and metadata across source periods.
            other=torch.randperm(len(i),generator=aug);features=net.base.features(x[i])
            lam=.65+.30*torch.rand((len(i),1),generator=aug)
            mm=lam*m[i]+(1-lam)*m[i][other];hh=lam*features+(1-lam)*features[other]
            zz=lam*b[i]+(1-lam)*b[i][other]+.75*ft.neural(net,hh,mm)
            a=F.cross_entropy(zz+adj,y[i],reduction='none')
            d=F.cross_entropy(zz+adj,y[i][other],reduction='none')
            loss=.5*ce.mean()+.5*(lam[:,0]*a+(1-lam[:,0])*d).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(param,5);opt.step()
    return net
METHODS=['plain','warp','anchor','conflict','mix']
def stage(month,regime,seed):
    path=P/'time_cache'/f'{month}_{regime}_{seed}.npz';path.parent.mkdir(exist_ok=True)
    if not path.exists():
        q=load(month,'test' if month==202503 else 'fresh',seed);base=ft.network(seed);qi=ft.fixed_inputs(base,q)
        r=load(month-1,regime,seed);o=load(202412,'quota',seed);s=ft.support_set(r,o,True);si=ft.fixed_inputs(base,s)
        scores={k:logits(update(base,s,si,k,len(r['y'])),qi) for k in METHODS}
        np.savez(path,**scores,base=q['z'],y=q['y'],w=q['w'])
    return dict(np.load(path))
def settings(z):
    base=z['base']
    lp=np.log(prior).astype('f4')
    for name in METHODS+['soup','guard']:
        if name=='soup':a=np.mean([z[k] for k in METHODS],axis=0)
        elif name=='guard':
            stack=np.stack([z[k] for k in ['plain','warp','anchor']])
            mean=stack.mean(0);std=stack.std(0)
            a=mean-.7*std
        else:a=z[name]
        for mix in [.7,1.,1.25]:
            logits=base+mix*(a-base)
            for tilt in [-.3,0,.3,.6]:
                yield name,mix,tilt,(logits-tilt*lp).argmax(1)
def run():
    out={};locks={}
    for reg in ['natural','quota']:
        d=stage(202503,reg,SEEDS[0]);opts={}
        for name,m,t,p in settings(d):
            v=score(d['y'],p,d['w'])
            if name not in opts or v['f1']>opts[name]['f1']:opts[name]=dict(mix=m,tilt=t,f1=v['f1'])
        win=max(opts,key=lambda name:opts[name]['f1']);locks[reg]=dict(arms=opts,winner=win)
    (P/'time_lock.json').write_text(json.dumps(locks,indent=2))
    for reg,lock in locks.items():
        out[reg]={}
        for mo in [202504,202505]:
            keys=['plain_original','frozen',*lock['arms']]
            rows={k:[] for k in keys};drawsout={k:[] for k in keys}
            day=np.load(CACHE/f'{mo}_fresh_days.npy');n=int(day.max()+1)
            draws=np.random.default_rng(4119+mo).multinomial(n,np.full(n,1/n),size=1000)
            for seed in SEEDS:
                d=stage(mo,reg,seed)
                pred={'plain_original':d['plain'].argmax(1),'frozen':d['base'].argmax(1)}
                for name,m,t,p in settings(d):
                    opt=lock['arms'][name]
                    if m==opt['mix'] and t==opt['tilt']:pred[name]=p
                for k,p in pred.items():
                    v=score(d['y'],p,d['w']);rows[k].append([v['accuracy'],v['f1']])
                    tab=day_counts(d,p,day);drawsout[k].append((200*(draws@tab[:,:,0])/np.maximum(1,draws@tab[:,:,1])).mean(1))
            res={k:dict(accuracy=np.mean(rows[k],axis=0)[0],f1=np.mean(rows[k],axis=0)[1],seeds=rows[k],
                diff_vs_tuned_plain_day95=np.quantile(np.mean(drawsout[k],0)-np.mean(drawsout['plain'],0),[.025,.975]).tolist()) for k in rows}
            out[reg][mo]=res
            (P/'time_results.json').write_text(json.dumps(out,indent=2));print(reg,mo,lock['winner'],res[lock['winner']]['f1'],flush=True)
if __name__=='__main__':
    ft.setup(2)
    with threadpool_limits(limits=2):run()
