"""Time-ordered replay: downweight old labeled examples atypical of recent examples of the same app."""
from pathlib import Path
import sys,copy,json
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-11-18_novelty_probe'))
import finetune as ft
from compare import load,prior,score
from pair_repair import C

def weights(r,o,kind,temperature):
    # Old and recent conditional class means define the direction of drift in a frozen embedding.
    rng=np.random.default_rng(2501);allh=np.concatenate([r['h'],o['h']]);var=np.maximum(allh.var(0),.015)
    wt=np.ones(len(o['y']),'f4')
    for c in range(C):
        a=r['h'][r['y']==c];ix=np.flatnonzero(o['y']==c);b=o['h'][ix]
        if len(a)<3 or len(b)<3:continue
        direction=(a.mean(0)-b.mean(0))/np.sqrt(var)
        dif=(b-b.mean(0))/np.sqrt(var)
        val=dif@direction/np.sqrt(np.square(direction).sum()+1)
        shrink=len(a)/(len(a)+12)
        w=np.exp(np.clip(temperature*shrink*val,-2,2))
        wt[ix]=w/w.mean()
        if kind=='shuffle':wt[ix]=rng.permutation(wt[ix])
    return torch.from_numpy(np.r_[np.ones(len(r['y']),'f4'),wt])

def update(base,support,inp,w,rate):
    model=copy.deepcopy(base).eval();model.requires_grad_(False)
    for mod in (model.base.backbone.cnn_ppi[-1],model.base.head,model.residual):mod.requires_grad_(True)
    par=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(par,lr=rate,weight_decay=.01)
    y=torch.from_numpy(support['y']);cnt=np.bincount(support['y'],minlength=C)+.1
    adj=torch.tensor(np.log(cnt/cnt.sum()/prior),dtype=torch.float32)
    x,m,b=inp;g=torch.Generator().manual_seed(97001)
    for _ in range(96):
        ix=torch.randint(len(y),(128,),generator=g)
        z=b[ix]+.75*ft.neural(model,model.base.features(x[ix]),m[ix])
        loss=(F.cross_entropy(z+adj,y[ix],reduction='none')*w[ix]).sum()/w[ix].sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(par,5);opt.step()
    return model
def stage(mo,regime,seed,temps,dev):
    base=ft.network(seed); q=load(mo,'test' if dev else 'fresh',seed);qx=ft.fixed_inputs(base,q)
    r=load(mo-1,regime,seed);o=load(202412,'quota',seed);s=ft.support_set(r,o,True);inp=ft.fixed_inputs(base,s)
    rows={}
    for k,temp in temps:
        w=weights(r,o,k,temp);pred=ft.predict(update(base,s,inp,w,.0002),qx)
        rows[k+'_'+str(temp)]=score(q['y'],pred,q['w'])['f1']
    return rows
def main():
    old=json.loads((HERE.parent/'2026-11-18_novelty_probe/finetune_results.json').read_text());result={}
    for regime in ('natural','quota'):
        dev=stage(202503,regime,ft.SEEDS[0],[('weight',v) for v in (0.,.5,1.,2.)],True)
        temp=float(max(dev,key=dev.get).split('_')[-1]);rows={}
        for mo in (202504,202505):
            vals=[stage(mo,regime,s,[('weight',0.),('weight',temp),('shuffle',temp)],False) for s in ft.SEEDS]
            rows[mo]={k:float(np.mean([d[k] for d in vals])) for k in vals[0]}
            rows[mo]['previous_finetune']=float(np.mean([r['finetune'] for r in old[str(mo)][regime]['seeds']]))
            rows[mo]['by_seed']=vals
        result[regime]=dict(dev=dev,temp=temp,months=rows)
        print(regime,temp,[rows[m]['weight_'+str(temp)] for m in rows],flush=True)
    (HERE/'replay_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    ft.setup(2)
    with threadpool_limits(limits=2):main()
