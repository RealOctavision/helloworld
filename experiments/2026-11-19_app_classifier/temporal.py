"""Causal 53-service adaptation: learn new residual margins around stored flow examples."""
import json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from models import HERE,EXP,turns,setup
PAIR=EXP/'2026-11-18_pairwise_quic'
sys.path.insert(0,str(PAIR))
from compare import load,score,prior
import torch
from torch.nn import functional as F
SEEDS=['results','results_s9512','results_s9513']

def fit_support(r,o,use_turn):
    h=np.concatenate([r['h'],o['h']]); z=np.concatenate([r['z'],o['z']]);y=np.concatenate([r['y'],o['y']]).astype('i8')
    t=turns(np.concatenate([r['x'],o['x']]))
    rng=np.random.default_rng(19371)
    ai=np.concatenate([rng.choice(ids,min(len(ids),8),replace=False) for c in range(53) if len(ids:=np.flatnonzero(y==c))])
    ah=h[ai];at=t[ai]
    def design(h,t):
        kernel=np.exp(-10*np.maximum(0,1-h@ah.T/16.))
        if use_turn:
            d=(np.sum(t*t,1)[:,None]+np.sum(at*at,1)[None]-2*t@at.T).clip(0)
            kernel*=.5+.5*np.exp(-d/4)
        return np.column_stack([h,kernel]).astype('f4')
    f=torch.from_numpy(design(h,t));zi=torch.from_numpy(z);yi=torch.from_numpy(y)
    layer=torch.nn.Linear(f.shape[1],53)
    torch.nn.init.zeros_(layer.weight);torch.nn.init.zeros_(layer.bias)
    counts=np.bincount(y,minlength=53)+.1;off=torch.tensor(np.log((counts/counts.sum())/prior),dtype=torch.float32)
    rng=torch.Generator().manual_seed(22031);opt=torch.optim.AdamW(layer.parameters(),lr=.012,weight_decay=.03)
    for step in range(180):
        # Equal updates per month, with two recent examples for every archival example.
        ix=torch.cat([torch.randint(len(r['y']),(128,),generator=rng),len(r['y'])+torch.randint(len(o['y']),(64,),generator=rng)])
        d=layer(f[ix]);loss=F.cross_entropy(zi[ix]+d+off,yi[ix])+.013*d.square().mean()
        opt.zero_grad();loss.backward();opt.step()
    def predict(query):
        with torch.inference_mode():return np.concatenate([layer(torch.from_numpy(design(query['h'][i:i+1024],turns(query['x'][i:i+1024])))).numpy() for i in range(0,len(query['y']),1024)])
    return predict

def run():
    ft=json.loads((EXP/'2026-11-18_novelty_probe/finetune_results.json').read_text())
    out={}
    for regime in ['natural','quota']:
        gains={}
        for name,use_turn in [('embedding',False),('embedding_turn',True)]:
            s=SEEDS[0];r=load(202502,regime,s);o=load(202412,'quota',s);q=load(202503,'test',s)
            dz=fit_support(r,o,use_turn)(q)
            gains[name]=max([.25,.5,.75,1.,1.25],key=lambda gain:score(q['y'],(q['z']+gain*dz).argmax(1),q['w'])['f1'])
        months={}
        for mo in [202504,202505]:
            rows=[]
            for j,s in enumerate(SEEDS):
                r=load(mo-1,regime,s);o=load(202412,'quota',s);q=load(mo,'fresh',s)
                row={'frozen':score(q['y'],q['z'].argmax(1),q['w'])['f1'],'finetune':ft[str(mo)][regime]['seeds'][j]['finetune']}
                for name,use_turn in [('embedding',False),('embedding_turn',True)]:
                    delta=fit_support(r,o,use_turn)(q);row[name]=score(q['y'],(q['z']+gains[name]*delta).argmax(1),q['w'])['f1']
                rows.append(row)
            months[str(mo)]={name:float(np.mean([r[name] for r in rows])) for name in rows[0]}
            months[str(mo)]['by_seed']=rows
        out[regime]={'march_choices':gains,'months':months}
        print(regime,{m:{k:round(n,2) for k,n in p.items() if k!='by_seed'} for m,p in months.items()},flush=True)
    (HERE/'temporal_results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()
