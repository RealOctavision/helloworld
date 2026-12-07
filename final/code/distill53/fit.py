"""Train and select small residual students on frozen end-to-end teacher decisions."""
import argparse
import json
import math
import sys
import numpy as np
import torch
from torch.nn import functional as F
from data import HERE,CACHE,CLASSES,OLD,FlowSet,dump
from network import Residual
sys.path.insert(0,str(OLD))
from motifs import pattern

PARTS=('train','trainplus','spare','fresh11k')

def macro(y,p):
    cm=np.bincount(y.astype('i8')*53+p,minlength=53**2).reshape(53,53)
    return float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)))

def training_scores():
    zz,yy,hh=[],[],[]
    for name in PARTS:
        ds=FlowSet(name)
        rows=np.load(CACHE/(name+'_rows.npy'))
        zz.append(ds.z[rows])
        yy.append(ds.y[rows]);hh.append(np.load(CACHE/(name+'_teacher.npy')))
    return (torch.from_numpy(np.concatenate(zz)).float(),
            torch.from_numpy(np.concatenate(yy)).long(),torch.from_numpy(np.concatenate(hh)).long())

def all_features(k):
    return torch.from_numpy(np.concatenate([np.load(CACHE/f'{name}_{k}.npy',mmap_mode='r') for name in PARTS]))

def offset_for_macro(z,y):
    # On the calibration half only, shrink rare-class estimates toward zero.
    bias=np.zeros(53,'f4')
    support=np.bincount(y,minlength=53)
    for step in (.35,.16):
        for c in np.argsort(-support):
            current=(z+bias).argmax(1)
            score=z[:,c]+bias[c]
            others=z+bias
            others[:,c]=-np.inf
            alt=others.argmax(1)
            margin=score-others[np.arange(len(y)),alt]
            old=macro(y,current)
            values=[old]
            offsets=[0.,step,-step]
            for delta in offsets[1:]:
                new=np.where(margin+delta>0,c,alt)
                penalty=.00003*abs(delta)/(1+support[c]/100)
                values.append(macro(y,new)-penalty)
            bias[c]+=offsets[np.argmax(values)]
    return bias

def train(name,aux,soft,y,hard,valid_aux,cal,valid_y,prior):
    torch.manual_seed(241124)
    generator=torch.Generator().manual_seed(241125)
    z=all_features(name)
    zv=torch.from_numpy(np.load(CACHE/f'valid_{name}.npy'))
    align=soft.argmax(1)!=hard
    frequency=torch.bincount(y,minlength=53).float()
    # Keep rare-service enrichment useful without letting it set deployment priors.
    weight=(prior/(frequency/frequency.sum()).clamp_min(1.e-7)).clamp(.08,5.).sqrt()
    weight/=weight[y].mean()
    target=(soft/2).softmax(1)
    net=Residual(z.shape[1]+aux.shape[1])
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.006)
    history=[]
    best=None
    for epoch in range(12):
        net.train()
        for group in optimizer.param_groups:
            group['lr']=.0013*(.15+.85*(1+math.cos(math.pi*epoch/12))/2)
        for ix in torch.randperm(len(y),generator=generator).split(1024):
            out=z[ix]+net(z[ix],aux[ix])
            kd=-(target[ix]*(out/2).log_softmax(1)).sum(1)*4
            final=F.cross_entropy(out,hard[ix],reduction='none')
            truth=F.cross_entropy(out,y[ix],reduction='none')
            loss=(weight[y[ix]]*(.48*kd+.34*(1+align[ix].float())*final+.18*truth)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5)
            optimizer.step()
        if epoch+1 not in (3,6,9,12):continue
        with torch.no_grad():
            delta=torch.cat([net(a,b) for a,b in zip(zv.split(4096),valid_aux.split(4096))]).numpy()
        opts=[]
        lp=(prior/ prior.max()).clamp_min(1.e-8).log().numpy()
        for mix in (.65,1.,1.25):
            for tilt in (-.10,0.,.10):
                pred=(zv.numpy()[~cal]+mix*delta[~cal]-tilt*lp).argmax(1)
                opts.append((macro(valid_y[~cal],pred),mix,tilt))
        score,mix,tilt=max(opts)
        history.append(dict(epoch=epoch+1,f1=score,mix=mix,tilt=tilt))
        if best is None or score>best[0]:
            best=(score,mix,tilt,{k:v.detach().clone() for k,v in net.state_dict().items()},epoch+1)
        print(name,history[-1],flush=True)
    score,mix,tilt,state,epoch=best
    net.load_state_dict(state)
    with torch.no_grad():
        delta=torch.cat([net(a,b) for a,b in zip(zv.split(4096),valid_aux.split(4096))]).numpy()
    base=zv.numpy()+mix*delta-tilt*lp
    correction=offset_for_macro(base[cal],valid_y[cal])
    scale=max((0.,.5,1.),key=lambda k:macro(valid_y[~cal],(base[~cal]+k*correction).argmax(1)))
    bias=-tilt*lp+scale*correction
    score=macro(valid_y[~cal],(base[~cal]+scale*correction).argmax(1))
    checkpoint=dict(head=state,width=z.shape[1]+aux.shape[1],mix=mix,bias=torch.from_numpy(bias))
    torch.save(checkpoint,CACHE/f'{name}_head.pt')
    destination=HERE/'checkpoints'
    destination.mkdir(exist_ok=True)
    torch.save(checkpoint,destination/f'{name}_head.pt')
    dump(HERE/f'{name}_selection.json',dict(epoch=epoch,history=history,base=macro(valid_y[~cal],zv.numpy()[~cal].argmax(1)),
         selected=score,mix=mix,tilt=tilt,calibration_scale=scale,fit_rows=int(cal.sum()),selection_rows=int((~cal).sum())))
    print('locked',name,score,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=['g1','g3','accurate','compact'])
    args=parser.parse_args()
    torch.set_num_threads(4)
    aux=all_features('aux')
    zv=torch.from_numpy(np.load(CACHE/'valid_aux.npy'))
    ds=FlowSet('valid')
    yv=np.asarray(ds.y,dtype='i8')
    # No pattern can be used for both fitting the bias and selecting a setting.
    hashval=np.concatenate([pattern(ds.x[ds.original(ix)]) for ix in np.array_split(np.arange(len(yv)),24)])
    cal=(hashval%2)==0
    raw_prior=np.array(json.loads((HERE.parent/'2026-11-22_reranker_v2/natural.json').read_text())['frequency'])
    prior=torch.tensor(raw_prior/raw_prior.sum(),dtype=torch.float32)
    soft,y,hard=training_scores()
    for name in args.names:train(name,aux,soft,y,hard,zv,cal,yv,prior)
