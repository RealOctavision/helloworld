"""Conditional in-budget response recovery from the trained 32,956-parameter convolutional student."""
import argparse
import copy
import math
import os
from datetime import datetime,timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import HERE,SEEDS,DEV,DATA,replay,metrics,n_params,data_for_fit,dev_sets,save_json,save_csv,setup
from selection import timestamp,rank,MONTHS
from evaluate import checked_lock,population,files,pred_from,predict
from tiny import transformed
DST=HERE/'tiny_recovery'


class Recovered(nn.Module):
    def __init__(self,active=True):
        super().__init__()
        self.active=active
        self.emb=nn.Embedding(1501,4,padding_idx=0)
        self.b0=nn.Conv1d(7,32,3,padding=1)
        self.b1=nn.Conv1d(32,64,3,padding=1)
        self.b2=nn.Sequential(nn.Conv1d(64,24,3,padding=1,bias=False),nn.Conv1d(24,64,1))
        self.old=nn.Linear(64,20)
        self.res=nn.Sequential(nn.Linear(582,20),nn.LayerNorm(20),nn.GELU(),nn.Linear(20,20))
        nn.init.zeros_(self.res[-1].weight);nn.init.zeros_(self.res[-1].bias)
        self.register_buffer('mean',torch.zeros(370));self.register_buffer('std',torch.ones(370))
        assert n_params(self)<=32956

    def logits(self,x,phase):
        mask=x[:,1:2]!=0
        cont=torch.stack([torch.log1p(x[:,0])/math.log1p(65000),x[:,1],x[:,2]/1500],1)
        h=torch.cat((cont,self.emb(x[:,2].long()).transpose(1,2)),1)
        for mod in (self.b0,self.b1,self.b2): h=F.relu(mod(h))*mask
        v=h.sum(2)/mask.sum(2).clamp_min(1)
        logits=self.old(v)
        if not self.active:return logits
        local=[h[:,:,a:b].sum(2)/mask[:,:,a:b].sum(2).clamp_min(1) for a,b in [(0,4),(4,12),(12,30)]]
        phase=((phase-self.mean)/self.std).clamp(-12,12)
        return logits+self.res(torch.cat([logits,*local,phase],1))

    def forward(self,x):
        return self.logits(x,torch.from_numpy(transformed(x.detach().numpy())))


@torch.no_grad()
def start(seed,train,active,mean,std):
    parent=replay.Student('mixed20',seed,'cnn33').model
    model=Recovered(active)
    q=parent.size_embedding.weight.double()
    counts=torch.from_numpy(np.bincount(train['X'][:,2].astype('i4').ravel(),minlength=1501)).double()+1
    _,_,vt=torch.linalg.svd(q*counts.sqrt()[:,None],full_matrices=False)
    p=vt[:4]
    model.emb.weight.copy_((q@p.T).float())
    pre=parent.blocks[0]
    model.b0.weight[:,:3].copy_(pre.weight[:,:3])
    model.b0.weight[:,3:].copy_(torch.einsum('oik,ri->ork',pre.weight[:,3:].double(),p).float())
    model.b0.bias.copy_(pre.bias)
    model.b1.load_state_dict(parent.blocks[1].state_dict())
    late=parent.blocks[2]
    u,s,vt=torch.linalg.svd(late.weight.flatten(1).double(),full_matrices=False)
    scale=s[:24].sqrt()
    model.b2[0].weight.copy_((scale[:,None]*vt[:24]).reshape(24,64,3).float())
    model.b2[1].weight.copy_((u[:,:24]*scale).unsqueeze(-1).float())
    model.b2[1].bias.copy_(late.bias)
    model.old.load_state_dict(parent.head.state_dict())
    model.mean.copy_(mean);model.std.copy_(std)
    return model


def converted(x):
    target=torch.empty((len(x),370))
    for i in range(0,len(x),2048):
        target[i:i+2048]=torch.from_numpy(transformed(x[i:i+2048]))
    return target


@torch.inference_mode()
def dev_eval(m,dev,fs):
    out={}
    for k,d in dev.items():
        x=torch.as_tensor(d['X'],dtype=torch.float32)
        p=torch.cat([m.logits(b,f).argmax(1) for b,f in zip(x.split(192),fs[k].split(192))]).numpy()
        out[k]=metrics(d['y'],p)
    return out


def go():
    lock=checked_lock()
    base=replay.read(DATA/'cnn33_selected.json')['scores']
    tv=lock['arms']['tiny_representative'];ledger=list(__import__('csv').DictReader((HERE/'final_dev_ledger.csv').open()))
    recent=[r for r in ledger if r['family']==tv['family'] and r['setting']==tv['setting'] and r['month']=='202503']
    condition=all(float(r['natural'])<100*base[r['seed']]['202503']['natural'] for r in recent)
    if not (DST/'start.json').exists():
        remain=(datetime(2026,11,7,2,0,tzinfo=timezone.utc)-datetime.now(timezone.utc)).total_seconds()
        if len(recent)!=2 or not condition or remain<5400:
            save_json(DST/'skipped.json',dict(utc=timestamp(),conditional_fail=condition,remain_seconds=remain));return
        save_json(DST/'start.json',dict(utc=timestamp(),condition=condition,policy=replay.sha(HERE/'TINY_RECOVERY.md'),
                  code=replay.sha(HERE/'tiny_recovery.py'),upstream_development=replay.sha(HERE/'final_dev_ledger.csv')))
    for s in SEEDS:
        train,soft=data_for_fit(s);dev=dev_sets()
        x=torch.from_numpy(train['X']);y=torch.from_numpy(train['y']).long()
        features=converted(train['X']);dv={k:converted(d['X']) for k,d in dev.items()}
        sd,mean=torch.std_mean(features,dim=0,correction=0);sd=sd.clamp_min(.001)
        w=np.empty(len(y),'f4')
        for m in np.unique(train['month']):
            sel=train['month']==m;cnt=np.bincount(train['y'][sel],minlength=20);v=cnt[train['y'][sel]]**(-.75)
            w[sel]=v/v.sum()*(.5 if m==202500 else .5/3)
        weights=torch.from_numpy(w)
        for arm in ('oldcnn_kd','plus_ce','plus_kd'):
            receipt=DST/f'{s}_{arm}.json'
            if receipt.exists():
                for t in replay.read(receipt)['candidates']: assert replay.sha(DST/t['path'])==t['sha256']
                continue
            torch.manual_seed(20261109+s)
            model=start(s,train,arm.startswith('plus'),mean,sd)
            ema=copy.deepcopy(model).eval().requires_grad_(False)
            init=dev_eval(ema,dev,dv)
            ids={id(p) for p in model.res.parameters()}
            trunk=[p for p in model.parameters() if id(p) not in ids]
            rates=(.00025,.0015)
            opt=torch.optim.AdamW([{'params':trunk,'lr':rates[0]},{'params':model.res.parameters(),'lr':rates[1]}],weight_decay=.0005)
            gen=torch.Generator().manual_seed(20261109+s)
            candidates=[]
            for j in range(1,8001):
                for gr,lr in zip(opt.param_groups,rates): gr['lr']=lr*(.1+.9*.5*(1+math.cos(math.pi*(j-1)/8000)))
                i=torch.multinomial(weights,128,replacement=True,generator=gen)
                z=model.logits(x[i],features[i])
                ce=F.cross_entropy(z,y[i],label_smoothing=.015)
                loss=ce if arm.endswith('ce') else .65*ce+.35*(-soft[i]*z.log_softmax(1)).sum(1).mean()
                if not torch.isfinite(loss): raise FloatingPointError((s,j))
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                with torch.no_grad():
                    for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,.02)
                if j not in (4000,8000):continue
                p=DST/f'{arm}_{s}_{j}.pt'
                torch.save(dict(state=ema.state_dict(),active=ema.active),p)
                score=dev_eval(ema,dev,dv)
                candidates.append(dict(path=p.name,sha256=replay.sha(p),step=j,scores=score,nparams=n_params(ema)))
                print(s,arm,j,[round(score[k]['natural'],3) for k in DEV],flush=True)
            save_json(receipt,dict(seed=s,arm=arm,initial=init,candidates=candidates,policy=replay.sha(HERE/'TINY_RECOVERY.md')))
    candidates=[]
    for arm in ('oldcnn_kd','plus_ce','plus_kd'):
        by={s:replay.read(DST/f'{s}_{arm}.json')['candidates'] for s in SEEDS}
        for j in (0,1):
            sel={str(s):by[s][j] for s in SEEDS}
            diff=[sel[str(s)]['scores'][k]['uniform']-100*base[str(s)][k]['uniform'] for s in SEEDS for k in DEV[:2]]
            hist=[sel[str(s)]['scores'][k]['uniform'] for s in SEEDS for k in DEV[:2]]
            nat=[sel[str(s)]['scores'][DEV[2]]['natural'] for s in SEEDS]
            candidates.append(dict(arm=arm,step=sel['301']['step'],history_gate=min(diff)>=-.5,min_march=min(nat),
                                  avg_march=sum(nat)/2,min_history=min(hist),seeds=sel))
    arms={a:max([r for r in candidates if r['arm']==a],key=rank) for a in ('oldcnn_kd','plus_ce','plus_kd')}
    arms['selected']=max(candidates,key=rank)
    for a in ('oldcnn_kd','plus_ce','plus_kd'): arms[a+'_8000']=next(r for r in candidates if r['arm']==a and r['step']==8000)
    save_json(DST/'lock.json',dict(utc=timestamp(),code=replay.sha(HERE/'tiny_recovery.py'),
              start=replay.sha(DST/'start.json'),arms=arms))


def confirm():
    if (DST/'skipped.json').exists(): return
    lock=replay.read(DST/'lock.json');assert lock['code']==replay.sha(HERE/'tiny_recovery.py')
    rows=[]
    for m in MONTHS:
        d=population(m)
        for s in SEEDS:
            p,rr=files(m,s)
            note=replay.read(rr);assert replay.sha(p)==note['predictions_sha256']
            with np.load(p) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                refs={a:metrics(d['y'],pred_from(z,note,a),d['weight'])['natural'] for a in ('teacher','cnn33','tiny_representative')}
            cache={}
            for arm,r in lock['arms'].items():
                cp=DST/r['seeds'][str(s)]['path'];assert replay.sha(cp)==r['seeds'][str(s)]['sha256']
                pack=torch.load(cp,weights_only=True,map_location='cpu')
                model=Recovered(pack['active']);model.load_state_dict(pack['state']);model.eval()
                if cp.name not in cache:cache[cp.name]=predict(model,d['X'])
                q=metrics(d['y'],cache[cp.name],d['weight'])
                rows.append(dict(month=m,seed=s,arm=arm,setting=r['arm'],step=r['step'],parameters=n_params(model),
                     natural=q['natural'],uniform=q['uniform'],accuracy=q['accuracy'],teacher_gap_pp=refs['teacher']-q['natural'],
                     delta_old33_pp=q['natural']-refs['cnn33'],delta_scratch32_pp=q['natural']-refs['tiny_representative']))
            np.savez_compressed(DST/f'{m}_s{s}_pred.npz',id=d['id'],**cache)
            print('tiny recovery confirm',m,s,flush=True)
    save_csv(DST/'scores.csv',rows)
    save_json(DST/'receipt.json',dict(utc=timestamp(),lock_sha256=replay.sha(DST/'lock.json'),scores_sha256=replay.sha(DST/'scores.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','confirm']);a=p.parse_args()
    setup();DST.mkdir(exist_ok=True)
    go() if a.stage=='train' else confirm()
