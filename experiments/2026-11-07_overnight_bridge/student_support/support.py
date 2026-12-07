"""Fully paired supervised-support and champion-distillation comparison."""
import argparse
import copy
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
D=HERE.parent
sys.path.insert(0,str(D/'kd'))
from setup_kd import BASE,blocks,rc,setup,timestamp,weights_hash
from frozen_kd import load_student as load_base
from select_blend import blend

MONTHS=(202406,202408,202410,202501,202502,202503)
PROBS=np.repeat(np.array([1/6,1/6,1/6,.10,.15,.25])/20,20)
ARMS=('original_CE','original_KD','expanded_CE','expanded_KD')
STEPS=3000
BATCH=128

def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('u1')).hexdigest()

def exact(a):
    return np.ascontiguousarray(a,dtype='<i4').reshape(len(a),90).view('V360').ravel()

def arrays(path,cols):
    with np.load(path) as z:return [z[k] for k in cols]

def bank(seed):
    meta=rc.read(D/'teacher/extended/pool_lock.json')['fits'][str(seed)]
    path=D/f'teacher/extended/fit_{seed}.npz'
    assert rc.sha(path)==meta['sha256']
    x,y,ids,day=arrays(path,('X','y','id','day'))
    hx=[];hy=[];hi=[];hm=[]
    for name,p in list(blocks(seed))[1:]:
        u,v,w=arrays(p,('X','y','id'))
        hx.append(u);hy.append(v);hi.append(w);hm.append(np.full(len(w),int(name[-6:])))
    nh=sum(map(len,hi))
    old=nh+meta['old_n']
    x=np.concatenate([*hx,x]).astype('f4',copy=False)
    y=np.concatenate([*hy,y]).astype('i8');ids=np.concatenate([*hi,ids]);mo=np.concatenate([*hm,day//100])
    valid_ids=[];valid_ppi=[]
    for month in (202407,202411,202503):
        vx,vi=arrays(BASE/f'val_{month}.npz',('X','id'))
        valid_ids.append(vi);valid_ppi.append(exact(vx))
    keys=exact(x)
    keep=~(np.isin(ids,np.concatenate(valid_ids))|np.isin(keys,np.concatenate(valid_ppi)))
    rows=np.flatnonzero(keep)
    rows=np.sort(rows[np.unique(ids[rows],return_index=True)[1]])
    rows=np.sort(rows[np.unique(keys[rows],return_index=True)[1]])
    counts={'raw_history':nh,'raw_q1_original':meta['old_n'],'raw_q1_extra':meta['new_n'],
            'original_eligible':int((rows<old).sum()),'expanded_eligible':len(rows),
            'filtered_development':int((~keep).sum()),'dropped_train_duplicates':int(keep.sum()-len(rows))}
    return x[rows],y[rows],ids[rows],mo[rows],int((rows<old).sum()),counts

def stream(seed,y,mo):
    groups=np.searchsorted(MONTHS,mo)*20+y
    ns=np.bincount(groups,minlength=120);assert ns.shape==(120,) and np.all(ns)
    ix=np.argsort(groups,kind='stable');off=np.r_[0,np.cumsum(ns)[:-1]]
    rng=np.random.default_rng(seed+110702)
    grp=rng.choice(120,(STEPS,BATCH),p=PROBS)
    quant=rng.random((STEPS,BATCH))
    draw=ix[off[grp]+(ns[grp]*quant).astype('i8')]
    return draw,sha_array(grp),sha_array(quant)

def soft(seed,x,ids,indices):
    path=HERE/f'soft_{seed}.npz'
    lock=D/'teacher/extended/champion_lock.json'
    if not path.exists():
        sys.path.insert(0,str(D/'teacher'))
        from drive import bind
        bind()
        from extended import Teacher
        t=Teacher(seed,'champion')
        q=t.prob(x[indices].astype('f4',copy=False))
        assert q.shape==(len(indices),20) and np.isfinite(q).all()
        np.testing.assert_allclose(q.sum(1),1,atol=2e-5)
        with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,id=ids[indices],q=q,teacher=rc.sha(lock))
        path.with_suffix('.tmp').replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z['id'],ids[indices]);assert str(z['teacher'])==rc.sha(lock)
        q=torch.zeros(len(ids),20)
        q[torch.from_numpy(indices)]=torch.from_numpy(z['q'])
    return q

def metrics(seed,net):
    out={}
    for month in (202407,202411,202503):
        path=BASE/f'val_{month}.npz'
        with np.load(path) as z:
            y=z['y'];pred=rc.infer(net,z['X']).argmax(1)
            if month==202503:
                order=np.argsort(z['day'] if 'time_first' not in z.files else z['time_first'],kind='stable')
                date=z['day'];mid=np.unique(date)[len(np.unique(date))//2]
                assert np.all(np.diff(date[order])>=0)
                masks={'March_early':date<mid,'March_late':date>=mid}
            else:masks={str(month):np.ones(len(y),dtype=bool)}
        for label,keep in masks.items():
            assert np.unique(y[keep]).size==20
            out[label]=rc.metric(y[keep],pred[keep],20)
    return out

def fit(seed,arm,parent,x,y,q,ix):
    dest=HERE/f'{arm}_{seed}.pt'
    if dest.with_suffix('.json').exists():
        rec=rc.read(dest.with_suffix('.json'));assert rc.sha(dest)==rec['sha']
        return rec
    torch.manual_seed(seed+31709);jitter=torch.Generator().manual_seed(seed+107)
    net=copy.deepcopy(parent).requires_grad_(True).train()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    params=[{'params':net.encoder.parameters()},{'params':[p for n,p in net.named_parameters() if not n.startswith('encoder.')]}]
    opt=torch.optim.AdamW(params,weight_decay=.0005)
    for step,rows in enumerate(ix):
        idx=torch.from_numpy(rows)
        xx=x[idx].clone()
        if step%2==0:
            noise=torch.randint(-8,9,xx[:,2].shape,generator=jitter)
            xx[:,2]=torch.where(xx[:,1]!=0,(xx[:,2]+noise).clamp(1,1500),0)
        fac=.25+.375*(1+math.cos(math.pi*step/STEPS))
        for group,lr in zip(opt.param_groups,(.00006,.0002)):group['lr']=fac*lr
        logits=net(xx)
        ce=F.cross_entropy(logits,y[idx],label_smoothing=.015)
        loss=ce if arm.endswith('CE') else .65*ce-.35*(q[idx]*logits.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),net.parameters()):a.lerp_(b,.02)
            for a,b in zip(ema.buffers(),net.buffers()):a.copy_(b)
        if (step+1)%1000==0:print(seed,arm,step+1,flush=True)
    net.load_state_dict(blend(parent.state_dict(),ema.state_dict(),.75));net.eval()
    tmp=dest.with_suffix('.tmp');torch.save(net.state_dict(),tmp);tmp.replace(dest)
    rec=dict(arm=arm,seed=seed,sha=rc.sha(dest),parent=weights_hash(parent),sampling=sha_array(ix),
             distinct=len(np.unique(ix)),dropout_end=sha_array(torch.get_rng_state().numpy()),
             jitter_end=sha_array(jitter.get_state().numpy()),dev=metrics(seed,net),utc=timestamp())
    rc.dump(dest.with_suffix('.json'),rec);return rec

def run(seed):
    design=rc.read(HERE/'design.json');assert design['program']==rc.sha(Path(__file__)) and design['plan']==rc.sha(HERE/'PLAN.md')
    x,y,ids,mo,old,n=bank(seed)
    draws={};streams={}
    for name,stop in [('original',old),('expanded',len(y))]:
        ix,grp,quant=stream(seed,y[:stop],mo[:stop]);draws[name]=ix;streams[name]=(grp,quant)
    assert streams['original']==streams['expanded']
    union=np.unique(np.concatenate([i.ravel() for i in draws.values()]))
    print('ready data',seed,n,len(union),flush=True)
    q=soft(seed,x,ids,union);parent=load_base(seed,seed,'KD')
    n.update(union_soft_teacher_rows=len(union),soft_sha=rc.sha(HERE/f'soft_{seed}.npz'),streams=streams,source_parent=weights_hash(parent))
    base=metrics(seed,parent);x=torch.from_numpy(x);y=torch.from_numpy(y)
    recs={a:fit(seed,a,parent,x,y,q,draws[a.split('_')[0]]) for a in ARMS}
    for name in draws:
        for k in ['sampling','dropout_end','jitter_end','parent']:
            assert recs[name+'_CE'][k]==recs[name+'_KD'][k]
    rc.dump(HERE/f'seed_{seed}.json',dict(n=n,base=base,results=recs))

def load(seed,arm='selected'):
    lock=rc.read(HERE/'lock.json')
    if arm=='selected':arm=lock['selected']
    model=load_base(seed,seed,'KD')
    if arm!='base':
        p=HERE/f'{arm}_{seed}.pt';assert rc.sha(p)==lock['checkpoints'][str(seed)][arm]
        model.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    return model.eval()

def lock():
    h={};g={}
    for seed in (301,302):
        rec=rc.read(HERE/f'seed_{seed}.json')
        h[seed]={a:r['sha'] for a,r in rec['results'].items()}
        val=rec['results']['expanded_KD']['dev'];b=rec['base']
        g[seed]=all(val[m]['natural']>b[m]['natural'] for m in ('March_early','March_late')) and all(val[m]['uniform']-b[m]['uniform']>=-.003 for m in b)
    rc.dump(HERE/'lock.json',dict(checkpoints=h,gates=g,selected='expanded_KD' if all(g.values()) else 'base',design=rc.sha(HERE/'design.json'),utc=timestamp()))

if __name__=='__main__':
    arg=sys.argv[1];setup()
    if arg=='design':
        assert not (HERE/'design.json').exists()
        rc.dump(HERE/'design.json',dict(program=rc.sha(Path(__file__)),plan=rc.sha(HERE/'PLAN.md'),teacher=rc.sha(D/'teacher/extended/champion_lock.json'),pool=rc.sha(D/'teacher/extended/pool_lock.json'),base=rc.sha(D/'kd/crossed/lock.json'),utc=timestamp()))
    elif arg=='lock':lock()
    else:run(int(arg))
