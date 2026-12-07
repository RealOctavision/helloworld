"""Conditional paired-encoder compression. No teacher or trees remain in the packaged student."""
import argparse
import copy
import importlib.util
import math
import os
import sys
import time
from datetime import datetime,timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import (HERE,Q1,ROOT,RESEARCH,DATA,SEEDS,DEV,replay,array_hash,data_for_fit,dev_sets,metrics,n_params,save_csv,
                    save_json,setup)
from selection import timestamp,rank,MONTHS,TEACHER_PARAMS
from evaluate import checked_lock,population,predict,files,pred_from,baseline_model
from residual import normalize_from_training
from tiny import transformed
FACTOR=RESEARCH/'factorized_control'
sys.path.insert(0,str(FACTOR))
from factor_model import CompactTC,layers
DST=HERE/'dual'
DIM=2524


def branch(b,x,proj):
    h=b.embed(x); taps=[]
    for i in range(4):
        skip=b.parts[f'b{i}_skip'](h)
        v=F.relu(b.parts[f'b{i}_one'](h));v=F.relu(b.parts[f'b{i}_wide'](v))
        h=F.relu(skip+b.parts[f'b{i}_out'](v))
        if i in (1,2):
            k='u' if i==1 else 'v'
            pooled=F.adaptive_avg_pool1d(h.transpose(1,2),6 if i==1 else 4)
            taps.append((proj[k]@pooled).flatten(1))
    exponent=b.p.clamp(.5,16)
    pooled=((torch.logsumexp(h.clamp_min(1e-6).log()*exponent,dim=1)-math.log(h.size(1)))/exponent).exp()
    return pooled,taps


class Dual(nn.Module):
    def __init__(self,ra,rb,ipt_len,group):
        super().__init__()
        self.a=CompactTC(ra,ipt_len);self.a.head=nn.Identity()
        self.b=CompactTC(rb,ipt_len)
        self.register_buffer('u',torch.zeros(48,256));self.register_buffer('v',torch.zeros(64,384))
        self.register_buffer('mean',torch.zeros(DIM));self.register_buffer('std',torch.ones(DIM))
        self.register_buffer('gate',torch.ones(DIM))
        self.group=group
        # features = A[448+288+256], B[same]+20, raw150, phase370.
        if group=='pub':self.gate[992:2004]=0
        if group=='deep':self.gate[:992]=0
        if group not in ('pub','deep','both'): raise ValueError(group)
        self.head=nn.Sequential(nn.Linear(DIM,88),nn.LayerNorm(88),nn.GELU(),nn.Linear(88,64),nn.LayerNorm(64),
                                nn.GELU(),nn.Linear(64,20))
        if n_params(self)>509562: raise ValueError(n_params(self))

    @torch.no_grad()
    def extract(self,x):
        proj={'u':self.u,'v':self.v}
        a,ta=branch(self.a,x,proj);b,tb=branch(self.b,x,proj)
        scaled=x[:,2]/1500
        raw=torch.cat([x[:,1],scaled,scaled*x[:,1],torch.log1p(x[:,0])/12,(x[:,1]!=0).float()],1)
        z=torch.cat([F.normalize(a,dim=1),*ta,F.normalize(b,dim=1),*tb,self.b.head(b).softmax(1),raw,
                     torch.from_numpy(transformed(x.detach().numpy()))],1)
        assert z.shape[1]==DIM
        return z

    def read(self,z):
        return self.head(((z-self.mean)/self.std).clamp(-12,12)*self.gate)

    def forward(self,x): return self.read(self.extract(x))


def factor_fit_module():
    spec=importlib.util.spec_from_file_location("mixed20_saved_fourblock_fit",FACTOR/'fit.py')
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj


def get_hints(train,seed,idx):
    tags=('recent','history_202406','history_202408','history_202410')
    hints=torch.empty(len(idx),1984)
    offset=0
    src={}
    for name in tags:
        p=DATA/f'features_{name}_{seed}.npz'
        r=replay.read(p.with_suffix('.json'))
        assert replay.sha(p)==r['sha256']
        with np.load(p) as z:
            ids=z['id'];end=offset+len(ids)
            np.testing.assert_array_equal(ids,train['id'][offset:end])
            take=(idx>=offset)&(idx<end)
            hints[take]=torch.from_numpy(z['f'][idx[take]-offset,:1984])
            offset=end
        src[name]=r['sha256']
    assert offset==len(train['id'])
    return hints,src


def hint_train(b,name,x,target,proj,seed):
    # Reorder original f [global_A,global_B,taps_A1,A2,B1,B2] into one branch sequence.
    select=(slice(0,448),slice(896,1184),slice(1184,1440)) if name=='pub' else (
        slice(448,896),slice(1440,1728),slice(1728,1984))
    y=torch.cat([target[:,s] for s in select],1)
    scale=y.std(0,correction=0).clamp_min(.025)
    gen=torch.Generator().manual_seed(seed+20261107)
    opt=torch.optim.AdamW(b.parameters(),lr=.00008,weight_decay=.0001)
    history=[]
    for j in range(1,601):
        idx=torch.randint(len(y),(64,),generator=gen)
        pooled,taps=branch(b,x[idx],proj)
        result=torch.cat([F.normalize(pooled,dim=1),*taps],1)
        err=((result-y[idx])/scale).square()
        loss=(err[:,:448].mean()+err[:,448:736].mean()+err[:,736:].mean())/3
        if not torch.isfinite(loss): raise FloatingPointError((seed,name,j))
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(b.parameters(),5,error_if_nonfinite=True);opt.step()
        if j in (1,200,400,600): history.append([j,float(loss.detach())])
    return history


def load_encoder(pack):
    m=Dual(pack['a'],pack['b'],pack['ipt_len'],pack.get('group','both'))
    m.load_state_dict(pack['state'])
    return m.eval()


def pack(model):
    return dict(a=model.a.ranks,b=model.b.ranks,ipt_len=len(model.a.ipt_bins),group=model.group,state=model.state_dict())


def mac(model):
    # Each explicit rank factor is used at 30 positions. Projection after pooling saves multiplications.
    body=0
    for b in (model.a,model.b):
        body+=sum((i*k+o)*b.ranks[n] for n,i,o,k in layers())
        body+=10*20
    return body*30+2*(48*256*6+64*384*4)+448*20+2524*88+88*64+64*20


def make_encoder(train,seed):
    path=DST/f'encoder_{seed}.pt'
    rec=path.with_suffix('.json')
    if rec.exists():
        d=replay.read(rec)
        assert replay.sha(path)==d['encoder_sha256'] and d['policy_sha256']==replay.sha(HERE/'DUAL_CONDITION.md')
        return load_encoder(torch.load(path,weights_only=True,map_location='cpu'))
    original=replay.Teacher('mixed20',seed)
    ex=original.old.base.extractor
    x=torch.from_numpy(train['X']).float();y=torch.from_numpy(train['y']).long()
    fit=factor_fit_module()
    models,stats={},{}
    rng=np.random.default_rng(20261108+seed)
    idx=np.concatenate([rng.choice(np.flatnonzero(train['y']==i),min(512,int((train['y']==i).sum())),replace=False)
                       for i in range(20)])
    hints,src=get_hints(train,seed,idx)
    for name,orig in [('pub',ex.pub),('deep',ex.deep)]:
        b,st=fit.calibrate(orig,x,y,seed)
        if name=='pub':
            b.head=nn.Identity()
            # Only the public backbone is meaningful. The public task head in this legacy loader is random and unused.
            st.pop('calibration_logit_rmse',None)
            st.pop('calibration_teacher_agreement',None)
        st['hint_loss']=hint_train(b,name,x[idx],hints,ex.proj,seed)
        models[name],stats[name]=b,st
    a,b=models['pub'],models['deep']
    m=Dual(a.ranks,b.ranks,len(a.ipt_bins),'both')
    m.a.load_state_dict(a.state_dict());m.b.load_state_dict(b.state_dict())
    m.u.copy_(ex.proj['u']);m.v.copy_(ex.proj['v'])
    assert mac(m)<10000000
    cp=path.with_suffix('.tmp');torch.save(pack(m),cp);os.replace(cp,path)
    save_json(rec,dict(encoder_sha256=replay.sha(path),policy_sha256=replay.sha(HERE/'DUAL_CONDITION.md'),
              seed=seed,cost_macs=mac(m),parameters=n_params(m),training_labels=len(y),
              hints_n=len(idx),hint_fit_id_sha256=array_hash(train['id'][idx]),hint_sources=src,diagnostics=stats))
    return m.eval()


def features(encoder,x,path):
    dest=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(x),DIM))
    for i in range(0,len(x),96):
        f=encoder.extract(torch.as_tensor(x[i:i+96],dtype=torch.float32))
        assert torch.isfinite(f).all()
        dest[i:i+len(f)]=f.numpy()
    dest.flush()
    return torch.from_numpy(dest)


def train_one(seed,group,mode,encoder,train,soft,dev,v,dv,stats):
    rec=DST/f'fit_{seed}_{group}_{mode}.json'
    if rec.exists():
        for c in replay.read(rec)['candidates']: assert replay.sha(DST/c['path'])==c['sha256']
        return
    torch.manual_seed(seed+20261108)
    m=Dual(encoder.a.ranks,encoder.b.ranks,len(encoder.a.ipt_bins),group)
    m.a.load_state_dict(encoder.a.state_dict());m.b.load_state_dict(encoder.b.state_dict())
    m.u.copy_(encoder.u);m.v.copy_(encoder.v);m.mean.copy_(stats[0]);m.std.copy_(stats[1])
    ema=copy.deepcopy(m.head)
    w=np.empty(len(soft),'f4')
    y=torch.from_numpy(train['y']).long()
    for k in np.unique(train['month']):
        sel=train['month']==k
        cnt=np.bincount(train['y'][sel],minlength=20); a=cnt[train['y'][sel]]**(-.75)
        w[sel]=a/a.sum()*(.5 if k==202500 else .5/3)
    weights=torch.from_numpy(w)
    gen=torch.Generator().manual_seed(seed+20261108)
    opt=torch.optim.AdamW(m.head.parameters(),lr=.0015,weight_decay=.001)
    candidates=[]
    for j in range(1,8001):
        opt.param_groups[0]['lr']=.00015+.00135*.5*(1+math.cos(math.pi*(j-1)/8000))
        i=torch.multinomial(weights,256,replacement=True,generator=gen)
        z=m.read(v[i])
        ce=F.cross_entropy(z,y[i],label_smoothing=.015)
        loss=ce if mode=='ce' else .65*ce+.35*(-soft[i]*z.log_softmax(1)).sum(1).mean()
        if not torch.isfinite(loss): raise FloatingPointError((seed,j))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),m.head.parameters()):a.lerp_(b,.015)
        if j not in (4000,8000):continue
        live=m.head;m.head=ema
        cp=DST/f'{seed}_{group}_{mode}_{j}.pt';tmp=cp.with_suffix('.tmp')
        torch.save(pack(m),tmp);os.replace(tmp,cp)
        with torch.no_grad():score={k:metrics(dev[k]['y'],torch.cat([m.read(t).argmax(1) for t in dv[k].split(512)]).numpy()) for k in DEV}
        candidates.append(dict(path=cp.name,sha256=replay.sha(cp),step=j,scores=score,nparams=n_params(m)))
        m.head=live
        print(seed,group,mode,j,[round(score[k]['natural'],3) for k in DEV],flush=True)
    save_json(rec,dict(seed=seed,group=group,mode=mode,candidates=candidates,encoder_sha256=replay.sha(DST/f'encoder_{seed}.pt'),
              policy_sha256=replay.sha(HERE/'DUAL_CONDITION.md')))


def guard_cost():
    meta=replay.read(DST/'start.json')
    elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(meta['utc'])).total_seconds()
    if elapsed>=90*60:
        save_json(DST/'partial_budget.json',dict(utc=timestamp(),elapsed_seconds=elapsed,reason='90 minute resource guard'))
        raise TimeoutError("Conditional dual study reached the predeclared 90-minute compute allocation.")


def go():
    lock=checked_lock()
    allowed=not lock['representative']['meets_dev_target']
    if not (DST/'start.json').exists():
        remaining=(datetime(2026,11,7,2,0,tzinfo=timezone.utc)-datetime.now(timezone.utc)).total_seconds()
        if not allowed or remaining<7200:
            save_json(DST/'skipped.json',dict(utc=timestamp(),validation_guard=allowed,
                reason='representative passed the development gate or there is <2h before the agreed 02:00 UTC deadline'))
            return
        save_json(DST/'start.json',dict(utc=timestamp(),validation_guard=allowed,confirm_lock=replay.sha(HERE/'confirm_lock.json'),
                 policy_sha256=replay.sha(HERE/'DUAL_CONDITION.md'),code_sha256=replay.sha(HERE/'dual.py')))
    for s in SEEDS:
        guard_cost()
        train,soft=data_for_fit(s);dev=dev_sets()
        m=make_encoder(train,s)
        tmp={name:DST/f'.tmp_{name}_s{s}.npy' for name in ('fit',*DEV)}
        v=features(m,train['X'],tmp['fit'])
        dv={k:features(m,d['X'],tmp[k]) for k,d in dev.items()}
        stats=normalize_from_training(v)
        for g,mode in [('both','ce'),('both','kd'),('pub','kd'),('deep','kd')]:
            guard_cost()
            train_one(s,g,mode,m,train,soft,dev,v,dv,stats)
        del v,dv
        for p in tmp.values():p.unlink()
    choose()


def choose():
    ref=replay.read(DATA/'prefix3_selected.json')['scores']
    candidates=[]
    for g,mode in [('both','ce'),('both','kd'),('pub','kd'),('deep','kd')]:
        rr={s:replay.read(DST/f'fit_{s}_{g}_{mode}.json') for s in SEEDS}
        for j in (0,1):
            rec={str(s):rr[s]['candidates'][j] for s in SEEDS}
            dif=[rec[str(s)]['scores'][k]['uniform']-100*ref[str(s)][k]['uniform'] for s in SEEDS for k in DEV[:2]]
            nat=[rec[str(s)]['scores'][DEV[2]]['natural'] for s in SEEDS]
            candidates.append(dict(group=g,mode=mode,step=rec['301']['step'],seeds=rec,history_gate=min(dif)>=-.5,
                            min_history=min(rec[str(s)]['scores'][k]['uniform'] for s in SEEDS for k in DEV[:2]),
                            min_march=min(nat),avg_march=sum(nat)/2,
                            worst_history_diff=min(dif)))
    winner=max(candidates,key=rank)
    arms={f'{g}_{mode}':max([r for r in candidates if r['group']==g and r['mode']==mode],key=rank)
          for g,mode in [('both','ce'),('both','kd'),('pub','kd'),('deep','kd')]}
    arms['selected']=winner
    save_json(DST/'lock.json',dict(utc=timestamp(),code_sha256=replay.sha(HERE/'dual.py'),
                                  start_sha256=replay.sha(DST/'start.json'),arms=arms))
    print('dual locked',winner['group'],winner['mode'],winner['step'],winner['min_march'],flush=True)


def confirm():
    if (DST/'skipped.json').exists():return
    lock=replay.read(DST/'lock.json')
    assert lock['code_sha256']==replay.sha(HERE/'dual.py')
    rows=[];bench=[]
    for m in MONTHS:
        d=population(m)
        for s in SEEDS:
            guard_cost()
            ap,ar=files(m,s)
            rr=replay.read(ar)
            assert replay.sha(ap)==rr['predictions_sha256']
            with np.load(ap) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                refs={a:metrics(d['y'],pred_from(z,rr,a),d['weight'])['natural'] for a in ('teacher','prefix3','representative')}
            # Every head was trained on exactly the same frozen encoders, so share their extraction.
            unique={r['seeds'][str(s)]['path']:r for r in lock['arms'].values()}
            systems={}
            for filename,r in unique.items():
                cp=DST/filename
                assert replay.sha(cp)==r['seeds'][str(s)]['sha256']
                systems[filename]=load_encoder(torch.load(cp,weights_only=True,map_location='cpu'))
            shared=next(iter(systems.values()))
            for other in systems.values():
                for field in ('a','b'):
                    assert all(torch.equal(v,getattr(other,field).state_dict()[k]) for k,v in getattr(shared,field).state_dict().items())
            pred={name:np.empty(len(d['y']),'u1') for name in systems}
            with torch.inference_mode():
                for i in range(0,len(d['y']),128):
                    x=torch.as_tensor(d['X'][i:i+128],dtype=torch.float32)
                    v=shared.extract(x)
                    for name,mod in systems.items():pred[name][i:i+len(x)]=mod.read(v).argmax(1).numpy()
            for arm,r in lock['arms'].items():
                cp=DST/r['seeds'][str(s)]['path']
                assert replay.sha(cp)==r['seeds'][str(s)]['sha256']
                mod=systems[cp.name]
                np.testing.assert_array_equal(predict(mod,d['X'][:32]),pred[cp.name][:32])
                q=metrics(d['y'],pred[cp.name],d['weight'])
                ratio=TEACHER_PARAMS/n_params(mod);gap=refs['teacher']-q['natural']
                rows.append(dict(month=m,seed=s,arm=arm,group=r['group'],mode=r['mode'],step=r['step'],nparams=n_params(mod),
                                 macs=mac(mod),n=len(d['y']),natural=q['natural'],uniform=q['uniform'],accuracy=q['accuracy'],
                                 same_seed_teacher_gap=gap,diff_with_prefix3=q['natural']-refs['prefix3'],
                                 diff_with_primary_compact=q['natural']-refs['representative'],parameter_ratio=ratio,both_goals=ratio>=5 and gap<=2))
                if arm=='selected' and m=='202504':
                    test=d['X'][:128].astype('f4');base=baseline_model('prefix3',s)
                    timings={'selected':[],'prefix3':[]}
                    with torch.no_grad():
                        for j in range(288):
                            for tag,obj in ([('selected',mod),('prefix3',base)] if j%2 else [('prefix3',base),('selected',mod)]):
                                x=torch.from_numpy(test[j%128:j%128+1]);tic=time.perf_counter_ns()
                                obj(x).softmax(1)
                                if j>=32:timings[tag].append((time.perf_counter_ns()-tic)/1e6)
                    for name,val in timings.items():
                        bench.append(dict(seed=s,arm=name,p50_ms=np.median(val),p95_ms=np.quantile(val,.95),trials=len(val),
                                          weight_bundle_bytes=cp.stat().st_size if name=='selected' else None))
            np.savez_compressed(DST/f'{m}_s{s}_pred.npz',id=d['id'],**pred)
            print('dual confirm',m,s,flush=True)
    save_csv(DST/'scores.csv',rows);save_csv(DST/'cost.csv',bench)
    save_json(DST/'receipt.json',dict(utc=timestamp(),lock=replay.sha(DST/'lock.json'),scores=replay.sha(DST/'scores.csv'),cost=replay.sha(DST/'cost.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','confirm']);a=p.parse_args()
    setup();DST.mkdir(exist_ok=True)
    go() if a.stage=='train' else confirm()
