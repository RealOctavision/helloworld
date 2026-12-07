"""Fixed B purchases and class-balanced supervised/OOF fitting."""
import hashlib
import json
import math
import time
import warnings
from datetime import datetime,timezone

import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from settings import *
from temporal_models import configure, strict, cm, prefix
from student import state_sha


def linear(z,y):
    model = LogisticRegression(C=50.,solver='lbfgs',max_iter=1200,tol=1e-5,class_weight='balanced')
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(z,y)
    assert len(model.classes_)>2
    coef = np.zeros((20,z.shape[1]),'f4')
    bias = np.full(20,-1e4,'f4')
    coef[model.classes_] = model.coef_
    bias[model.classes_] = model.intercept_
    return coef,bias


def fit_teacher(z,y,ids,seed,name):
    p = PD/'weights'/f'{name}_linear.npz'
    receipt = p.with_suffix('.json')
    if receipt.exists():
        assert json.loads(receipt.read_text())['sha256']==digest(p)
        with np.load(p) as z:
            np.testing.assert_equal(z['id'],ids)
            return z['oof']
    oof = np.full((len(y),20),np.nan,'f4')
    folds = np.full(len(y),-1,'i1')
    support = []
    for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,y)):
        assert not len(np.intersect1d(ids[tr],ids[te]))
        c,b = linear(z[tr],y[tr])
        oof[te] = softmax(z[te]@c.T+b,axis=1)
        folds[te] = i
        support.append(np.bincount(y[tr],minlength=20).tolist())
    c,b = linear(z,y)
    np.testing.assert_allclose(oof.sum(1),1,atol=2e-6)
    assert np.all(folds>=0)
    write_npz(p,coef=c,bias=b,id=ids,fold=folds,oof=oof)
    write_json(receipt,dict(sha256=digest(p),fit_support=np.bincount(y,minlength=20).tolist(),fold_train_support=support))
    return oof


def fit_student(x,y,target,seed,name,state,kind):
    out = PD/'weights';p = out/f'{name}_{kind}.pt'
    receipt = p.with_suffix('.json')
    if receipt.exists():
        r = json.loads(receipt.read_text());assert r['sha256']==digest(p)
        return r
    started = time.perf_counter()
    net = prefix(seed,state).train()
    init = state_sha(net)
    opt = torch.optim.AdamW([{'params':net.encoder.parameters(),'lr':.0001},
                            {'params':net.readout.parameters(),'lr':.0005}],weight_decay=.0002)
    x = torch.from_numpy(x.astype('f4',copy=False))
    classes = np.unique(y)
    bank = [np.flatnonzero(y==i) for i in classes]
    # In the visible label space. Unseen classes are set to a score floor at inference.
    y = torch.from_numpy(np.searchsorted(classes,y))
    target = torch.from_numpy(target[:,classes])
    np.testing.assert_allclose(target.sum(1).numpy(),1,atol=2e-6)
    torch.manual_seed(20000+seed)
    sampler = np.random.default_rng([seed,30000,733])
    noise = torch.Generator().manual_seed(40000+seed)
    trajectory = hashlib.sha256()
    accum = 0.;losses=[]
    for step in range(1,1201):
        factor = step/60 if step<=60 else .25+.75*(1+math.cos(math.pi*(step-60)/1140))/2
        for group,lr in zip(opt.param_groups,(.0001,.0005)):
            group['lr']=lr*factor
        cl = sampler.integers(len(classes),size=96)
        idx = np.empty(96,'i8')
        for c,b in enumerate(bank):
            take = cl==c
            idx[take] = b[sampler.integers(len(b),size=take.sum())]
        trajectory.update(idx.tobytes())
        batch = x[idx]
        if step%2:
            jitter = torch.randint(-8,9,batch[:,2].shape,generator=noise)
            batch[:,2] = torch.where(batch[:,1]!=0,(batch[:,2]+jitter).clamp(1,1500),batch[:,2])
            trajectory.update(jitter.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        z = net(batch)[:,classes]
        ce = F.cross_entropy(z,y[idx],label_smoothing=.015)
        loss = .65*ce-.35*(target[idx]*F.log_softmax(z,dim=1)).sum(1).mean() if kind=='prefix3_kd' else ce
        loss.backward();opt.step()
        accum += loss.detach().item()
        if step%100==0:
            assert math.isfinite(accum);losses.append(accum/100);accum=0.
    tmp = p.with_suffix('.partial');torch.save(net.state_dict(),tmp);tmp.replace(p)
    r = dict(sha256=digest(p),seed=seed,method=kind,visible_classes=classes.tolist(),
        initialization=init,trajectory=trajectory.hexdigest(),fit_labels=len(y),loss_per100=losses,
        n_parameters=443528,updates=1200,seconds=time.perf_counter()-started)
    write_json(receipt,r);print('Fit',name,kind,round(r['seconds'],1),'s',flush=True)
    return r


def main():
    configure();rep=strict.public_encoder();(PD/'weights').mkdir(exist_ok=True)
    state=cm.lib.Teacher(20,PUBLIC).state_dict()
    manifest=json.loads((PD/'purchases.json').read_text())
    if (PD/'freeze.json').exists():
        completed=json.loads((PD/'freeze.json').read_text())
        assert completed['purchases_sha256']==digest(PD/'purchases.json') and completed['protocol_sha256']==LOCK
        for f,h in completed['checkpoints'].items():assert digest(PD/'weights'/f)==h
        print('Verified frozen paid models');return
    hashes={}
    for seed in SEEDS:
        for policy in POLICIES:
            p=PD/f'paid_{seed}_{policy}.npz'
            assert manifest['files'][p.name]==digest(p)
            with np.load(p) as d:
                x,y,ids=d['X'],d['y'],d['id']
            emb = strict.features(rep,x).numpy()
            for budget in BUDGETS:
                ix=np.flatnonzero(y[:budget]>=0)
                name=f'{seed}_{policy}_{budget}'
                labels=y[ix];seen=ids[ix]
                t=fit_teacher(emb[ix],labels,seen,seed,name)
                rec=[fit_student(x[ix],labels,t,seed,name,state,k) for k in ('prefix3_ce','prefix3_kd')]
                assert rec[0]['trajectory']==rec[1]['trajectory'] and rec[0]['initialization']==rec[1]['initialization']
                for k,ext in [('linear','npz'),('prefix3_ce','pt'),('prefix3_kd','pt')]:
                    q=PD/'weights'/f'{name}_{k}.{ext}'
                    hashes[q.name]=digest(q)
    write_json(PD/'freeze.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=LOCK,purchases_sha256=digest(PD/'purchases.json'),checkpoints=hashes))


if __name__=='__main__':
    main()
