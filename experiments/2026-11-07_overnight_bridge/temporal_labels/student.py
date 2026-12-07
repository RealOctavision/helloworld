import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from core import HERE, PUBLIC, PUBLIC_SHA, digest, variants, write_json
from temporal_models import cm, configure, prefix


def state_sha(module):
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(seed,name,kind,x,y,targets,state,sources):
    out = HERE/'weights'
    checkpoint = out/f'{name}_{kind}.pt'
    receipt = out/f'{name}_{kind}.json'
    if receipt.exists():
        rec = json.loads(receipt.read_text())
        assert digest(checkpoint)==rec['sha256'] and rec['sources']==sources
        return rec
    m = prefix(seed,state).train()
    initial = state_sha(m)
    groups = [{'params':m.encoder.parameters(),'lr':.0001},{'params':m.readout.parameters(),'lr':.0005}]
    opt = torch.optim.AdamW(groups,weight_decay=.0002)
    torch.manual_seed(20000+seed)
    draws = torch.Generator().manual_seed(30000+seed)
    noise = torch.Generator().manual_seed(40000+seed)
    trajectory = hashlib.sha256()
    means = []
    start = time.perf_counter()
    loss_sum = 0.
    for step in range(1,1201):
        factor = step/60 if step<=60 else .25+.75*(1+math.cos(math.pi*(step-60)/1140))/2
        for group,lr in zip(opt.param_groups,(.0001,.0005)):
            group['lr'] = lr*factor
        idx = torch.randint(len(y),(96,),generator=draws)
        batch = x[idx]
        trajectory.update(idx.numpy().tobytes())
        if step%2:
            jitter = torch.randint(-8,9,batch[:,2].shape,generator=noise)
            batch[:,2] = torch.where(batch[:,1]!=0,(batch[:,2]+jitter).clamp(1,1500),batch[:,2])
            trajectory.update(jitter.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        z = m(batch)
        loss = F.cross_entropy(z,y[idx],label_smoothing=.015)
        if kind=='prefix3_kd':
            soft = -(targets[idx]*F.log_softmax(z,dim=1)).sum(dim=1).mean()
            loss = .65*loss+.35*soft
        loss.backward()
        opt.step()
        loss_sum += loss.detach().item()
        if step%100==0:
            assert math.isfinite(loss_sum)
            means.append(loss_sum/100)
            loss_sum = 0.
    seconds = time.perf_counter()-start
    final = state_sha(m)
    assert initial != final
    temp = checkpoint.with_suffix('.partial')
    torch.save(m.state_dict(),temp);temp.replace(checkpoint)
    info = dict(sha256=digest(checkpoint), name=name, model=kind, seed=seed, num_params=443528, updates=1200,
        minibatch=96, unique_fit_labels=len(y), selection_labels=0, public_sha256=PUBLIC_SHA,
        sources=sources, input_trajectory_sha256=trajectory.hexdigest(), initial_state_sha256=initial,
        final_state_sha256=final, loss_every_100=means, seconds=seconds)
    write_json(receipt,info)
    print('Fit',name,kind,round(seconds,2),'s',flush=True)
    return info


def main():
    configure()
    state = cm.lib.Teacher(20,PUBLIC).state_dict()
    manifest = json.loads((HERE/'data/manifest.json').read_text())
    for origin,seed,arm,budget,name in variants():
        data = HERE/'data'/f'{name}.npz'
        teacher = HERE/'weights'/f'{name}_linear.npz'
        assert digest(data)==manifest['files'][data.name]
        sha = json.loads((HERE/'weights'/f'{name}_linear.json').read_text())['sha256']
        assert digest(teacher)==sha
        with np.load(data) as d,np.load(teacher) as t:
            np.testing.assert_equal(d['id'],t['id'])
            x = torch.from_numpy(d['X'].astype('f4'))
            y = torch.from_numpy(d['y'].astype('i8'))
            targets = torch.from_numpy(t['oof'])
        receipts = [train(seed,name,kind,x,y,targets,state,dict(split=digest(data),linear=sha))
            for kind in ['prefix3_ce','prefix3_kd']]
        for k in ['input_trajectory_sha256','initial_state_sha256']:
            assert receipts[0][k]==receipts[1][k]
    print('All 48 students frozen',flush=True)


if __name__=='__main__':
    main()
