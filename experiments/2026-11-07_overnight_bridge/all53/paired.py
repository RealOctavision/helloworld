"""Paired final-stage 53-way distillation with the actual saved parent and fusion teachers."""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = ROOT / 'side_experiments/2026-11-06_specificity53'
sys.path[:0] = [str(LEGACY / 'students'), str(LEGACY / 'teacher')]
import fit_students as original
import serve as fusion

NAMES = ('student447', 'student42', 'student36')
ARMS = ('ce', 'march', 'fusion')
SEEDS = (501, 502)
FRACTION = {'student447': .85, 'student42': .50, 'student36': .50}
core = original.core


def digest_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def receipt(name, record):
    path = HERE / name
    if path.exists() and core.read(path) != record:
        raise RuntimeError(f'Inconsistent locked receipt: {path}')
    if not path.exists():
        core.dump(path, record)


def freeze_design():
    files = [HERE / 'PROTOCOL.md', Path(__file__), Path(original.__file__),
             Path(fusion.__file__), LEGACY / 'teacher/FROZEN.json', LEGACY / 'students/selected.json',
             original.OLD / 'data_m/expanded_manifest.json',
             original.PREVIOUS / 'students/train_indices.npy', core.HERE / 'data/val_202503.npz']
    receipt('design_lock.json', {'files': {str(p.relative_to(ROOT)): core.sha(p) for p in files},
                                 'seeds': list(SEEDS), 'arms': list(ARMS), 'strength': FRACTION})
    return core.sha(HERE / 'design_lock.json')


def prepare_targets(seed, x, hist_index, march):
    output = HERE / f'targets_{seed}.npz'
    record = HERE / f'targets_{seed}.json'
    if record.exists():
        entry = core.read(record)
        assert entry['sha256'] == core.sha(output)
        with np.load(output) as z:
            return {k:torch.from_numpy(z[k]) for k in ('march','fusion')}
    predictor = fusion.make_pair_predictor(seed)
    chunks = {k:[] for k in ('march','fusion')}
    for start in range(0,len(x),1024):
        pair = predictor({'X':x[start:start+1024]})
        for key, q in zip(chunks,pair):
            assert q.shape==(min(1024,len(x)-start),53)
            np.testing.assert_allclose(q.sum(1),1,rtol=1e-4,atol=2e-6)
            assert np.isfinite(q).all() and q.min()>=0
            temp = np.sqrt(q.astype('f4').clip(1e-30))
            chunks[key].append(temp / temp.sum(1,keepdims=True))
    q = {k:np.concatenate(v) for k,v in chunks.items()}
    np.savez_compressed(output, **q)
    core.dump(record, {'sha256':core.sha(output),'history':len(hist_index),'march':len(march['y']),
                       'order_input_hash':digest_array(x),'seed':seed,
                       'changed_argmax_fraction':float(np.mean(q['march'].argmax(1)!=q['fusion'].argmax(1))),
                       'mean_total_variation_t2':float(abs(q['march']-q['fusion']).sum(1).mean()/2)})
    return {k:torch.from_numpy(v) for k,v in q.items()}


def get_inputs(seed, name, x, vals):
    run=core.read(original.PREVIOUS/f'march_refresh/students/march_{name}/fixed_endpoint.json')['runs'][str(seed)]
    assert core.sha(run['path'])==run['sha256']
    model=original.load_model(run['path']).eval()
    view=original.ph.MiddleViews(model,name=='student447')
    last=next(l for _,l in reversed(list(model.named_modules())) if isinstance(l,nn.Linear) and l.out_features==53)
    with torch.no_grad():
        base,features,_,codes=original.extract(view,x,last,name)
        valid={m:original.extract(view,d['X'],last,name) for m,d in vals.items()}
    view.close()
    mean=features.mean(0)
    std=features.std(0,unbiased=False).clamp_min(.0001)
    for f in [features,*[part[1] for part in valid.values()]]:
        f.sub_(mean).div_(std).clamp_(-8,8)
    return run, base, features, codes, valid, mean, std


def train_one(seed, name, x, y, batches, q, vals, design):
    report=HERE/f'{name}_{seed}.json'
    if report.exists():
        rec=core.read(report)
        assert rec['design']==design
        for saved in rec['arms'].values():
            assert core.sha(HERE/saved['file'])==saved['sha256']
        return
    start=time.monotonic()
    run,base,features,codes,valid,mean,std=get_inputs(seed,name,x,vals)
    torch.manual_seed(seed+59123)
    init=original.PatternReadout(name,features.shape[1])
    archived=core.read(LEGACY/'students/selected.json')['models'][name]['runs'][str(seed)]
    assert archived['base_sha256']==run['sha256'] and core.sha(archived['head_path'])==archived['head_sha256']
    ref=torch.load(archived['head_path'],weights_only=True,map_location='cpu')
    infos={}
    for arm in ARMS:
        net=copy.deepcopy(init)
        ema=copy.deepcopy(init).eval().requires_grad_(False)
        opt=torch.optim.AdamW(net.parameters(),weight_decay=.002)
        for step, idx in enumerate(batches,1):
            delta=net(features[idx],codes[idx])
            z=base[idx]+delta
            ce=F.cross_entropy(z,y[idx],label_smoothing=.01)
            loss=ce
            if arm!='ce':
                kd=F.kl_div((z/2).log_softmax(1),q[arm][idx],reduction='batchmean')
                loss=.65*ce+.35*4*kd
            loss=loss+.003*delta.square().mean()
            lr=.0015*(.15+.85*.5*(1+math.cos(math.pi*(step-1)/len(batches))))
            original.step_optimizer(net,ema,opt,loss,lr)
        saved=HERE/f'{name}_{seed}_{arm}.pt'
        torch.save(dict(model=ema.state_dict(),mean=mean,std=std),saved)
        met={}
        replica={}
        with torch.no_grad():
            for month,(b,f,_,c) in valid.items():
                def predict(head):
                    d=torch.cat([head(f[i:i+512],c[i:i+512]) for i in range(0,len(f),512)])
                    return (b+FRACTION[name]*d).argmax(1)
                p=predict(ema)
                met[str(month)]=original.score(vals[month],p)
                if arm=='march':
                    original_head=copy.deepcopy(ema)
                    original_head.load_state_dict(ref['model'])
                    refp=predict(original_head)
                    replica[str(month)]=dict(agreement=float(refp.eq(p).float().mean()),
                                              archived=original.score(vals[month],refp))
        infos[arm]=dict(file=saved.name,sha256=core.sha(saved),validation=met,old_replay=replica)
        print('trained',seed,name,arm,'wall',round(time.monotonic()-start),met,flush=True)
    core.dump(report,dict(design=design,seed=seed,name=name,base=run,batches=digest_array(batches.numpy()),
                          source_parameters=archived['base_parameters'],extra=archived['additional_parameters'],
                          arms=infos))


def train(seed, names):
    core.setup(1)
    design=freeze_design()
    x,y,hidx,march=original.dataset()
    q=prepare_targets(seed,x,hidx,march)
    batches=original.draw(seed,len(hidx),march)
    vals={m:core.load_data(f'val_{m}') for m in original.MONTHS}
    for name in names:
        train_one(seed,name,x,y,batches,q,vals,design)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--names',nargs='+',choices=NAMES,default=NAMES)
    args=p.parse_args(); train(args.seed,args.names)
