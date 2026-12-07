import json
import time
from datetime import datetime, timezone

import numpy as np
import torch

from core import HERE, ROOT, COHORT_KEY, ORIGINS, PUBLIC, canonical, digest, variants, query_months, write_json, write_npz
from temporal_models import cm, configure, prefix, strict

METHODS = ['linear','prefix3_ce','prefix3_kd']


def freeze():
    weights = HERE/'weights'
    sources = {}
    for _,seed,_,_,name in variants():
        for kind in METHODS:
            p = weights/f'{name}_{kind}.{"npz" if kind=="linear" else "pt"}'
            receipt = json.loads((weights/f'{name}_{kind}.json').read_text())
            sources[p.name] = digest(p)
            assert sources[p.name] == receipt['sha256']
    p = HERE/'freeze.json'
    if p.exists():
        assert json.loads(p.read_text())['checkpoints'] == sources
    else:
        write_json(p,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),checkpoints=sources,
            data_manifest_sha256=digest(HERE/'data/manifest.json'),model_count=len(sources),
            final_model_updates=1200,evaluation_selection_labels=0))


def load_prediction_sources(rep_state,jobs):
    heads = {}
    nets = {}
    for _,seed,_,_,name in jobs:
        with np.load(HERE/'weights'/f'{name}_linear.npz') as d:
            heads[name+'_linear'] = (d['coef'],d['bias'])
        for kind in METHODS[1:]:
            net = prefix(seed,rep_state)
            net.load_state_dict(torch.load(HERE/'weights'/f'{name}_{kind}.pt',map_location='cpu',weights_only=True))
            nets[f'{name}_{kind}'] = net.eval().requires_grad_(False)
    return heads,nets


@torch.inference_mode()
def monthly(rep,state,month,common):
    source = HERE/f'data/query_{month}.npz'
    mask_file = HERE/f'data/common_{month}_mask.npz'
    name = ('common_' if common else 'query_')+str(month)
    out = HERE/'predictions'/f'{name}.npz';out.parent.mkdir(exist_ok=True)
    receipt_path = out.with_suffix('.json')
    if receipt_path.exists():
        r = json.loads(receipt_path.read_text())
        assert digest(out)==r['sha256'] and r['freeze_sha256']==digest(HERE/'freeze.json')
        return
    if common:
        source = ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'/f'{COHORT_KEY}_{month}.npz'
    with np.load(source) as data:
        x,y,ids = data['X'],data['y'],data['id']
    if common:
        with np.load(mask_file) as d:
            assert str(d['source_sha'])==digest(source)
            np.testing.assert_array_equal(ids,d['id'])
            np.testing.assert_array_equal(y,d['y'])
        x = canonical(x)
    jobs = [v for v in variants() if month in query_months(v[0]) and (not common or v[0]==ORIGINS[-1])]
    heads,nets = load_prediction_sources(state,jobs)
    predictions = {key:np.empty(len(x),'u1') for key in list(heads)+list(nets)}
    t = time.perf_counter()
    for lo in range(0,len(x),256):
        segment = slice(lo,min(lo+256,len(x)))
        batch = torch.from_numpy(x[segment].astype('f4',copy=False))
        emb = rep(batch).numpy()
        for key,(coef,bias) in heads.items():
            predictions[key][segment] = (emb@coef.T+bias).argmax(axis=1)
        for key,net in nets.items():
            predictions[key][segment] = net(batch).argmax(1).numpy()
        if lo and lo%65536==0:
            print(name,'inferred',lo,'of',len(x),'in',round(time.perf_counter()-t,1),'s',flush=True)
    write_npz(out,id=ids,**predictions)
    write_json(receipt_path,dict(source=str(source.relative_to(ROOT)),source_sha256=digest(source),sha256=digest(out),
        freeze_sha256=digest(HERE/'freeze.json'),n=len(x),models=len(predictions),seconds=time.perf_counter()-t))
    print('Complete',name,'rows',len(x),'models',len(predictions),'seconds',round(time.perf_counter()-t,1),flush=True)


def main():
    configure();freeze()
    rep = strict.public_encoder()
    state = cm.lib.Teacher(20,PUBLIC).state_dict()
    months = sorted({m for origin in ORIGINS for m in query_months(origin)})
    for month in months:
        monthly(rep,state,month,False)
    for month in (202504,202505):
        monthly(rep,state,month,True)


if __name__=='__main__':
    main()
