"""Verify actual parameter movements and paired CE/KD directions for all temporal students."""
import json
from collections import defaultdict

import numpy as np
import torch
from core import HERE, PUBLIC, SEEDS, digest, variants, write_csv, write_json
from temporal_models import cm,configure,prefix


def layer(name):
    if name.startswith('encoder.cnn_ppi.'):
        return 'encoder_block_'+name.split('.')[2]
    if name.startswith('encoder.'):return 'encoder_input_or_other'
    return 'readout_'+name.split('.')[1]


def main():
    configure()
    W=HERE/'weights'
    manifest=json.loads((HERE/'freeze.json').read_text())['checkpoints']
    state=cm.lib.Teacher(20,PUBLIC).state_dict()
    inits={s:prefix(s,state) for s in SEEDS}
    details=[];paired=[];bn_count=0
    for o,s,a,b,n in variants():
        net=inits[s];init=net.state_dict()
        pars=dict(net.named_parameters());assert sum(v.numel() for v in pars.values())==443528
        updates={}
        for method in ['prefix3_ce','prefix3_kd']:
            p=W/f'{n}_{method}.pt'
            assert digest(p)==manifest[p.name]
            changed=torch.load(p,map_location='cpu',weights_only=True)
            for key in init:
                if key.endswith(('running_mean','running_var','num_batches_tracked')):
                    assert torch.equal(changed[key],init[key])
                    bn_count+=1
            delta={}
            for key,val in pars.items():
                base=init[key].to(torch.float64)
                change=changed[key].to(torch.float64)-base
                assert torch.isfinite(change).all()
                delta[key]=change
                dn=torch.linalg.vector_norm(change).item();nn=torch.linalg.vector_norm(base).item()
                details.append(dict(origin=o,seed=s,arm=a,budget=b,method=method,parameter=key,stage=layer(key),
                    count=val.numel(),changed_count=int(torch.count_nonzero(change)),delta_l2=dn,initial_l2=nn,
                    relative_l2=dn/nn if nn else '',max_abs=change.abs().max().item()))
            updates[method]=delta
        for stage in dict.fromkeys(layer(k) for k in pars):
            keys=[k for k in pars if layer(k)==stage]
            u=torch.cat([updates['prefix3_ce'][k].flatten() for k in keys])
            v=torch.cat([updates['prefix3_kd'][k].flatten() for k in keys])
            paired.append(dict(origin=o,seed=s,arm=a,budget=b,stage=stage,count=len(u),
                ce_delta_l2=u.norm().item(),kd_delta_l2=v.norm().item(),ce_kd_distance=(u-v).norm().item(),
                ce_kd_update_cosine=float(torch.dot(u,v)/(u.norm()*v.norm())) if u.norm()*v.norm()>0 else ''))
    write_csv(HERE/'weight_movements.csv',details);write_csv(HERE/'weight_pair_movements.csv',paired)
    group=defaultdict(list)
    for r in details:group[(r['origin'],r['seed'],r['arm'],r['budget'],r['method'])].append(r)
    unchanged=sorted(set(r['parameter'] for r in details if not r['changed_count']))
    byname=[]
    for k,rows in group.items():
        byname.append(sum(r['changed_count'] for r in rows))
    write_json(HERE/'weight_audit.json',dict(sha256_public=digest(PUBLIC),models_checked=len(group),parameters_each=443528,
        changed_value_count_min=int(min(byname)),changed_value_count_max=int(max(byname)),any_constant_whole_parameter_tensors=unchanged,
        equal_bn_buffer_comparisons=bn_count,n_parameter_movements=len(details),n_stage_comparisons=len(paired),
        note='A parameter change includes optimizer and AdamW decay. Distance/cosine describe training, and do not establish which weights caused higher F1.',
        files={n:digest(HERE/n) for n in ['weight_movements.csv','weight_pair_movements.csv']}))


if __name__=='__main__':main()
