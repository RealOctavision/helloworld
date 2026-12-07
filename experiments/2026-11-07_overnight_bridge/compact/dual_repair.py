"""Repair a shape assumption in fit-only normalization without modifying the locked teacher study."""
import sys
import torch
import dual
from shared import HERE,replay,save_json,setup
from selection import timestamp


def fit_norm(features):
    s=torch.zeros(features.shape[1],dtype=torch.float64)
    ss=torch.zeros_like(s)
    for chunk in features.split(1024):
        c=chunk.double()
        s+=c.sum(0)
        ss+=c.square().sum(0)
    mean=s/len(features)
    std=(ss/len(features)-mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)
    return mean.float(),std.float()


if __name__=='__main__':
    setup()
    entry=replay.read(dual.DST/'start.json')
    assert replay.sha(HERE/'dual.py')==entry['code_sha256']
    if not (dual.DST/'normalization_repair.json').exists():
        old=dual.normalize_from_training
        for dim in (902,2524):
            x=torch.arange(6*dim).reshape(6,dim).float()
            m,s=fit_norm(x)
            torch.testing.assert_close(m,x.mean(0))
            torch.testing.assert_close(s,x.std(0,correction=0))
            if dim==902:
                m0,s0=old(x)
                torch.testing.assert_close(m,m0,atol=0,rtol=0)
                torch.testing.assert_close(s,s0,atol=0,rtol=0)
        save_json(dual.DST/'normalization_repair.json',dict(utc=timestamp(),original=replay.sha(HERE/'dual.py'),
                  repair=replay.sha(HERE/'dual_repair.py'),cause='Shared residual helper allocated 902 columns, dual features have 2524. No classifier checkpoints, dual development scores or confirmation measurements existed at correction.',
                  change='Allocate the same float64 running sum and second moment using the known input column count. 902-path bit-identical synthetic smoke, 2524-path mean/std equal torch. All predetermined architecture, objective, data, and gates retained.'))
    else:
        assert replay.read(dual.DST/'normalization_repair.json')['repair']==replay.sha(HERE/'dual_repair.py')
    dual.normalize_from_training=fit_norm
    dual.go() if sys.argv[1]=='train' else dual.confirm()
