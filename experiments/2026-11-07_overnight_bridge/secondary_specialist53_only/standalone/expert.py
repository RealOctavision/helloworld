"""The expert's legacy imports are kept in a separate process from the 53-way model."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY))
import cache as e
def run(seed):
    e.rc.setup();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tag='nongoogle13'
    reg=e.rc.read(e.HIST/'protocol.json')
    expert_seed=reg['seeds'][tag][seed-501];assert expert_seed==seed-200
    bindings=e.rc.read(e.D/'cross_cohort/weight_lock.json')['files']
    locked={n:e.rc.sha(e.HIST/n) for n in ('protocol.json','replay_core.py',tag+'/prefix3_selected.json')}
    for n,d in locked.items():assert d==bindings[str((e.HIST/n).relative_to(e.ROOT))]
    f=HERE/f'features_{seed}.npz'
    with np.load(f) as z:ids=z['id'];ix=z['ix']
    assert e.rc.sha(f)==e.rc.read(HERE/f'features_{seed}.json')['features']
    with np.load(HERE/'inputs.npz') as z:
        np.testing.assert_array_equal(z['id'],ids)
        x=z['X'][ix]
    engine=e.rc.Student(tag,expert_seed,'prefix3')
    q=engine.prob(x)
    assert q.shape==(len(ix),13) and np.isfinite(q).all() and q.min()>=0
    np.testing.assert_allclose(q.sum(1),1,atol=4e-6)
    cp=HERE/f'expert_{seed}.npz'
    np.savez_compressed(cp,id=ids[ix],prob=q)
    parent=e.rc.read(STUDY/'gates.json')
    dst=HERE/f'expert_{seed}.json'; assert not dst.exists()
    dst.write_text(json.dumps(dict(seed=seed,expert_seed=expert_seed,features=e.rc.sha(f),file=e.rc.sha(cp),routed=len(ix),
         code_order=reg['cohorts'][tag]['codes'],best_head_and_weights=locked,router_gate_sha=e.rc.sha(STUDY/'gates.json')),indent=2)+'\n')
if __name__=='__main__':run(int(sys.argv[1]))
