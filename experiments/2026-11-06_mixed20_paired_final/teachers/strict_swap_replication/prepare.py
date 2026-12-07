"""Freeze the unchanged budget and target rules; fit five exact-budget teacher heads."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from fit import ARMS, HERE, INPUTS, ROOT, raw_hash, sha, write_json

CAMPAIGN = HERE.parents[1]
FACTORIAL = CAMPAIGN / 'factorial_replication'
NEW = CAMPAIGN / 'factorized_control/new_seed_replication'
SEEDS = tuple(range(206, 211))
sys.path.insert(0, str(HERE.parent))
import strict4k as strict


def design():
    path = HERE/'protocol.json'
    if path.exists():
        raise FileExistsError(path)
    original = json.loads((FACTORIAL/'protocol.json').read_text())
    assert original['seeds'] == list(SEEDS)
    assert sha(HERE/'model.py') == original['code_sha256']['model.py']
    for path_ in (HERE/'fit.py', FACTORIAL/'fit.py'):
        loop = path_.read_text().split('def train(seed, arm):')[1].split('if __name__')[0]
        if path_.parent == HERE:
            local_loop = loop
        else:
            assert local_loop == loop
    teacher = json.loads((HERE.parent/'strict/protocol.json').read_text())
    assert sha(HERE.parent/'strict4k.py') == json.loads((HERE.parent/'strict/fit.json').read_text())['script_sha256']
    assert all(sha(INPUTS/name) == expected for name,expected in original['inputs'].items())
    inputs = {k:original[k] for k in ('batch_size','epochs','warmup','updates','optimizer','kd','initialization','order','selection','model','parameters','inputs','input_source')}
    write_json(path,dict(**inputs, utc=datetime.now(timezone.utc).isoformat(), seeds=SEEDS, arms=ARMS,
        teacher=teacher, strict_implementation_sha256=sha(HERE.parent/'strict4k.py'),
        new_set_sha256=sha(NEW/'lock.json'),original_factorial_sha256=sha(FACTORIAL/'protocol.json'),
        code_sha256={key:sha(HERE/key) for key in ('prepare.py','fit.py','model.py','PROTOCOL.md')}))
    print('FROZEN',sha(path),flush=True)


@torch.inference_mode()
def targets():
    p = json.loads((HERE/'protocol.json').read_text())
    assert all(sha(HERE/key)==h for key,h in p['code_sha256'].items())
    assert sha(HERE.parent/'strict4k.py')==p['strict_implementation_sha256']
    assert sha(NEW/'lock.json')==p['new_set_sha256']
    if (HERE/'target_lock.json').exists():
        raise FileExistsError('Existing frozen targets')
    encoder = strict.public_encoder()
    valfile=INPUTS/'google_included20_validation.npz'
    assert sha(valfile)==p['inputs'][valfile.name]
    vi,vx,vy=strict.read_rows(valfile)
    vz=strict.features(encoder,vx)
    records={}
    for s in SEEDS:
        source=INPUTS/f'google_included20_s{s}.npz'
        assert sha(source)==p['inputs'][source.name]
        ids,x,y=strict.read_rows(source)
        orig=NEW/'inputs'/f's{s}.npz'
        assert sha(orig)==p['input_source'][str(s)]['source']
        oi,ox,oy=strict.read_rows(orig)
        assert all(np.array_equal(a,b) for a,b in ((oi,ids),(ox,x),(oy,y)))
        assert len(np.unique(ids))==4000 and np.array_equal(np.bincount(y),np.repeat(200,20))
        assert np.intersect1d(ids,vi).size==0 and len(np.unique(x.reshape(4000,-1),axis=0))==4000
        z=strict.features(encoder,x)
        coef,bias=strict.fit_linear(z.numpy(),y)
        teacher=strict.StrictTeacher(z.numpy(),y,coef,bias,ids)
        weight=HERE/'weights'/f's{s}.npz'
        strict.save_npz(weight,id=ids,y=y,support=z.numpy(),coef=coef,bias=bias)
        in_prob=np.concatenate([teacher.predict(v) for v in z.split(256)])
        nne=np.concatenate([teacher.neighbor_prediction(z[i:i+256],ids[i:i+256]) for i in range(0,4000,256)])
        oof=np.zeros_like(nne); folds=np.full(4000,-1,dtype='i1')
        for f,(tr,he) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s).split(ids,y)):
            cf,bf=strict.fit_linear(z[tr].numpy(),y[tr]); oof[he]=strict.linear_prediction(z[he],cf,bf); folds[he]=f
        assert np.array_equal(np.bincount(folds),np.repeat(800,5))
        loo_prob=(0.75*nne+0.25*oof).astype('f4')
        hashes={}
        for arm,prob in zip(ARMS,(loo_prob,in_prob)):
            assert prob.shape==(4000,20) and np.isfinite(prob).all() and np.all(prob>0) and np.allclose(prob.sum(1),1,atol=2e-6)
            dst=HERE/'targets'/f'{arm}_s{s}.npz'
            strict.save_npz(dst,id=ids,y=y,probs=prob,**({'linear_fold':folds} if arm=='B_strictKD' else {}))
            hashes[arm]=dict(file_sha256=sha(dst),probs_sha256=raw_hash(prob),
                true_mass_pct=100*float(prob[np.arange(4000),y].mean()),entropy_nats=float(-(prob*np.log(prob)).sum(1).mean()))
        valprob=np.concatenate([teacher.predict(v) for v in vz.split(256)])
        records[str(s)]=dict(weights_sha256=sha(weight),train_ids_sha256=raw_hash(ids),validation_ids_sha256=raw_hash(vi),
                validation_macro_f1=strict.metrics(vy,valprob.argmax(1),20)['macro_f1'],targets=hashes)
        print('READY',s,flush=True)
    write_json(HERE/'target_lock.json',dict(models=records,encoder=encoder.metadata,protocol_sha256=sha(HERE/'protocol.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('design','targets'))
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    with threadpool_limits(limits=1):
        (design if args.stage=='design' else targets)()
