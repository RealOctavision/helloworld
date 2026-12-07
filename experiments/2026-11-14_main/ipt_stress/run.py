"""Frozen CNN timing-input sensitivity; no training or checkpoint selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BUNDLE = HERE/'bundle'
sys.path.insert(0,str(BUNDLE))
from cnn_comparison import Classifier, digest, dump, metrics, predict, state_digest


def perturb(x, condition):
    """Perturb stored millisecond gaps, not packet timestamps or a live network."""
    out = x.copy()
    eligible = x[:,1]!=0
    eligible[:,0] = False
    ipt = x[:,0].astype(np.float64)
    if condition['kind']=='scale':
        proposed = ipt*condition['factor']
    elif condition['kind']=='jitter':
        # Reuse each repeat's standard-normal draws across strengths and models.
        noise = np.random.default_rng(condition['noise_seed']).standard_normal(ipt.shape)
        proposed = ipt + condition['sigma_ms']*noise
    else:
        assert condition['kind']=='clean'
        proposed = ipt.copy()
    changed = np.clip(np.rint(proposed),0,65000).astype(np.int32)
    out[:,0] = np.where(eligible,changed,0)
    assert np.array_equal(out[:,1:],x[:,1:])
    assert (out[:,0,0]==0).all() and (out[:,0][x[:,1]==0]==0).all()
    assert np.isfinite(out).all() and (out[:,0]>=0).all() and (out[:,0]<=65000).all()
    audit = dict(eligible_gaps=int(eligible.sum()),
                 changed_gap_fraction=float((out[:,0][eligible]!=ipt[eligible]).mean()),
                 negative_proposal_fraction=float((proposed[eligible]<0).mean()),
                 above_65000_proposal_fraction=float((proposed[eligible]>65000).mean()),
                 mean_realized_change_ms=float((out[:,0][eligible]-ipt[eligible]).mean()),
                 mean_absolute_change_ms=float(np.abs(out[:,0][eligible]-ipt[eligible]).mean()),
                 input_sha256=hashlib.sha256(out.tobytes()).hexdigest())
    return out,audit


def checks():
    x=np.zeros((2,3,30),dtype=np.int32)
    x[0,:,:5]=[[0,1,2,100,64000],[1,-1,1,1,-1],[1200,90,20,900,1200]]
    x[1,:,0]=[0,1,1200]
    clean,_=perturb(x,{'kind':'clean'})
    assert np.array_equal(clean,x)
    scaled,_=perturb(x,{'kind':'scale','factor':2})
    assert scaled[0,0,:5].tolist()==[0,2,4,200,65000]
    half,_=perturb(x,{'kind':'scale','factor':.5})
    assert half[0,0,:5].tolist()==[0,0,1,50,32000]
    condition={'kind':'jitter','sigma_ms':10,'noise_seed':801}
    first,audit=perturb(x,condition);second,_=perturb(x,condition)
    assert np.array_equal(first,second) and audit['changed_gap_fraction']>0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda','mps'],default='mps')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--output',type=Path,default=HERE/'results')
    args=parser.parse_args()
    protocol=json.loads((BUNDLE/'protocol.json').read_text())
    for name,expected in protocol['artifacts'].items():
        assert digest(BUNDLE/name)==expected, name
    assert digest(Path(__file__))==protocol['runner_sha256']
    assert importlib.metadata.version('cesnet-models')=='0.4.1'
    if args.device=='cpu': assert args.preflight_only, 'Full run uses an explicit GPU device'
    if args.device=='cuda': assert torch.cuda.is_available()
    if args.device=='mps': assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    checks()
    args.output.mkdir(parents=True,exist_ok=False)
    environment=dict(python=platform.python_version(),torch=str(torch.__version__),
                     cuda=torch.version.cuda,numpy=np.__version__,
                     cesnet_models=importlib.metadata.version('cesnet-models'),
                     device=torch.cuda.get_device_name() if args.device=='cuda' else args.device.upper(),
                     runner_sha256=digest(Path(__file__)),protocol_sha256=digest(BUNDLE/'protocol.json'))
    dump(args.output/'environment.json',environment)
    with np.load(BUNDLE/'validation.npz') as z:data=dict(z)
    assert np.bincount(data['y'],minlength=20).tolist()==[200]*20
    n=128 if args.preflight_only else len(data['y'])
    x,y,ids=data['X'][:n],data['y'][:n],data['id'][:n]
    assert (x[:,0,0]==0).all()
    records,predictions,run_names=[],[],[]
    before_states,baseline_logits,models={},{},{}
    baseline_checks={}
    for seed in protocol['model_seeds']:
        for arm in protocol['arms']:
            name=f'{arm}_s{seed}'
            model=Classifier(BUNDLE/'public_checkpoint.pth',seed,arm)
            checkpoint=torch.load(BUNDLE/f'{name}.pt',map_location='cpu',weights_only=True)
            assert checkpoint['meta']['seed']==seed and checkpoint['meta']['arm']==arm
            model.load_state_dict(checkpoint['model'],strict=True)
            model.to(args.device).eval().requires_grad_(False)
            assert not any(m.training for m in model.modules())
            before_states[name]=state_digest(model)
            logits=predict(model,torch.tensor(x,dtype=torch.float32,device=args.device))
            with np.load(BUNDLE/f'{name}_reference.npz') as z:
                assert np.array_equal(z['id'][:n],ids) and np.array_equal(z['y'][:n],y)
                old=z['logits'][:n]
            assert np.array_equal(logits.argmax(1).numpy(),old.argmax(1)), 'Baseline predictions drifted'
            difference=float(np.abs(logits.numpy()-old).max())
            assert np.allclose(logits.numpy(),old,rtol=1e-4,atol=1e-4),difference
            baseline_checks[name]=dict(reference_predictions_match=True,max_logit_difference=difference)
            baseline_logits[name]=logits
            models[name]=model
    conditions=protocol['conditions']
    if args.preflight_only:
        conditions=[c for c in conditions if c['name'] in ['clean','scale_2','jitter_10ms_r801']]
    start=time.perf_counter()
    audits=[]
    for condition in conditions:
        if time.perf_counter()-start>1200:raise TimeoutError('20-minute inference limit reached')
        changed,audit=perturb(x,condition)
        audits.append(dict(condition=condition['name'],**audit))
        tensor=torch.tensor(changed,dtype=torch.float32,device=args.device)
        for seed in protocol['model_seeds']:
            for arm in protocol['arms']:
                name=f'{arm}_s{seed}'
                logits=baseline_logits[name] if condition['kind']=='clean' else predict(models[name],tensor)
                baseline=baseline_logits[name]
                if arm=='no_ipt':
                    assert torch.equal(logits,baseline), 'No-IPT logits changed'
                score=metrics(y,logits)
                record=dict(condition=condition['name'],group=condition['group'],
                            model_seed=seed,arm=arm,noise_seed=condition.get('noise_seed'),
                            checkpoint_sha256=protocol['artifacts'][f'{name}.pt'],
                            changed_prediction_fraction=float((logits.argmax(1)!=baseline.argmax(1)).float().mean()),
                            max_logit_change=float((logits-baseline).abs().max()),metrics=score)
                records.append(record)
                predictions.append(logits.argmax(1).numpy().astype('u1'))
                run_names.append(condition['name']+'__'+name)
        print(json.dumps(dict(condition=condition['name'],completed_evaluations=len(records),
                              total_evaluations=len(conditions)*4,seconds=time.perf_counter()-start)),flush=True)
        dump(args.output/'status.json',dict(state='evaluating',condition=condition['name'],completed_evaluations=len(records)))
    assert all(state_digest(models[name])==before_states[name] for name in models), 'Model state changed'
    assert all(not any(m.training for m in model.modules()) for model in models.values())
    np.savez_compressed(args.output/'predictions.npz',id=ids,y=y,run_names=np.array(run_names),pred=np.stack(predictions))
    np.savez_compressed(args.output/'baseline_logits.npz',names=np.array(list(baseline_logits)),
                        logits=np.stack([v.numpy() for v in baseline_logits.values()]))
    dump(args.output/'results.json',dict(status='preflight_complete' if args.preflight_only else 'complete',
         evaluation='fixed balanced validation; synthetic IPT-only sensitivity; no final test',
         test_scored=False,model_state_unchanged=True,baseline_checks=baseline_checks,
         noise_repeats=3,elapsed_seconds=time.perf_counter()-start,records=records,perturbation_audits=audits))
    dump(args.output/'status.json',dict(state='complete',completed_evaluations=len(records),test_scored=False))
    print(json.dumps(dict(state='complete',evaluations=len(records),seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':main()
