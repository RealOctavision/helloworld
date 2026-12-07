"""Fresh paired no-IPT CNN fits, with/without first30 non-temporal statistics."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'sources'))
from cnn_comparison import Classifier,digest,dump,metrics,state_digest
from prefix_stats import prefix_statistics
KEEP=[0,1,3,4]+list(range(5,21))


class PairedClassifier(Classifier):
    def __init__(self,checkpoint,seed,variant):
        super().__init__(checkpoint,seed,'no_ipt')
        self.variant=variant
        if variant=='fusion20':
            self.stats_head=nn.Linear(20,20,bias=False)
            nn.init.zeros_(self.stats_head.weight)
        else:assert variant=='baseline'
        assert sum(p.numel() for p in self.parameters())==(695993 if variant=='fusion20' else 695593)

    def forward(self,x,statistics):
        logits=super().forward(x)
        if self.variant=='fusion20':logits=logits+self.stats_head(statistics)
        return logits


def shared_digest(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        if name.startswith('stats_head.'):continue
        h.update(name.encode());h.update(str((tensor.dtype,tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def statistics20(x):
    return prefix_statistics(x)[:,KEEP]


def normalized_inputs(train,val):
    raw=statistics20(train['X']).astype(np.float64)
    mean=raw.mean(0);std=raw.std(0);std[std<1e-8]=1
    tx=((raw-mean)/std).astype('float32')
    vx=((statistics20(val['X']).astype(np.float64)-mean)/std).astype('float32')
    assert np.isfinite(tx).all() and np.isfinite(vx).all()
    return tx,vx,dict(mean=mean.tolist(),std=std.tolist(),
                      fit_scope='this seed training subset only, ddof=0; std<1e-8 replaced by 1')


def predict(model,x,s):
    model.eval()
    with torch.inference_mode():
        logits=torch.cat([model(x[i:i+512],s[i:i+512]).cpu() for i in range(0,len(x),512)])
    assert torch.isfinite(logits).all()
    return logits


def preflight(bundle,device,protocol):
    with np.load(bundle/'train_s701.npz') as z:train=dict(z)
    with np.load(bundle/'validation.npz') as z:val=dict(z)
    ts,vs,scaling=normalized_inputs(train,val)
    probe=val['X'][:128];changed=probe.copy();changed[:,0]=np.where(changed[:,1]!=0,65000,0)
    assert np.array_equal(statistics20(probe),statistics20(changed))
    x=torch.tensor(probe,dtype=torch.float32,device=device)
    cx=torch.tensor(changed,dtype=torch.float32,device=device)
    s=torch.tensor(vs[:128],device=device);y=torch.tensor(val['y'][:128],dtype=torch.long,device=device)
    a=PairedClassifier(bundle/'public_checkpoint.pth',701,'baseline').to(device).eval()
    b=PairedClassifier(bundle/'public_checkpoint.pth',701,'fusion20').to(device).eval()
    assert shared_digest(a)==shared_digest(b)==protocol['original_initial_hashes']['701']
    with torch.inference_mode():
        assert torch.equal(a(x,s),b(x,s)), 'Initial functions do not match'
        assert torch.equal(b(x,s),b(cx,s)), 'Timing input leaked'
    b.train();loss=F.cross_entropy(b(x,s),y);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in b.parameters() if p.grad is not None)
    assert b.stats_head.weight.grad.abs().sum()>0, 'Statistics branch disconnected'
    return dict(initial_shared_weights_equal=True,initial_logits_equal=True,
        same_initial_weights_as_original_cnn=True,time_invariance=True,stats_gradient_nonzero=True,
        parameters_baseline=695593,parameters_fusion20=695993,added_parameters=400)


def fit(bundle,out,protocol,seed,variant,device,deadline):
    folder=out/f'{variant}_s{seed}';folder.mkdir(exist_ok=False)
    with np.load(bundle/f'train_s{seed}.npz') as z:train=dict(z)
    with np.load(bundle/'validation.npz') as z:val=dict(z)
    assert np.bincount(train['y'],minlength=20).tolist()==[2000]*20
    assert not np.intersect1d(train['id'],val['id']).size
    ts,vs,scaling=normalized_inputs(train,val)
    model=PairedClassifier(bundle/'public_checkpoint.pth',seed,variant).to(device)
    common=shared_digest(model);assert common==protocol['original_initial_hashes'][str(seed)]
    meta=dict(seed=seed,variant=variant,parameters=sum(p.numel() for p in model.parameters()),
        initial_state_sha256=state_digest(model),initial_shared_state_sha256=common,
        train_artifact_sha256=digest(bundle/f'train_s{seed}.npz'),validation_artifact_sha256=digest(bundle/'validation.npz'),
        standardized_train_stats_sha256=hashlib.sha256(ts.tobytes()).hexdigest(),
        standardized_validation_stats_sha256=hashlib.sha256(vs.tobytes()).hexdigest(),
        scaling=scaling,protocol_sha256=digest(HERE/'protocol.json'))
    dump(folder/'start.json',meta)
    bn={n:b.detach().cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    x=torch.tensor(train['X'],dtype=torch.float32,device=device)
    y=torch.tensor(train['y'],dtype=torch.long,device=device)
    vx=torch.tensor(val['X'],dtype=torch.float32,device=device)
    ts=torch.tensor(ts,device=device);vs=torch.tensor(vs,device=device)
    steps=math.ceil(len(y)/protocol['batch_size']);epochs=protocol['epochs']
    optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['lr'],weight_decay=protocol['weight_decay'])
    warm,total=steps*protocol['warmup_epochs'],steps*epochs
    def factor(step):
        if step<warm:return (step+1)/warm
        return .5*(1+math.cos(math.pi*min(step-warm,total-warm)/(total-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    torch.manual_seed(seed+30000)
    if device=='cuda':torch.cuda.manual_seed_all(seed+30000)
    if device=='mps':torch.mps.manual_seed(seed+30000)
    history=[];best_key=None;order=hashlib.sha256();start=time.perf_counter();updates=0
    for epoch in range(epochs):
        model.train()
        perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch))
        order.update(perm.numpy().tobytes());loss_sum=torch.zeros((),device=device)
        for ii in perm.to(device).split(protocol['batch_size']):
            if time.monotonic()>deadline:raise TimeoutError('Explicit training deadline reached')
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x[ii],ts[ii]),y[ii]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();scheduler.step();updates+=1;loss_sum+=loss.detach()*len(ii)
        validation=metrics(val['y'],predict(model,vx,vs))
        record=dict(epoch=epoch+1,updates=updates,train_loss=float(loss_sum)/len(y),
            validation_macro_f1=validation['macro_f1'],validation_ce=validation['ce'],seconds=time.perf_counter()-start)
        history.append(record);key=(validation['macro_f1'],-validation['ce'],-epoch)
        if best_key is None or key>best_key:
            best_key=key
            torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},epoch=epoch+1,
                            updates=updates,meta=meta),folder/'best.pt')
        dump(folder/'history.json',history)
        dump(out/'status.json',dict(state='training',seed=seed,variant=variant,**record))
        if epoch==0 or (epoch+1)%5==0:print(json.dumps(dict(seed=seed,variant=variant,**record)),flush=True)
    assert updates==15650
    assert all(torch.equal(bn[n],b.cpu()) for n,b in model.named_buffers() if n in bn)
    payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model']);logits=predict(model,vx,vs).numpy()
    altered=val['X'][:128].copy();altered[:,0]=np.where(altered[:,1]!=0,65000,0)
    assert np.array_equal(statistics20(altered),statistics20(val['X'][:128]))
    changed=torch.tensor(altered,dtype=torch.float32,device=device)
    assert torch.equal(predict(model,changed,vs[:128]),predict(model,vx[:128],vs[:128]))
    np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],logits=logits)
    result=dict(**meta,completed_updates=updates,selected_epoch=payload['epoch'],
        elapsed_seconds=time.perf_counter()-start,bn_statistics_unchanged=True,time_invariance=True,
        batch_order_sha256=order.hexdigest(),best_sha256=digest(folder/'best.pt'),validation=metrics(val['y'],logits))
    dump(folder/'metrics.json',result)
    print(json.dumps(dict(completed=f'{variant}_s{seed}',macro_f1=result['validation']['macro_f1'])),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,default=HERE.parent/'cnn_bundle')
    parser.add_argument('--output',type=Path,default=HERE/'results')
    parser.add_argument('--device',choices=['cpu','cuda','mps'],default='cuda')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--max-seconds',type=int,default=7200)
    args=parser.parse_args();protocol=json.loads((HERE/'protocol.json').read_text())
    assert digest(Path(__file__))==protocol['code_hashes']['run.py']
    for name,sha in protocol['code_hashes'].items():assert digest(HERE/name)==sha,name
    for name,sha in protocol['data_artifacts'].items():assert digest(args.bundle/name)==sha,name
    assert importlib.metadata.version('cesnet-models')=='0.4.1'
    if args.device=='cpu':assert args.preflight_only
    if args.device=='cuda':assert torch.cuda.is_available()
    if args.device=='mps':assert torch.backends.mps.is_available()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    args.output.mkdir(parents=True,exist_ok=False)
    env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
             cesnet_models=importlib.metadata.version('cesnet-models'),device=torch.cuda.get_device_name() if args.device=='cuda' else args.device.upper(),
             protocol_sha256=digest(HERE/'protocol.json'))
    dump(args.output/'environment.json',env)
    check=preflight(args.bundle,args.device,protocol);dump(args.output/'preflight.json',check)
    print(json.dumps(dict(preflight=check,environment=env)),flush=True)
    if args.preflight_only:return
    deadline=time.monotonic()+args.max_seconds
    for seed in protocol['seeds']:
        for variant in protocol['variants']:
            fit(args.bundle,args.output,protocol,seed,variant,args.device,deadline)
    results=[json.loads(p.read_text()) for p in sorted(args.output.glob('*/metrics.json'))]
    assert len(results)==4
    for seed in protocol['seeds']:
        a,b=[r for r in results if r['seed']==seed]
        for key in ['initial_shared_state_sha256','train_artifact_sha256','validation_artifact_sha256',
                    'standardized_train_stats_sha256','standardized_validation_stats_sha256','batch_order_sha256','completed_updates']:
            assert a[key]==b[key],key
    dump(args.output/'results.json',dict(status='complete',test_scored=False,results=results))
    dump(args.output/'status.json',dict(state='complete',completed_fits=4,test_scored=False))


if __name__=='__main__':main()
