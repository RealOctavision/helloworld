"""No-IPT CNN label curve at the original fixed update/exposure budget."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ast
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
from cnn_comparison import Classifier,digest,dump,metrics,state_digest,predict


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def select(train,budget):
    assert np.array_equal(train['y'],np.repeat(np.arange(20),2000))
    keep=np.tile(np.arange(2000),20)<budget
    return {k:v[keep] for k,v in train.items()}


def block_indices(n,seed,block):
    cycles=40000//n
    assert cycles*n==40000
    return torch.cat([torch.randperm(n,generator=torch.Generator().manual_seed(seed*100000+block*cycles+j))
                      for j in range(cycles)])


def factor(step):
    warm,total=1565,15650
    if step<warm:return (step+1)/warm
    return .5*(1+math.cos(math.pi*min(step-warm,total-warm)/(total-warm)))


def verify_lr(device):
    # Execute the unchanged original fit's schedule function in this runtime.
    tree=ast.parse((HERE/'sources/cnn_comparison.py').read_text())
    original_fit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit')
    original_factor=next(n for n in original_fit.body if isinstance(n,ast.FunctionDef) and n.name=='factor')
    scope=dict(math=math,warm=1565,total=15650)
    exec(compile(ast.Module(body=[original_factor],type_ignores=[]),'<original schedule>','exec'),scope)
    actual=np.array([factor(i) for i in range(15650)],dtype='<f8')
    assert np.array_equal(actual,np.array([scope['factor'](i) for i in range(15650)],dtype='<f8'))
    reference=np.load(HERE/'colab_lr_multipliers.npy')
    if device=='cuda':assert np.array_equal(actual,reference)
    else:assert np.allclose(actual,reference,rtol=0,atol=2e-16)
    return float(np.max(abs(actual-reference)))


def schedule_audit(budget,seed):
    n=budget*20;order=hashlib.sha256();counts=np.zeros(n,dtype=np.int64);sizes=[]
    for block in range(50):
        idx=block_indices(n,seed,block).numpy();order.update(idx.tobytes())
        c=np.bincount(idx,minlength=n);assert np.all(c==40000//n);counts+=c
        sizes.extend([len(batch) for batch in torch.from_numpy(idx).split(128)])
    assert len(sizes)==15650 and sum(sizes)==2000000 and np.all(counts==100000//budget)
    return dict(batch_order_sha256=order.hexdigest(),batch_sizes_sha256=array_hash(np.array(sizes,dtype='<i8')),
        lr_multipliers_sha256=array_hash(np.array([factor(s) for s in range(15650)],dtype='<f8')),
        updates=15650,examples_seen=2000000,passes_per_example=int(counts[0]),validation_checks=50)


def load_inputs(bundle,seed,budget):
    with np.load(bundle/f'train_s{seed}.npz') as z:train=select(dict(z),budget)
    with np.load(bundle/'validation.npz') as z:val=dict(z)
    assert np.bincount(train['y'],minlength=20).tolist()==[budget]*20
    assert np.bincount(val['y'],minlength=20).tolist()==[200]*20
    assert not np.intersect1d(train['id'],val['id']).size
    return train,val


def preflight(bundle,device,protocol):
    lr_difference=verify_lr(device)
    schedules={}
    for seed in protocol['seeds']:
        for budget in [200,1000,2000]:
            audit=schedule_audit(budget,seed);schedules[f'{budget}_s{seed}']=audit
            for key,value in audit.items():
                if key=='lr_multipliers_sha256' and device=='cpu':continue
                assert value==protocol['schedules'][f'{budget}_s{seed}'][key],key
            train,_=load_inputs(bundle,seed,budget)
            assert array_hash(train['id'])==protocol['subsets'][f'{budget}_s{seed}']['id_sha256']
        assert schedules[f'2000_s{seed}']['batch_order_sha256']==protocol['reference'][str(seed)]['batch_order_sha256']
    train,val=load_inputs(bundle,701,200)
    model=Classifier(bundle/'public_checkpoint.pth',701,'no_ipt').to(device)
    assert state_digest(model)==protocol['reference']['701']['initial_state_sha256']
    x=torch.tensor(val['X'][:128],dtype=torch.float32,device=device)
    changed=x.clone();changed[:,0]=65000
    model.eval()
    with torch.inference_mode():assert torch.equal(model(x),model(changed))
    model.train();loss=F.cross_entropy(model(x),torch.tensor(val['y'][:128],dtype=torch.long,device=device));loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    return dict(nested_subsets_verified=True,schedule_and_exposures_verified=True,
        original_2000_batch_order_reproduced=True,initial_weights_match=True,time_invariance=True,finite_gradients=True,
        original_schedule_formula_exact_match=True,colab_lr_max_abs_difference=lr_difference)


def fit(bundle,out,protocol,seed,budget,device,deadline):
    folder=out/f'n{budget}_s{seed}';folder.mkdir(exist_ok=False)
    train,val=load_inputs(bundle,seed,budget)
    model=Classifier(bundle/'public_checkpoint.pth',seed,'no_ipt').to(device)
    initial=state_digest(model);assert initial==protocol['reference'][str(seed)]['initial_state_sha256']
    meta=dict(seed=seed,budget=budget,parameters=695593,initial_state_sha256=initial,
        parent_train_artifact_sha256=digest(bundle/f'train_s{seed}.npz'),train_id_sha256=array_hash(train['id']),
        train_x_sha256=array_hash(train['X']),validation_artifact_sha256=digest(bundle/'validation.npz'),
        protocol_sha256=digest(HERE/'protocol.json'),schedule=protocol['schedules'][f'{budget}_s{seed}'])
    assert meta['train_id_sha256']==protocol['subsets'][f'{budget}_s{seed}']['id_sha256']
    assert meta['train_x_sha256']==protocol['subsets'][f'{budget}_s{seed}']['x_sha256']
    dump(folder/'start.json',meta)
    bn={n:b.cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    x=torch.tensor(train['X'],dtype=torch.float32,device=device);y=torch.tensor(train['y'],dtype=torch.long,device=device)
    vx=torch.tensor(val['X'],dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['lr'],weight_decay=protocol['weight_decay'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    torch.manual_seed(seed+30000)
    if device=='cuda':torch.cuda.manual_seed_all(seed+30000)
    history=[];best=None;order=hashlib.sha256();sizes=[];lrs=[];updates=0;start=time.perf_counter()
    for block in range(50):
        model.train();idx=block_indices(len(y),seed,block);order.update(idx.numpy().tobytes())
        loss_sum=torch.zeros((),device=device)
        for ii in idx.to(device).split(128):
            if time.monotonic()>deadline:raise TimeoutError('Training deadline reached')
            sizes.append(len(ii));lrs.append(optimizer.param_groups[0]['lr'])
            optimizer.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x[ii]),y[ii]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();scheduler.step();updates+=1;loss_sum+=loss.detach()*len(ii)
        validation=metrics(val['y'],predict(model,vx))
        row=dict(validation_check=block+1,updates=updates,examples_seen=sum(sizes),data_passes=(block+1)*40000/len(y),
            train_loss=float(loss_sum)/40000,validation_macro_f1=validation['macro_f1'],validation_ce=validation['ce'],seconds=time.perf_counter()-start)
        history.append(row);key=(validation['macro_f1'],-validation['ce'],-updates)
        if best is None or key>best:
            best=key;torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},updates=updates,validation_check=block+1,meta=meta),folder/'best.pt')
        dump(folder/'history.json',history);dump(out/'status.json',dict(state='training',seed=seed,budget=budget,**row))
        if block==0 or (block+1)%5==0:print(json.dumps(dict(seed=seed,budget=budget,**row)),flush=True)
    assert updates==15650 and sum(sizes)==2000000
    audit=meta['schedule'];assert order.hexdigest()==audit['batch_order_sha256']
    assert array_hash(np.array(sizes,dtype='<i8'))==audit['batch_sizes_sha256']
    assert np.array_equal(np.array(lrs),np.array([factor(s)*protocol['lr'] for s in range(15650)]))
    assert all(torch.equal(bn[n],b.cpu()) for n,b in model.named_buffers() if n in bn)
    payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(payload['model'])
    logits=predict(model,vx).numpy();changed=vx[:128].clone();changed[:,0]=65000
    assert torch.equal(predict(model,changed),predict(model,vx[:128]))
    np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],logits=logits)
    result=dict(**meta,completed_updates=updates,examples_seen=sum(sizes),selected_updates=payload['updates'],
        selected_validation_check=payload['validation_check'],selected_data_passes=payload['validation_check']*40000/len(y),
        elapsed_seconds=time.perf_counter()-start,bn_statistics_unchanged=True,time_invariance=True,
        lr_values_sha256=array_hash(np.array(lrs,dtype='<f8')),best_sha256=digest(folder/'best.pt'),validation=metrics(val['y'],logits))
    dump(folder/'metrics.json',result)
    print(json.dumps(dict(completed=f'n{budget}_s{seed}',macro_f1=result['validation']['macro_f1'])),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,default=HERE.parent/'cnn_bundle')
    parser.add_argument('--output',type=Path,default=HERE/'results');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--max-seconds',type=int,default=7200)
    args=parser.parse_args();protocol=json.loads((HERE/'protocol.json').read_text())
    for name,sha in protocol['code_hashes'].items():assert digest(HERE/name)==sha,name
    for name,sha in protocol['data_artifacts'].items():assert digest(args.bundle/name)==sha,name
    assert importlib.metadata.version('cesnet-models')=='0.4.1'
    if args.device=='cpu':assert args.preflight_only
    else:assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
        cesnet_models=importlib.metadata.version('cesnet-models'),device=torch.cuda.get_device_name() if args.device=='cuda' else 'CPU')
    if args.device=='cuda':
        for key,value in protocol['reference_environment'].items():assert env[key]==value,(key,env[key],value)
    args.output.mkdir(parents=True,exist_ok=False);dump(args.output/'environment.json',env)
    check=preflight(args.bundle,args.device,protocol);dump(args.output/'preflight.json',check)
    print(json.dumps(dict(preflight=check,environment=env)),flush=True)
    if args.preflight_only:return
    deadline=time.monotonic()+args.max_seconds
    for seed in protocol['seeds']:
        for budget in protocol['new_budgets']:fit(args.bundle,args.output,protocol,seed,budget,args.device,deadline)
    results=[json.loads(p.read_text()) for p in sorted(args.output.glob('*/metrics.json'))];assert len(results)==4
    dump(args.output/'results.json',dict(status='complete',test_scored=False,new_results=results,reused_budgets=[2000]))
    dump(args.output/'status.json',dict(state='complete',new_fits=4,reused_fits=2,test_scored=False))


if __name__=='__main__':main()
