"""Mixed-month CNN: reuse two frozen no-IPT fits; train two matched IPT fits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'sources'))
from cnn_comparison import Classifier,digest,dump,metrics,state_digest,predict
from fixed_schedule import array_hash,block_indices,factor,schedule_audit,verify_lr


def configure(device,p):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    assert importlib.metadata.version('cesnet-models')=='0.4.1'
    env=dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
        cesnet_models=importlib.metadata.version('cesnet-models'),device=torch.cuda.get_device_name() if device=='cuda' else 'CPU')
    if device=='cuda':assert env==p['environment']
    return env


def preflight(bundle,device,p):
    lr_diff=verify_lr(device)
    for seed in p['seeds']:
        actual=schedule_audit(1000,seed)
        for key,value in actual.items():
            if key=='lr_multipliers_sha256' and device=='cpu':continue
            assert value==p['schedules'][str(seed)][key],key
    with np.load(bundle/'validation.npz') as z:
        x=torch.tensor(z['X'][:128],dtype=torch.float32,device=device);y=torch.tensor(z['y'][:128],dtype=torch.long,device=device)
    a=Classifier(bundle/'public_checkpoint.pth',701,'no_ipt').to(device).eval()
    b=Classifier(bundle/'public_checkpoint.pth',701,'with_ipt').to(device).eval()
    assert state_digest(a)==state_digest(b)==p['initial_hashes']['701']
    zero=x.clone();zero[:,0]=0;altered=x.clone();altered[:,0]=65000
    with torch.inference_mode():
        assert torch.equal(a(x),b(zero)) and torch.equal(a(x),a(altered))
    for model in [a,b]:
        model.train();loss=F.cross_entropy(model(x),y);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None)
    return dict(schedule_verified=True,initial_weights_equal=True,zero_time_outputs_equal=True,
                no_ipt_invariant=True,finite_gradients=True,lr_reference_max_difference=lr_diff)


def fit(bundle,out,p,seed,arm,device,deadline):
    folder=out/f'{arm}_s{seed}';folder.mkdir(exist_ok=False)
    with np.load(bundle/f'train_s{seed}.npz') as z:train=dict(z)
    with np.load(bundle/'validation.npz') as z:val=dict(z)
    assert np.bincount(train['y'],minlength=20).tolist()==[1000]*20
    assert np.bincount(val['y'],minlength=20).tolist()==[200]*20
    assert not np.intersect1d(train['id'],val['id']).size
    model=Classifier(bundle/'public_checkpoint.pth',seed,arm).to(device)
    initial=state_digest(model);assert initial==p['initial_hashes'][str(seed)]
    meta=dict(seed=seed,arm=arm,parameters=695593,initial_state_sha256=initial,
        train_artifact_sha256=digest(bundle/f'train_s{seed}.npz'),validation_artifact_sha256=digest(bundle/'validation.npz'),
        protocol_sha256=digest(HERE/'protocol.json'))
    dump(folder/'start.json',meta)
    bn={n:b.cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    x=torch.tensor(train['X'],dtype=torch.float32,device=device);y=torch.tensor(train['y'],dtype=torch.long,device=device)
    vx=torch.tensor(val['X'],dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    torch.manual_seed(seed+30000)
    if device=='cuda':torch.cuda.manual_seed_all(seed+30000)
    history=[];best=None;order=hashlib.sha256();sizes=[];lrs=[];updates=0;start=time.perf_counter()
    for block in range(50):
        model.train();idx=block_indices(20000,seed,block);order.update(idx.numpy().tobytes())
        loss_sum=torch.zeros((),device=device)
        for ii in idx.to(device).split(128):
            if time.monotonic()>deadline:raise TimeoutError('Training deadline reached')
            sizes.append(len(ii));lrs.append(optimizer.param_groups[0]['lr'])
            optimizer.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x[ii]),y[ii]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();scheduler.step();updates+=1;loss_sum+=loss.detach()*len(ii)
        v=metrics(val['y'],predict(model,vx))
        row=dict(validation_check=block+1,updates=updates,data_passes=2*(block+1),train_loss=float(loss_sum)/40000,
            validation_macro_f1=v['macro_f1'],validation_ce=v['ce'],seconds=time.perf_counter()-start)
        history.append(row);key=(v['macro_f1'],-v['ce'],-updates)
        if best is None or key>best:
            best=key;torch.save(dict(model={k:t.cpu() for k,t in model.state_dict().items()},updates=updates,meta=meta),folder/'best.pt')
        dump(folder/'history.json',history);dump(out/'status.json',dict(state='training',seed=seed,arm=arm,**row))
        if block==0 or (block+1)%5==0:print(json.dumps(dict(seed=seed,arm=arm,**row)),flush=True)
    assert updates==15650 and sum(sizes)==2000000
    assert order.hexdigest()==p['schedules'][str(seed)]['batch_order_sha256']
    assert array_hash(np.array(sizes,dtype='<i8'))==p['schedules'][str(seed)]['batch_sizes_sha256']
    assert np.array_equal(np.array(lrs),np.array([factor(i)*p['lr'] for i in range(15650)]))
    assert all(torch.equal(bn[n],b.cpu()) for n,b in model.named_buffers() if n in bn)
    payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(payload['model'])
    logits=predict(model,vx).numpy()
    if arm=='no_ipt':
        changed=vx[:128].clone();changed[:,0]=65000
        assert torch.equal(predict(model,changed),predict(model,vx[:128]))
    np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],logits=logits)
    result=dict(**meta,completed_updates=updates,examples_seen=sum(sizes),selected_updates=payload['updates'],
        elapsed_seconds=time.perf_counter()-start,bn_statistics_unchanged=True,batch_order_sha256=order.hexdigest(),
        batch_sizes_sha256=array_hash(np.array(sizes,dtype='<i8')),lr_values_sha256=array_hash(np.array(lrs,dtype='<f8')),
        best_sha256=digest(folder/'best.pt'),validation=metrics(val['y'],logits))
    dump(folder/'metrics.json',result)
    print(json.dumps(dict(completed=f'{arm}_s{seed}',macro_f1=result['validation']['macro_f1'])),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,default=HERE/'bundle')
    parser.add_argument('--output',type=Path,default=HERE/'training');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    p=json.loads((HERE/'protocol.json').read_text())
    for name,sha in p['code_hashes'].items():assert digest(HERE/name)==sha,name
    for name,sha in p['train_artifacts'].items():assert digest(args.bundle/name)==sha,name
    if args.device=='cpu':assert args.preflight_only
    env=configure(args.device,p);args.output.mkdir(parents=True,exist_ok=False);dump(args.output/'environment.json',env)
    check=preflight(args.bundle,args.device,p);dump(args.output/'preflight.json',check)
    print(json.dumps(dict(preflight=check,environment=env)),flush=True)
    if args.preflight_only:return
    for seed in p['seeds']:
        source=HERE/'reused'/f'no_ipt_s{seed}'
        for filename,sha in p['reused_artifacts'][str(seed)].items():assert digest(source/filename)==sha,filename
        shutil.copytree(source,args.output/source.name)
    deadline=time.monotonic()+7200
    for seed in p['seeds']:
        for arm in ['with_ipt']:fit(args.bundle,args.output,p,seed,arm,args.device,deadline)
    results=[json.loads(f.read_text()) for f in sorted(args.output.glob('*/metrics.json'))];assert len(results)==4
    for seed in p['seeds']:
        a,b=[r for r in results if r['seed']==seed]
        for key in ['initial_state_sha256','train_artifact_sha256','validation_artifact_sha256','batch_order_sha256','batch_sizes_sha256','lr_values_sha256']:
            assert a[key]==b[key],key
    dump(args.output/'results.json',dict(status='complete',test_scored=False,results=results))
    dump(args.output/'selection.json',dict(status='frozen_before_test_upload',protocol_sha256=digest(HERE/'protocol.json'),
        models={f"{r['arm']}_s{r['seed']}":dict(best_sha256=r['best_sha256'],selected_updates=r['selected_updates']) for r in results}))
    dump(args.output/'status.json',dict(state='complete',test_scored=False,new_fits=2,reused_fits=2))


if __name__=='__main__':main()
