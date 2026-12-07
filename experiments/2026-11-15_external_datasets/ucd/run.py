"""Matched external IPT ablation; test data is absent from the training bundle."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.metadata,json,math,platform,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from cnn_comparison import Classifier,digest,dump,state_digest,predict

HERE=Path(__file__).resolve().parent
class ExternalClassifier(Classifier):
    def __init__(self,checkpoint,seed,arm):
        super().__init__(checkpoint,seed,arm)
        self.head=nn.Linear(448,5)
        torch.manual_seed(seed+20000);self.head.reset_parameters()

def metrics(y,logits):
    pred=np.asarray(logits).argmax(1)
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=[0,1,2,3,4],zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f.mean()),
        ce=float(F.cross_entropy(torch.as_tensor(logits,dtype=torch.float64),torch.as_tensor(y,dtype=torch.long))),
        precision=p.tolist(),recall=r.tolist(),f1=f.tolist(),support=s.tolist(),
        confusion=confusion_matrix(y,pred,labels=[0,1,2,3,4]).tolist())

def configure(device):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    return dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
        numpy=np.__version__,cesnet_models=importlib.metadata.version('cesnet-models'),
        device=torch.cuda.get_device_name() if device=='cuda' else 'CPU')

def preflight(device):
    z=np.load(HERE/'bundle/validation.npz');x=torch.tensor(z['X'][:64],device=device);y=torch.tensor(z['y'][:64],device=device)
    a=ExternalClassifier(HERE/'bundle/public_checkpoint.pth',701,'no_ipt').to(device).eval()
    b=ExternalClassifier(HERE/'bundle/public_checkpoint.pth',701,'with_ipt').to(device).eval()
    assert state_digest(a)==state_digest(b)
    zero=x.clone();zero[:,0]=0;changed=x.clone();changed[:,0]=65000
    with torch.inference_mode():
        assert torch.equal(a(x),b(zero)) and torch.equal(a(x),a(changed))
    for model in (a,b):
        model.train();loss=F.cross_entropy(model(x),y);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    return dict(matched_initial_state=True,zero_time_outputs_equal=True,no_ipt_invariant=True,finite_gradients=True)

def fit(out,p,seed,arm,device):
    folder=out/f'{arm}_s{seed}';folder.mkdir(exist_ok=False)
    z=np.load(HERE/'bundle'/f'train_s{seed}.npz');v=np.load(HERE/'bundle/validation.npz')
    assert not np.intersect1d(z['id'],v['id']).size
    assert not set(z['capture'])&set(v['capture'])
    assert np.bincount(z['y'],minlength=5).tolist()==[p['train_per_class']]*5
    x=torch.tensor(z['X'],device=device);y=torch.tensor(z['y'],device=device);vx=torch.tensor(v['X'],device=device)
    model=ExternalClassifier(HERE/'bundle/public_checkpoint.pth',seed,arm).to(device)
    meta=dict(seed=seed,arm=arm,initial_state_sha256=state_digest(model),
        train_sha256=digest(HERE/'bundle'/f'train_s{seed}.npz'),validation_sha256=digest(HERE/'bundle/validation.npz'),
        protocol_sha256=digest(HERE/'protocol.json'),parameters=sum(p.numel() for p in model.parameters()))
    dump(folder/'start.json',meta)
    bn={n:b.cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    def factor(i):
        if i<p['warmup_updates']:return (i+1)/p['warmup_updates']
        return .5*(1+math.cos(math.pi*(i-p['warmup_updates'])/(p['updates']-p['warmup_updates'])))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    rng=torch.Generator().manual_seed(seed+40000);torch.manual_seed(seed+30000)
    if device=='cuda':torch.cuda.manual_seed_all(seed+30000)
    order=hashlib.sha256();history=[];best=None;start=time.perf_counter();deadline=time.monotonic()+1800
    for step in range(p['updates']):
        if time.monotonic()>deadline:raise TimeoutError('30 minute per-fit limit')
        model.train();idx=torch.randint(len(y),(p['batch_size'],),generator=rng);order.update(idx.numpy().tobytes());idx=idx.to(device)
        optimizer.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x[idx]),y[idx]);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step();scheduler.step()
        if (step+1)%p['validation_interval']:continue
        m=metrics(v['y'],predict(model,vx).numpy());key=(m['macro_f1'],-m['ce'],-step)
        row=dict(updates=step+1,macro_f1=m['macro_f1'],ce=m['ce'],seconds=time.perf_counter()-start);history.append(row)
        if best is None or key>best:
            best=key;torch.save(dict(model={k:t.cpu() for k,t in model.state_dict().items()},updates=step+1,meta=meta),folder/'best.pt')
        dump(folder/'history.json',history);dump(out/'status.json',dict(state='training',seed=seed,arm=arm,**row))
        if (step+1)%400==0:print(json.dumps(dict(seed=seed,arm=arm,**row)),flush=True)
    assert all(torch.equal(bn[n],b.cpu()) for n,b in model.named_buffers() if n in bn)
    payload=torch.load(folder/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(payload['model'])
    logits=predict(model,vx).numpy();np.savez_compressed(folder/'validation_predictions.npz',id=v['id'],y=v['y'],logits=logits)
    result=dict(**meta,completed_updates=p['updates'],examples_seen=p['updates']*p['batch_size'],
        selected_updates=payload['updates'],batch_order_sha256=order.hexdigest(),bn_statistics_unchanged=True,
        best_sha256=digest(folder/'best.pt'),validation=metrics(v['y'],logits),elapsed_seconds=time.perf_counter()-start)
    dump(folder/'metrics.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda');ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args()
    p=json.loads((HERE/'protocol.json').read_text())
    for f,h in p['artifacts'].items():assert digest(HERE/'bundle'/f)==h,f
    for f in ['run.py','cnn_comparison.py']:assert digest(HERE/f)==p['code_hashes'][f],f
    env=configure(args.device);checks=preflight(args.device)
    print(json.dumps(dict(environment=env,preflight=checks)),flush=True)
    if not args.preflight_only:
        assert args.device=='cuda' and torch.cuda.is_available()
        out=HERE/'training';out.mkdir(exist_ok=False);dump(out/'environment.json',env);dump(out/'preflight.json',checks)
        rows=[]
        for seed in p['seeds']:
            pair=[fit(out,p,seed,a,args.device) for a in p['arms']]
            for k in ['initial_state_sha256','train_sha256','validation_sha256','batch_order_sha256','completed_updates']:
                assert pair[0][k]==pair[1][k],k
            rows.extend(pair)
        dump(out/'results.json',rows);dump(out/'status.json',dict(state='complete',fits=len(rows),test_scored=False))
