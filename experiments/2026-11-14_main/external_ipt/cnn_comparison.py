"""Portable, matched pretrained CNN IPT ablation. Only train/validation are bundled."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cesnet_models.models import model_30pktTCNET_256


def digest(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class StableAdaptiveGeM(nn.Module):
    """Algebraically identical GeM; avoid overflow in power-space backprop."""
    def __init__(self, original):
        super().__init__()
        assert original.output_size == 1
        self.p, self.eps, self.output_size = original.p, original.eps, original.output_size

    def forward(self, x):
        z = x.clamp(min=self.eps).log() * self.p
        return ((torch.logsumexp(z, dim=-1, keepdim=True) - math.log(x.shape[-1])) / self.p).exp()


class Classifier(nn.Module):
    def __init__(self, checkpoint, seed, arm, stable=True):
        super().__init__()
        torch.manual_seed(seed + 10000)
        wrapper = model_30pktTCNET_256(weights=None)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state.pop('arcface_module.W', None)
        wrapper.load_state_dict(state, strict=True)
        self.backbone = wrapper.backbone_model
        self.backbone.save_psizes_hist = False
        self.backbone.mlp_shared = nn.Identity()
        self.backbone.use_mlp_shared = False
        self.head = nn.Linear(448, 20)
        torch.manual_seed(seed + 20000)
        self.head.reset_parameters()
        assert not self.backbone.pe_size_include_dir and self.backbone.pe_onehot_dirs
        if stable:
            self.backbone.cnn_ppi_global_pool[0] = StableAdaptiveGeM(self.backbone.cnn_ppi_global_pool[0])
        self.arm = arm
        assert sum(p.numel() for p in self.parameters()) == 695593

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def forward(self, x):
        if self.arm == 'no_ipt':
            x = x.clone()
            x[:, 0] = 0
        return self.head(self.backbone.forward_features(x, None))


def metrics(y, logits):
    logits = torch.as_tensor(logits, dtype=torch.float64)
    pred = logits.argmax(1).numpy()
    cm = np.bincount(np.asarray(y,dtype=np.int64)*20 + pred, minlength=400).reshape(20, 20)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    precision, recall = ratio(tp, predicted), ratio(tp, support)
    f1 = ratio(2*precision*recall, precision+recall)
    return dict(accuracy=float(tp.sum()/cm.sum()), macro_f1=float(f1.mean()),
                macro_precision=float(precision.mean()), macro_recall=float(recall.mean()),
                ce=float(F.cross_entropy(logits, torch.as_tensor(y, dtype=torch.long))),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                support=support.tolist(), confusion=cm.tolist())


def predict(model, x):
    model.eval()
    with torch.inference_mode():
        output = torch.cat([model(batch).cpu() for batch in x.split(512)])
    assert torch.isfinite(output).all(), 'Nonfinite validation output'
    return output


def summarize(out, protocol):
    results = [json.loads(p.read_text()) for p in sorted(out.glob('*/metrics.json'))]
    summary = dict(status='complete' if len(results)==4 else 'running',
                   evaluation='fixed balanced validation, not held-out test', test_scored=False,
                   results=results, means={})
    for arm in protocol['arms']:
        rows = [r for r in results if r['arm']==arm]
        if rows:
            summary['means'][arm] = {k:float(np.mean([r['validation'][k] for r in rows]))
                                    for k in ['accuracy','macro_f1','macro_precision','macro_recall','ce']}
    dump(out/'results.json', summary)
    with (out/'service_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','arm','service','support','precision','recall','f1'])
        for r in results:
            for i, name in enumerate(protocol['classes']):
                m = r['validation']
                writer.writerow([r['seed'],r['arm'],name,m['support'][i],m['precision'][i],m['recall'][i],m['f1'][i]])
    if len(results)==4:
        for seed in protocol['seeds']:
            pair = [r for r in results if r['seed']==seed]
            for key in ['initial_state_sha256','batch_order_sha256','train_artifact_sha256',
                        'validation_artifact_sha256','completed_updates']:
                assert pair[0][key] == pair[1][key], key
        with (out/'service_comparison.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['service','support','no_ipt_precision','with_ipt_precision',
                             'no_ipt_recall','with_ipt_recall','no_ipt_f1','with_ipt_f1','f1_delta_pp'])
            for i, name in enumerate(protocol['classes']):
                means = {a:{k:float(np.mean([r['validation'][k][i] for r in results if r['arm']==a]))
                            for k in ['precision','recall','f1']} for a in protocol['arms']}
                writer.writerow([name,results[0]['validation']['support'][i]] +
                    [means[a][k] for k in ['precision','recall','f1'] for a in ['no_ipt','with_ipt']] +
                    [100*(means['with_ipt']['f1']-means['no_ipt']['f1'])])


def preflight(bundle, protocol, device):
    with np.load(bundle/'validation.npz') as z:
        x = torch.tensor(z['X'][:128], dtype=torch.float32, device=device)
        y = torch.tensor(z['y'][:128], dtype=torch.long, device=device)
    original = Classifier(bundle/'public_checkpoint.pth',701,'with_ipt',False).to(device).eval()
    model = Classifier(bundle/'public_checkpoint.pth',701,'with_ipt').to(device).eval()
    assert state_digest(original)==state_digest(model)
    with torch.inference_mode():
        difference = float((original(x)-model(x)).abs().max())
    assert difference < .002, difference
    del original
    no = Classifier(bundle/'public_checkpoint.pth',701,'no_ipt').to(device).eval()
    assert state_digest(no)==state_digest(model)
    changed = x.clone(); changed[:,0] = torch.where(x[:,1]!=0,65000,0)
    with torch.inference_mode():
        assert torch.equal(no(x), no(changed)), 'IPT entered the no-time arm'
    elapsed = {}
    for arm, candidate in [('no_ipt',no),('with_ipt',model)]:
        candidate.train()
        start = time.perf_counter()
        loss = F.cross_entropy(candidate(x),y); loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in candidate.parameters() if p.grad is not None)
        if device=='cuda': torch.cuda.synchronize()
        elapsed[arm] = time.perf_counter()-start
    return dict(stable_gem_max_logit_difference=difference, matched_initial_weights=True,
                no_ipt_invariance=True, finite_gradients=True, batch_seconds=elapsed)


def fit(bundle, out, protocol, seed, arm, device, deadline):
    folder = out/f'{arm}_s{seed}'
    if (folder/'metrics.json').exists(): return
    folder.mkdir(exist_ok=True)
    if (folder/'history.json').exists():
        raise RuntimeError(f'Partial fit exists; preserve it and explicitly decide resume: {folder}')
    train_path, val_path = bundle/f'train_s{seed}.npz', bundle/'validation.npz'
    with np.load(train_path) as z: train = dict(z)
    with np.load(val_path) as z: val = dict(z)
    assert np.bincount(train['y'],minlength=20).tolist()==[2000]*20
    assert not np.intersect1d(train['id'],val['id']).size
    model = Classifier(bundle/'public_checkpoint.pth',seed,arm).to(device)
    meta = dict(seed=seed,arm=arm,parameters=695593,initial_state_sha256=state_digest(model),
                train_artifact_sha256=digest(train_path),validation_artifact_sha256=digest(val_path),
                protocol_sha256=digest(bundle/'protocol.json'))
    dump(folder/'start.json',meta)
    bn = {n:b.detach().cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    x, y = torch.tensor(train['X'],dtype=torch.float32,device=device), torch.tensor(train['y'],dtype=torch.long,device=device)
    vx = torch.tensor(val['X'],dtype=torch.float32,device=device)
    steps, epochs = math.ceil(len(y)/protocol['batch_size']), protocol['epochs']
    optimizer = torch.optim.AdamW(model.parameters(),lr=protocol['lr'],weight_decay=protocol['weight_decay'])
    warm, total = steps*protocol['warmup_epochs'], steps*epochs
    def factor(step):
        if step < warm: return (step+1)/warm
        return .5*(1+math.cos(math.pi*min(step-warm,total-warm)/(total-warm)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,factor)
    torch.manual_seed(seed+30000)
    if device=='cuda': torch.cuda.manual_seed_all(seed+30000)
    history, best_key, order = [], None, hashlib.sha256()
    start, updates = time.perf_counter(), 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch))
        order.update(perm.numpy().tobytes())
        loss_sum = torch.zeros((),device=device)
        for ii in perm.to(device).split(protocol['batch_size']):
            if time.monotonic()>deadline: raise TimeoutError('Explicit wall-clock job limit reached')
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ii]),y[ii])
            loss.backward()
            # Clip only at infinity: detect numerical failure without changing finite gradients.
            nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); updates += 1
            loss_sum += loss.detach()*len(ii)
        validation = metrics(val['y'],predict(model,vx))
        record = dict(epoch=epoch+1,updates=updates,train_loss=float(loss_sum)/len(y),
                      validation_macro_f1=validation['macro_f1'],validation_ce=validation['ce'],
                      seconds=time.perf_counter()-start)
        history.append(record)
        key = (validation['macro_f1'],-validation['ce'],-epoch)
        if best_key is None or key>best_key:
            best_key = key
            torch.save(dict(model={k:v.cpu() for k,v in model.state_dict().items()},
                            epoch=epoch+1,updates=updates,meta=meta),folder/'best.pt')
        dump(folder/'history.json',history)
        dump(out/'status.json',dict(state='training',seed=seed,arm=arm,**record))
        print(json.dumps(dict(seed=seed,arm=arm,**record)),flush=True)
    assert updates==15650
    assert all(torch.equal(bn[n],b.cpu()) for n,b in model.named_buffers() if n in bn)
    payload = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'])
    logits = predict(model,vx).numpy()
    np.savez_compressed(folder/'validation_predictions.npz',id=val['id'],y=val['y'],logits=logits)
    result = dict(**meta,completed_updates=updates,selected_epoch=payload['epoch'],
                  elapsed_seconds=time.perf_counter()-start,bn_statistics_unchanged=True,
                  batch_order_sha256=order.hexdigest(),best_sha256=digest(folder/'best.pt'),
                  validation=metrics(val['y'],logits))
    dump(folder/'metrics.json',result)
    summarize(out,protocol)
    print(json.dumps(dict(completed=f'{arm}_s{seed}',macro_f1=result['validation']['macro_f1'])),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,default=Path(__file__).parent/'cnn_bundle')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'cnn_development')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--max-seconds',type=int,default=7200)
    args = parser.parse_args()
    protocol = json.loads((args.bundle/'protocol.json').read_text())
    for name, expected in protocol['artifacts'].items():
        assert digest(args.bundle/name)==expected, f'Changed artifact: {name}'
    assert digest(Path(__file__))==protocol['runner_sha256'], 'Changed runner'
    assert importlib.metadata.version('cesnet-models')=='0.4.1'
    if args.device=='cuda': assert torch.cuda.is_available(), 'CUDA required; no silent CPU fallback'
    if args.device=='cpu' and not args.preflight_only: raise ValueError('CPU is only permitted for local preflight')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True,exist_ok=True)
    env = dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
               numpy=np.__version__,cesnet_models=importlib.metadata.version('cesnet-models'),
               device=torch.cuda.get_device_name() if args.device=='cuda' else 'CPU',
               runner_sha256=digest(Path(__file__)),protocol_sha256=digest(args.bundle/'protocol.json'))
    dump(args.output/'environment.json',env)
    checks = preflight(args.bundle,protocol,args.device)
    dump(args.output/'preflight.json',checks)
    print(json.dumps(dict(preflight=checks,environment=env)),flush=True)
    if args.preflight_only: return
    deadline = time.monotonic()+args.max_seconds
    for seed in protocol['seeds']:
        for arm in protocol['arms']:
            fit(args.bundle,args.output,protocol,seed,arm,args.device,deadline)
    dump(args.output/'status.json',dict(state='complete',completed_fits=4,test_scored=False))


if __name__=='__main__':
    main()
