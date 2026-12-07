"""M2 channel-removal fine-tuning, matched to the local student's data/seed protocol."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = HERE.parent / '2026-10-30_midterm_restart'
STUDENT = HERE.parent / '2026-11-02_channel_ablation_local'
SOURCE = HERE.parent / '2026-11-02_student_followup'
sys.path.insert(0, str(LEGACY))
from models import make_model as legacy_model
sys.path.insert(0, str(SOURCE))
from campaign import digest, dump, state_digest, score, selection_key, lr_factor, save_weights
from evaluate import load_source, metrics, save_npz, array_digest

import argparse
import fcntl
import json
import math
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = [201]  # User selected the quick four-condition pilot, not the 5-seed expansion.
VARIANTS = {'full':None, 'no_ipt':0, 'no_dir':1, 'no_size':2}
MONTHS = ['202501','202504','202505']
CFG = json.loads((LEGACY/'config.json').read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


class StableAdaptiveGeM(nn.Module):
    def __init__(self, original):
        super().__init__()
        assert original.output_size == 1
        self.p = original.p
        self.eps = original.eps
        self.output_size = original.output_size

    def forward(self, x):
        log_power = x.clamp(min=self.eps).log() * self.p
        return ((torch.logsumexp(log_power, dim=-1, keepdim=True)
                 - math.log(x.shape[-1])) / self.p).exp()


def make_model(seed, variant, stable=True):
    model = legacy_model('M2', 20, seed, CFG)
    # Original model uses independent size/IPT embeddings and two DIR indicators.
    assert not model.backbone.pe_size_include_dir and model.backbone.pe_onehot_dirs
    if stable:
        model.backbone.cnn_ppi_global_pool[0] = StableAdaptiveGeM(model.backbone.cnn_ppi_global_pool[0])
    channel = VARIANTS[variant]
    if channel is not None:
        def ablate(module, inputs):
            x = inputs[0].clone()
            x[:, channel] = 0
            return (x,)
        model.register_forward_pre_hook(ablate)
    assert sum(p.numel() for p in model.parameters()) == 695593
    return model


class Guard:
    def __init__(self):
        self.last = 0.
        self.paused_seconds = 0.
        self.events = []

    def check(self, force=False):
        if not force and time.monotonic()-self.last < 1:
            return
        started = None
        while True:
            rows = subprocess.check_output(['ps','-axo','pid=,comm=,args='], text=True)
            blockers=[]
            for row in rows.splitlines():
                fields=row.split(None,2)
                if len(fields)!=3 or int(fields[0])==os.getpid() or 'python' not in fields[1].lower():
                    continue
                if any(name in fields[2] for name in ['postprocess.py','postprocess_local.py','evaluate.py','benchmark.py','channel_ablation_local/run.py']):
                    blockers.append(dict(pid=int(fields[0]), command=fields[2]))
            if not blockers:
                if started is not None:
                    elapsed=time.monotonic()-started
                    self.paused_seconds+=elapsed
                    self.events.append(dict(resumed_utc=utc(),paused_seconds=elapsed))
                    dump(HERE/'resource_yield.json',self.events)
                    print(json.dumps(dict(resumed=True,paused_seconds=elapsed)),flush=True)
                self.last=time.monotonic()
                return
            if started is None:
                torch.mps.synchronize()
                started=time.monotonic()
                self.events.append(dict(paused_utc=utc(),blockers=blockers))
                dump(HERE/'resource_yield.json',self.events)
                print(json.dumps(dict(resource_paused=True,blockers=blockers)),flush=True)
            time.sleep(2)


def load_data():
    manifest=json.loads((SOURCE/'input_hashes.json').read_text())
    result={}
    for key in [*SEEDS,'validation']:
        name=f'google_only20_{"s"+str(key) if isinstance(key,int) else key}.npz'
        path=SOURCE/'inputs'/name
        assert digest(path)==manifest['inputs/'+name]
        with np.load(path,allow_pickle=False) as z:
            result[key]={k:z[k] for k in ['X','y','id']}
    for seed in SEEDS:
        assert np.array_equal(np.bincount(result[seed]['y']),np.full(20,200))
        assert not len(np.intersect1d(result[seed]['id'],result['validation']['id']))
    return result,manifest


@torch.inference_mode()
def predict(model,x,guard):
    model.eval()
    parts=[]
    for i in range(0,len(x),512):
        guard.check()
        logits=model(x[i:i+512]).cpu()
        assert torch.isfinite(logits).all()
        parts.append(logits)
    return torch.cat(parts)


def preflight(data,guard):
    guard.check(force=True)
    x=torch.tensor(data[201]['X'][:16],dtype=torch.float32)
    original=make_model(201,'full',stable=False).eval()
    stable=make_model(201,'full').eval()
    assert state_digest(original)==state_digest(stable)
    checks={}
    with torch.no_grad():
        cpu=stable(x)
        error=float((original(x)-cpu).abs().max())
        assert error<.002,error
        checks['stable_vs_original_cpu_max_logit_error']=error
        mps=stable.to('mps')(x.to('mps')).cpu()
        error=float((cpu-mps).abs().max())
        assert error<.002,error
        checks['mps_vs_cpu_max_logit_error']=error
    for variant,channel in list(VARIANTS.items())[1:]:
        model=make_model(201,variant).eval()
        altered=x.clone()
        if channel==1:
            altered[:,channel]*=-1
        else:
            altered[:,channel]+=123
        with torch.no_grad():
            assert torch.equal(model(x),model(altered)),variant
        checks[variant+'_removed_values_invariant']=True
    # One training epoch is only a timing/numerics check; formal runs reset to public init.
    model=make_model(201,'full').to('mps').train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda t:lr_factor(t,160,1600))
    x=torch.tensor(data[201]['X'],dtype=torch.float32,device='mps')
    y=torch.tensor(data[201]['y'],dtype=torch.long,device='mps')
    initial_bn={n:b.detach().cpu().clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    torch.manual_seed(30201)
    torch.mps.manual_seed(30201)
    permutation=torch.randperm(len(y),generator=torch.Generator().manual_seed(20100000)).to('mps')
    t=time.perf_counter()
    for ii in permutation.split(128):
        guard.check()
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x[ii]),y[ii])
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
        optimizer.step(); scheduler.step()
    torch.mps.synchronize()
    checks['one_epoch_training_seconds']=time.perf_counter()-t
    assert all(torch.equal(initial_bn[n],b.cpu()) for n,b in model.named_buffers() if n in initial_bn)
    checks['bn_running_stats_unchanged']=True
    checks['formal_fit_updates']=1600
    checks['diagnostic_updates_excluded_from_formal_fits']=32
    vx=torch.tensor(data['validation']['X'],dtype=torch.float32,device='mps')
    t=time.perf_counter(); predict(model,vx,guard)
    checks['validation_seconds']=time.perf_counter()-t
    checks['rough_20_fit_seconds']=20*50*(checks['one_epoch_training_seconds']+checks['validation_seconds'])
    dump(HERE/'preflight.json',checks)
    print(json.dumps(checks,indent=2),flush=True)


def fit(seed,variant,data,protocol,guard):
    out=HERE/'fits'/f'{variant}_s{seed}'
    out.mkdir(parents=True,exist_ok=False)
    model=make_model(seed,variant)
    initial=state_digest(model)
    initial_bn={n:b.clone() for n,b in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
    meta=dict(model='M2',seed=seed,variant=variant,parameters=695593,
              initial_state_sha256=initial,protocol_sha256=digest(HERE/'protocol.json'),
              input_sha256=protocol['source_hashes'][f'inputs/google_only20_s{seed}.npz'],
              validation_input_sha256=protocol['source_hashes']['inputs/google_only20_validation.npz'])
    model.to('mps')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda t:lr_factor(t,160,1600))
    train,val=data[seed],data['validation']
    x=torch.tensor(train['X'],dtype=torch.float32,device='mps')
    y=torch.tensor(train['y'],dtype=torch.long,device='mps')
    vx=torch.tensor(val['X'],dtype=torch.float32,device='mps')
    torch.manual_seed(seed+30000); torch.mps.manual_seed(seed+30000)
    history=[]; best_key=None; updates=0
    start=time.perf_counter(); pause_start=guard.paused_seconds
    for epoch in range(50):
        guard.check(force=True)
        model.train()
        permutation=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed*100000+epoch)).to('mps')
        train_loss=0.
        for ii in permutation.split(128):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x[ii]),y[ii])
            assert torch.isfinite(loss),'Nonfinite loss'
            loss.backward()
            assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all(),'Nonfinite gradient'
            optimizer.step(); scheduler.step()
            updates+=1; train_loss+=float(loss.detach())*len(ii)
        validation=score(val['y'],predict(model,vx,guard),20)
        history.append(dict(epoch=epoch+1,updates=updates,train_loss=train_loss/len(y),validation=validation))
        key=selection_key(validation,epoch+1)
        if best_key is None or key>best_key:
            best_key=key
            save_weights(out/'best.pt',model,meta,epoch+1,updates)
        save_weights(out/'last.pt',model,meta,epoch+1,updates)
        dump(out/'history.json',history)
        status=dict(state='training',seed=seed,variant=variant,epoch=epoch+1,completed_fits=len(list((HERE/'fits').glob('*/metrics.json'))),
                    elapsed_fit_seconds=time.perf_counter()-start,observed_utc=utc())
        dump(HERE/'status.json',status)
        if epoch==0 or (epoch+1)%10==0:
            print(json.dumps(status),flush=True)
    assert all(torch.equal(initial_bn[n],b.cpu()) for n,b in model.named_buffers() if n in initial_bn)
    payload=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'])
    vl=predict(model,vx,guard); tl=predict(model,x,guard)
    save_npz(out/'validation_predictions.npz',id=val['id'],y=val['y'],logits=vl.numpy())
    result=dict(**meta,completed=True,completed_updates=updates,examples_seen=len(y)*50,
                selected_epoch=payload['epoch'],bn_statistics_unchanged=True,
                validation=score(val['y'],vl,20),training=score(train['y'],tl,20),
                elapsed_seconds=time.perf_counter()-start,paused_seconds=guard.paused_seconds-pause_start,
                best_sha256=digest(out/'best.pt'),last_sha256=digest(out/'last.pt'))
    assert updates==1600
    dump(out/'metrics.json',result)
    print(json.dumps(dict(fit_completed=f'{variant}_s{seed}',seconds=result['elapsed_seconds'],selected_epoch=payload['epoch'])),flush=True)


def evaluate(guard):
    for month in MONTHS:
        data,source=load_source('google_only20',month)
        for seed in SEEDS:
            for variant in VARIANTS:
                guard.check(force=True)
                directory=HERE/'fits'/f'{variant}_s{seed}'
                record=json.loads((directory/'metrics.json').read_text())
                assert digest(directory/'best.pt')==record['best_sha256']
                payload=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
                model=make_model(seed,variant)
                model.load_state_dict(payload['model']); model.to('mps').eval()
                pred=[]; logs=[]
                with torch.inference_mode():
                    for i in range(0,len(data['y']),512):
                        guard.check()
                        x=torch.tensor(data['X'][i:i+512],dtype=torch.float32,device='mps')
                        logits=model(x).cpu()
                        assert torch.isfinite(logits).all()
                        pred.append(logits.argmax(1).numpy())
                        y=torch.tensor(data['y'][i:i+512],dtype=torch.long)
                        logs.append(logits.log_softmax(1).gather(1,y[:,None])[:,0].numpy())
                pred=np.concatenate(pred)
                out=HERE/'evaluation'/month/f'{variant}_s{seed}'
                out.mkdir(parents=True,exist_ok=False)
                save_npz(out/'predictions.npz',id=data['id'],y=data['y'],pred=pred)
                result=dict(month=month,seed=seed,variant=variant,**source,checkpoint_sha256=record['best_sha256'],
                            metrics=metrics(data['y'],pred,20),cross_entropy=float(-np.concatenate(logs).mean()))
                dump(out/'metrics.json',result)
                dump(HERE/'status.json',dict(state='evaluating',month=month,seed=seed,variant=variant,observed_utc=utc()))
                print(json.dumps(dict(evaluated=f'{variant}_s{seed}',month=month,uniform_macro_f1=result['metrics']['uniform_macro_f1'])),flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--preflight',action='store_true'); args=parser.parse_args()
    lock=(HERE/'.run.lock').open('a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    assert torch.backends.mps.is_available(),'MPS required; no CPU training fallback'
    guard=Guard(); guard.check(force=True)
    data,manifest=load_data()
    if args.preflight:
        preflight(data,guard); return
    assert (HERE/'preflight.json').exists()
    assert not (HERE/'protocol.json').exists(),'Refuse overwriting an existing experiment'
    student_protocol=json.loads((STUDENT/'protocol.json').read_text())
    assert CFG['cohorts']['google_only20']['classes']==student_protocol['classes']
    protocol=dict(created_utc=utc(),purpose='M2 retrained channel ablations matched to local student data',
                  seeds=SEEDS,variants=VARIANTS,classes=student_protocol['classes'],
                  source_hashes={k:v for k,v in manifest.items() if k.startswith('inputs/google_only20')},
                  code_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),LEGACY/'models.py',SOURCE/'campaign.py',SOURCE/'evaluate.py']},
                  student_protocol_sha256=digest(STUDENT/'protocol.json'),pretrained_path=CFG['pretrained_checkpoint'],
                  pretrained_sha256=CFG['pretrained_sha256'],source_config_sha256=digest(LEGACY/'config.json'),
                  frozen_settings_sha256=digest(LEGACY/'main_frozen.json'),
                  device='mps',precision='FP32',torch_version=str(torch.__version__),host=platform.platform(),
                  training_month='202501',train_rows_per_seed=4000,validation_month='202502',evaluation_months=MONTHS,
                  epochs=50,batch_size=128,updates=1600,optimizer='AdamW',lr=.0001,weight_decay=.0001,
                  warmup_updates=160,schedule='linear warmup then cosine',parameters=695593,
                  init='Public pretrained backbone; head reset with seed+20000; all variants share per-seed initialization',
                  training_rng='seed+30000, batch order seed*100000+epoch; reset CPU and MPS RNG for each fit',
                  bn='Pretrained running stats fixed, affine trainable',
                  selection='February natural Macro-F1, lower CE, earlier epoch',
                  ablation='Zero raw IPT/DIR/SIZE during training and evaluation before independent embeddings/onehot; no extra mask, as in original M2',
                  gem='Same trainable generalized mean evaluated in log space for every condition; no parameter/epsilon changes',
                  limits=['MPS and historical CUDA training are not bitwise equivalent',
                          'Public pretraining observed full channels; ablation only during target fine-tuning and evaluation',
                          'M2 uses its fixed model-specific LR/BN/pretrained representation, student uses its own fixed recipe',
                          'One seed only, selected by the user for a quick pilot; no variability/significance claim',
                          'Already-inspected cohort and evaluation population; exploratory, not blind test'])
    dump(HERE/'protocol.json',protocol)
    start=time.perf_counter()
    for seed in SEEDS:
        for variant in VARIANTS:
            fit(seed,variant,data,protocol,guard)
    evaluate(guard)
    hashes={str(p.relative_to(HERE)):digest(p) for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.json','.pt','.npz'] and p.name not in ['status.json','artifacts.json']}
    dump(HERE/'artifacts.json',hashes)
    dump(HERE/'status.json',dict(state='completed',completed_fits=4,evaluations=12,finished_utc=utc(),elapsed_seconds=time.perf_counter()-start,
                                paused_seconds=guard.paused_seconds,cloud_cost_cu=0))
    print((HERE/'status.json').read_text(),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        dump(HERE/'failure.json',dict(utc=utc(),type=type(exc).__name__,error=str(exc)))
        raise
