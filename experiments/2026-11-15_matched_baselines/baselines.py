"""Matched LightGBM and public frozen-backbone linear controls.

Reuses the completed campaign's input, scoring and calibration implementation.
Never writes to that campaign. Test inference is allowed only after local freeze.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '2026-11-15_overnight53_local'
sys.path.insert(0, str(SOURCE))
import core as base
from evaluate import corrected_predictions, export
from fit_bias import fit
from tree_baseline import features
from bundle_predict import Predictor as CNNPredictor

C = 53
dump, sha, metric = base.dump, base.sha, base.metric


def read(path):
    return json.loads(Path(path).read_text())


def data():
    return {k: np.load(SOURCE/'data'/f'{k}.npy', mmap_mode='r')
            for k in ['X', 'y', 'id', 'month', 'split', 'day']}


def indices(split):
    return np.load(SOURCE/'data'/f'{split}_indices.npy')


def state_hash(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_encoder(arm, device):
    model = base.Classifier(815, arm, 'linear', 'public', 'frozen').to(device).eval()
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    return model


def checkpoint(run):
    return run/('best.txt' if read(run/'protocol.json')['kind']=='lightgbm' else 'best.pt')


def initialize(kind, arm, threads):
    run = HERE/'runs'/f'{kind}_{arm}_s815'
    run.mkdir(parents=True, exist_ok=True)
    if (run/'protocol.json').exists():
        raise RuntimeError('Immutable run already exists; use its saved completion')
    ref = SOURCE/'runs'/f'public_trainbn_mlp_medium30k_{arm}_s815'
    rc, done = read(ref/'protocol.json'), read(ref/'complete.json')
    ixfile = SOURCE/'medium/train_cap30000.npy'
    ix = np.load(ixfile)
    tm = read(SOURCE/'medium/manifest.json')
    meta = read(SOURCE/'data/manifest.json')
    if sha(ixfile)!=rc['train_indices_sha256'] or sha(SOURCE/'medium/manifest.json')!=rc['train_manifest_sha256']:
        raise RuntimeError('Training cohort differs from the reference CNN')
    split = np.load(SOURCE/'medium/split.npy', mmap_mode='r')
    if len(ix)!=rc['train_rows'] or len(np.unique(ix))!=len(ix) or not np.all(split[ix]==0):
        raise RuntimeError('Invalid train IDs/partition')
    if sha(base.PUBLIC)!=rc['public_sha256']:
        raise RuntimeError('Public encoder checkpoint mismatch')
    protocol = dict(kind=kind, arm=arm, seed=815, threads=threads,
        source='medium', train_rows=len(ix), cap=30000,
        train_indices_sha256=sha(ixfile), train_manifest_sha256=sha(SOURCE/'medium/manifest.json'),
        data_manifest_sha256=sha(SOURCE/'data/manifest.json'),
        train_ids_sha256=hashlib.sha256(np.asarray(np.load(SOURCE/'medium/id.npy',mmap_mode='r')[ix]).tobytes()).hexdigest(),
        reference_run=ref.name, reference_training_stage_seconds=done['elapsed_seconds'],
        classes=meta['classes'], public_sha256=sha(base.PUBLIC) if kind=='frozen_linear' else None,
        prior_population=tm['train_support'], sample_prior=[1/C]*C,
        calibration_probe_sha256=sha(SOURCE/'data/calibration_probe.npy'),
        selection_probe_sha256=sha(SOURCE/'data/selection_probe.npy'),
        test_indices_sha256=sha(SOURCE/'data/test_indices.npy'),
        input='first30 SIZE/DIR, optionally log1p(IPT) for trees or public IPT embedding for CNN; no extra fields',
        selection='same probe calibrated natural Macro-F1; then same full class/length calibration choices',
        budget_rule='linear:48000 updates,batch128,same sampled rows; tree:400 rounds maximum and reference CNN training-stage wall ceiling',
        wall_budget_caveat='CPU tree and MPS CNN use different hardware; equal wall limits are not equal FLOPs/energy',
        historical_test_exposure=True, test_used_for_new_selection=False,
        versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, platform=platform.platform()))
    dump(run/'protocol.json', protocol)
    (run/'source').mkdir(exist_ok=True)
    shutil.copy2(__file__, run/'source/baselines.py')
    for name in ['core.py','fit_bias.py','tree_baseline.py','evaluate.py','bundle_predict.py']:
        shutil.copy2(SOURCE/name, run/'source'/name)
    return run, protocol, ix


@torch.inference_mode()
def extract(model, x, ix, output, device, batch=1024):
    started=time.monotonic()
    out=np.lib.format.open_memmap(output,mode='w+',dtype='f4',shape=(len(ix),448))
    for start in range(0,len(ix),batch):
        xx=torch.as_tensor(np.array(x[ix[start:start+batch]],dtype='f4'),device=device)
        zz=model.features(xx).cpu().numpy()
        if not np.isfinite(zz).all(): raise RuntimeError('Nonfinite embedding')
        out[start:start+len(zz)]=zz
        if start and start%(batch*256)==0:
            print('EMBED',output.name,start,len(ix),round(time.monotonic()-started,1),flush=True)
    out.flush()
    return out, time.monotonic()-started


@torch.inference_mode()
def head_logits(head, embedding, batch=8192):
    return np.concatenate([head(torch.from_numpy(np.array(embedding[s:s+batch]))).numpy()
                           for s in range(0,len(embedding),batch)])


def train_linear(arm, device, threads):
    base.setup(threads)
    run, cfg, ix = initialize('frozen_linear',arm,threads)
    started=time.monotonic(); cache=run/'cache'; cache.mkdir()
    tx=np.load(SOURCE/'medium/X.npy',mmap_mode='r')
    ty=np.load(SOURCE/'medium/y.npy',mmap_mode='r')
    y=np.array(ty[ix],dtype='i8'); d=data()
    ci=np.load(SOURCE/'data/calibration_probe.npy'); vi=np.load(SOURCE/'data/selection_probe.npy')
    encoder=make_encoder(arm,device); before=state_hash(encoder.backbone)
    ex,te=extract(encoder,tx,ix,cache/'train_embeddings.npy',device)
    ce,tc=extract(encoder,d['X'],ci,cache/'calibration_embeddings.npy',device)
    ve,tv=extract(encoder,d['X'],vi,cache/'selection_embeddings.npy',device)
    # CPU head avoids 48k small accelerator dispatches; the input encoder is frozen.
    head=encoder.head.cpu(); encoder.backbone.cpu()
    if device=='mps': torch.mps.empty_cache()
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=.01)
    rng=np.random.default_rng(815); sampler=np.full(C,1/C)
    class_rows=[np.flatnonzero(y==c) for c in range(C)]
    prior=np.asarray(cfg['prior_population'],dtype='f8');prior/=prior.sum()
    orderhash=hashlib.sha256(); history=[]; best=-1; opt_start=time.monotonic()
    cfg.update(steps=48000,batch=128,lr=.001,optimizer='AdamW weight_decay .01',
        learning_rate='warmup500 then cosine to1%',encoder_feature_dim=448,
        encoder_device=device,head_device='cpu',batchnorm='frozen running statistics and affine',
        encoder_state_before=before,trainable_parameters=sum(p.numel() for p in head.parameters()),
        total_parameters=sum(p.numel() for p in encoder.parameters()))
    dump(run/'protocol.json',cfg)
    for step in range(1,48001):
        classes=rng.choice(C,128,p=sampler);uniform=rng.random(128)
        rows=np.array([class_rows[c][min(int(u*len(class_rows[c])),len(class_rows[c])-1)] for c,u in zip(classes,uniform)])
        orderhash.update(ix[rows].tobytes())
        lr=.001*min(1,step/500)*(.01+.99*(1+math.cos(math.pi*step/48000))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(torch.from_numpy(np.array(ex[rows]))),torch.from_numpy(y[rows]))
        loss.backward(); nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
        if step%4000==0:
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            print('LINEAR_TRAIN',arm,step,round(float(loss.detach()),4),round(time.monotonic()-started,1),flush=True)
        if step%12000==0:
            cal=head_logits(head,ce);val=head_logits(head,ve)
            corr=base.calibration(cal,np.array(d['y'][ci]),prior,sampler)
            score=metric(d['y'][vi],(val+np.array(corr['bias'])).argmax(1))
            record=dict(step=step,selection_f1=score['macro_f1'],calibration=corr,elapsed_seconds=time.monotonic()-started)
            history.append(record);dump(run/'history.json',history)
            if score['macro_f1']>best:
                best=score['macro_f1']
                torch.save(dict(state=encoder.state_dict(),step=step,arm=arm),run/'best.pt')
                dump(run/'best_metrics.json',record)
            print('LINEAR_SELECTION',arm,step,100*score['macro_f1'],flush=True)
    after=state_hash(encoder.backbone)
    expected=read(SOURCE/'runs'/cfg['reference_run']/'complete.json')['batch_order_sha256']
    if before!=after or orderhash.hexdigest()!=expected:
        raise RuntimeError('Frozen state or paired sampling contract failed')
    dump(run/'complete.json',dict(elapsed_seconds=time.monotonic()-started,
        embedding_seconds=te+tc+tv,head_training_and_probe_seconds=time.monotonic()-opt_start,
        completed_steps=48000,batch_order_sha256=orderhash.hexdigest(),
        encoder_unchanged=True,encoder_state_sha256=after,checkpoint_sha256=sha(run/'best.pt'),test_accessed=False))
    print('LINEAR_COMPLETE',arm,flush=True)


def train_tree(arm,threads):
    import lightgbm as lgb
    base.setup(1)
    run,cfg,ix=initialize('lightgbm',arm,threads)
    started=time.monotonic(); d=data()
    x=features(np.load(SOURCE/'medium/X.npy',mmap_mode='r')[ix],arm)
    y=np.array(np.load(SOURCE/'medium/y.npy',mmap_mode='r')[ix]);counts=np.bincount(y,minlength=C)
    ci=np.load(SOURCE/'data/calibration_probe.npy');vi=np.load(SOURCE/'data/selection_probe.npy')
    cx=features(d['X'][ci],arm);vx=features(d['X'][vi],arm)
    prior=np.asarray(cfg['prior_population'],dtype='f8');prior/=prior.sum()
    pars=dict(objective='multiclass',num_class=C,learning_rate=.06,num_leaves=31,max_bin=255,
              min_data_in_leaf=30,lambda_l2=1.,feature_fraction=.9,verbosity=-1,
              num_threads=threads,seed=815,force_col_wise=True,deterministic=True)
    cfg.update(parameters=pars,lightgbm_version=lgb.__version__,max_rounds=400,
        selection_rounds=[100,200,300,400],wall_limit_seconds=cfg['reference_training_stage_seconds'],
        class_weighting='N/(53*class_count), matches class-uniform neural objective in expectation')
    dump(run/'protocol.json',cfg)
    ds=lgb.Dataset(x,label=y,weight=(len(y)/(C*counts[y])).astype('f4'),free_raw_data=False)
    ds.construct(); prepare_seconds=time.monotonic()-started
    model=lgb.Booster(params=pars,train_set=ds);best=-1;history=[];fit_seconds=0.;prediction_seconds=0.
    for step in range(1,401):
        t=time.monotonic();model.update();fit_seconds+=time.monotonic()-t
        elapsed=time.monotonic()-started
        at_limit=elapsed>=cfg['wall_limit_seconds']
        if step%20==0:
            model.save_model(str(run/'last.txt'))
            dump(run/'progress.json',dict(round=step,elapsed_seconds=elapsed,fit_seconds=fit_seconds))
            print('TREE_TRAIN',arm,step,round(elapsed,1),flush=True)
        if step%100==0 or at_limit:
            t=time.monotonic()
            cal=model.predict(cx,raw_score=True,num_threads=threads).astype('f4')
            val=model.predict(vx,raw_score=True,num_threads=threads).astype('f4')
            corr=base.calibration(cal,d['y'][ci],prior,np.full(C,1/C))
            score=metric(d['y'][vi],(val+np.asarray(corr['bias'])).argmax(1))
            prediction_seconds+=time.monotonic()-t
            record=dict(step=step,selection_f1=score['macro_f1'],calibration=corr,
                        elapsed_seconds=time.monotonic()-started)
            history.append(record);dump(run/'history.json',history)
            if score['macro_f1']>best:
                best=score['macro_f1'];model.save_model(str(run/'best.txt'))
                dump(run/'best_metrics.json',record)
            print('TREE_SELECTION',arm,step,100*score['macro_f1'],flush=True)
            if at_limit or time.monotonic()-started>=cfg['wall_limit_seconds']:break
    model.save_model(str(run/'last.txt'))
    dump(run/'complete.json',dict(completed_rounds=step,selected_round=read(run/'best_metrics.json')['step'],
        elapsed_seconds=time.monotonic()-started,prepare_seconds=prepare_seconds,
        boosting_seconds=fit_seconds,probe_prediction_calibration_seconds=prediction_seconds,
        ceiling_seconds=cfg['wall_limit_seconds'],
        budget_overrun_seconds=max(0,time.monotonic()-started-cfg['wall_limit_seconds']),
        overrun_reason='finish one boosting round and score the boundary checkpoint',
        checkpoint_sha256=sha(run/'best.txt'),test_accessed=False))
    print('TREE_COMPLETE',arm,flush=True)


class Predictor:
    def __init__(self,run,device='cpu',threads=2,bias=True):
        self.run=Path(run);self.cfg=read(self.run/'protocol.json');self.device=device;self.threads=threads
        base.setup(threads)
        if self.cfg['kind']=='lightgbm':
            import lightgbm as lgb
            self.model=lgb.Booster(model_file=str(self.run/'best.txt'))
        else:
            self.model=base.Classifier(815,self.cfg['arm'],'linear','scratch','frozen')
            self.model.load_state_dict(torch.load(self.run/'best.pt',map_location='cpu',weights_only=True)['state'])
            self.model.to(device).eval()
        self.bias=read(self.run/'selected_bias.json') if bias else None

    @torch.inference_mode()
    def logits(self,x):
        if self.cfg['kind']=='lightgbm':
            return self.model.predict(features(x,self.cfg['arm']),raw_score=True,num_threads=self.threads).astype('f4')
        return self.model(torch.as_tensor(x,device=self.device)).cpu().numpy()

    def predict(self,x):
        x=CNNPredictor.canonical(x)
        z=self.logits(x)
        return corrected_predictions(z,self.bias,x,np.arange(len(x))) if self.bias else z.argmax(1)


def split_logits(run,split,device,threads):
    out=run/f'full_{split}';out.mkdir(exist_ok=True)
    path=out/'logits.npy'; ix=indices(split);ckhash=sha(checkpoint(run))
    if (out/'cache.json').exists():
        meta=read(out/'cache.json')
        if meta['checkpoint_sha256']!=ckhash or meta['indices_sha256']!=sha(SOURCE/'data'/f'{split}_indices.npy'):
            raise RuntimeError('Stale prediction cache')
        return np.load(path,mmap_mode='r')
    if split=='test':
        frozen=read(run/'frozen_selection.json')
        if frozen['checkpoint_sha256']!=ckhash or frozen['bias_sha256']!=sha(run/'selected_bias.json'):
            raise RuntimeError('Test model differs from frozen choice')
    d=data();model=Predictor(run,device,threads,bias=False);started=time.monotonic()
    batch=20000 if model.cfg['kind']=='lightgbm' else 1024
    result=np.lib.format.open_memmap(path,mode='w+',dtype='f4',shape=(len(ix),C))
    for start in range(0,len(ix),batch):
        x=np.array(d['X'][ix[start:start+batch]],dtype='f4')
        z=model.logits(x)
        if not np.isfinite(z).all():raise RuntimeError('Nonfinite logits')
        result[start:start+len(z)]=z
        if start and start%(batch*10)==0:
            print('INFER',run.name,split,start,len(ix),round(time.monotonic()-started,1),flush=True)
    result.flush()
    dump(out/'cache.json',dict(checkpoint_sha256=ckhash,indices_sha256=sha(SOURCE/'data'/f'{split}_indices.npy'),
        rows=len(ix),elapsed_seconds=time.monotonic()-started,device=device,threads=threads))
    return result


def calibrate(run,device,threads):
    base.setup(threads);run=Path(run)
    if (run/'frozen_selection.json').exists():raise RuntimeError('Already frozen')
    if not (run/'complete.json').exists():raise RuntimeError('Training is not complete')
    t=time.monotonic();d=data();ci=indices('calibration');vi=indices('selection')
    cy=np.array(d['y'][ci]);vy=np.array(d['y'][vi])
    cal=split_logits(run,'calibration',device,threads);val=split_logits(run,'selection',device,threads)
    cfg=read(run/'protocol.json');prior=np.asarray(cfg['prior_population'],dtype='f8');prior/=prior.sum()
    priorfit=base.calibration(cal,cy,prior,np.full(C,1/C));start=np.array(priorfit['bias'])
    fitted,trace=fit(cal,cy,start)
    old=read(run/'best_metrics.json')['calibration']['bias']
    candidates=[('raw',np.zeros(C)),('probe_prior',np.asarray(old)),('full_prior',start)]
    candidates += [(f'class_shrink{s}',start+s*(fitted-start)) for s in [.25,.5,.75,1.]]
    records=[]
    for name,b in candidates:
        records.append(dict(method=name,bias=b.tolist(),selection_f1=metric(vy,(val+b).argmax(1))['macro_f1']))
    selected=max(records,key=lambda r:r['selection_f1']);initial=np.array(selected['bias'])
    dump(run/'class_selection.json',dict(priorfit=priorfit,trace=trace,candidates=records,selected=selected))
    print('CLASS_BIAS',run.name,selected['method'],selected['selection_f1'],flush=True)
    bounds=[8,16,29]
    cg=np.searchsorted(bounds,(d['X'][ci,1]!=0).sum(1),side='left')
    vg=np.searchsorted(bounds,(d['X'][vi,1]!=0).sum(1),side='left')
    biases=np.tile(initial,(4,1));cp=(cal+initial).argmax(1);ltrace=[]
    for group in range(4):
        keep=cg==group;outside=~keep
        fixed=np.bincount(cy[outside].astype('i8')*C+cp[outside],minlength=C*C).reshape(C,C)
        b,h=fit(cal[keep],cy[keep],initial,fixed_cm=fixed)
        biases[group]=b;cp[keep]=(cal[keep]+b).argmax(1)
        ltrace.append(dict(group=group,rows=int(keep.sum()),trace=h))
    lrecords=[]
    for shrink in [0.,.25,.5,.75,1.]:
        b=initial[None]+shrink*(biases-initial[None])
        lrecords.append(dict(method=f'length_shrink{shrink}',shrink=shrink,bias=b.tolist(),
            length_boundaries=bounds,selection_f1=metric(vy,(val+b[vg]).argmax(1))['macro_f1']))
    best=max([selected,*lrecords],key=lambda r:r['selection_f1'])
    dump(run/'length_selection.json',dict(trace=ltrace,candidates=lrecords))
    dump(run/'selected_bias.json',dict(**best,fitted_on='calibration',selected_on='selection'))
    freeze=dict(created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        run=run.name,checkpoint_sha256=sha(checkpoint(run)),bias_sha256=sha(run/'selected_bias.json'),
        protocol_sha256=sha(run/'protocol.json'),source_data_manifest_sha256=sha(SOURCE/'data/manifest.json'),
        test_indices_sha256=sha(SOURCE/'data/test_indices.npy'),test_not_scored_for_this_run=True,
        historical_test_previously_seen=True,selection_f1=best['selection_f1'],method=best['method'],
        elapsed_seconds=time.monotonic()-t)
    dump(run/'frozen_selection.json',freeze)
    print('FROZEN',run.name,best['method'],100*best['selection_f1'],flush=True)


def evaluate(run,device,threads):
    run=Path(run);fr=read(run/'frozen_selection.json');d=data();ix=indices('test')
    for key,path in [('source_data_manifest_sha256',SOURCE/'data/manifest.json'),
                     ('test_indices_sha256',SOURCE/'data/test_indices.npy'),('protocol_sha256',run/'protocol.json')]:
        if fr[key]!=sha(path):raise RuntimeError('Frozen evaluation contract mismatch')
    z=split_logits(run,'test',device,threads);b=read(run/'selected_bias.json')
    y=np.array(d['y'][ix]);month=np.array(d['month'][ix]);cfg=read(run/'protocol.json')
    prior=np.asarray(cfg['prior_population'],dtype='f8');prior/=prior.sum()
    configs={'raw':dict(bias=[0.]*C),
             'common_prior':dict(bias=(np.log(prior)-np.log(np.full(C,1/C))).tolist()),'selected':b}
    rows=[]
    for name,bias in configs.items():
        out=run/'full_test'/name;out.mkdir(exist_ok=True)
        pred=corrected_predictions(z,bias,d['X'],ix)
        np.save(out/'predictions.npy',pred.astype('i2'))
        m=export(out,y,pred,month,cfg['classes'])
        rows.append(dict(decision=name,macro_f1_pct=100*m['macro_f1'],accuracy_pct=100*m['accuracy']))
    dump(run/'evaluation.json',dict(freeze_sha256=sha(run/'frozen_selection.json'),rows=len(ix),
        ordered_test_ids_sha256=hashlib.sha256(np.asarray(d['id'][ix]).tobytes()).hexdigest(),
        ordered_test_labels_sha256=hashlib.sha256(y.tobytes()).hexdigest(),scores=rows,
        interpretation='Retrospective comparison on existing same-corpus test, single seed'))
    print('TEST',run.name,json.dumps(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train_tree','train_linear','calibrate','evaluate','pipeline'])
    p.add_argument('--arm',choices=['no_ipt','with_ipt'])
    p.add_argument('--kind',choices=['lightgbm','frozen_linear'])
    p.add_argument('--run',type=Path)
    p.add_argument('--device',default='mps',choices=['cpu','mps'])
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.action=='train_tree':train_tree(a.arm,a.threads)
    elif a.action=='train_linear':train_linear(a.arm,a.device,a.threads)
    elif a.action=='calibrate':calibrate(a.run,a.device,a.threads)
    elif a.action=='evaluate':evaluate(a.run,a.device,a.threads)
    else:
        run=HERE/'runs'/f'{a.kind}_{a.arm}_s815'
        if not (run/'complete.json').exists():
            (train_tree(a.arm,a.threads) if a.kind=='lightgbm' else train_linear(a.arm,a.device,a.threads))
        if not (run/'frozen_selection.json').exists():calibrate(run,a.device,a.threads)
        if not (run/'evaluation.json').exists():evaluate(run,a.device,a.threads)


if __name__=='__main__':main()
