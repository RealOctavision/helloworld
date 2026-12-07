"""Paired teacher continuations retaining the frozen25% SIZE training mixture."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import runner
import teacher_lab as t
import generalization_lab as g
from student_lab import parameter_digest
from run_student_outlier_exposure import uniform_loss
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app
from run_monthly_open_set import HASHES, input_keys, summarize

READ=lambda p:json.loads(Path(p).read_text())
SHUFFLE_SEED, NEGATIVE_SEED, DROPOUT_SEED=20261019,20261020,20261021
MONTH_HASHES={'202503':'69029b5d76ae117997e84a22fd20763802be5f7bd5f30421d301f8cc09545203',**HASHES}


def negative_loss(model, x, step):
    # Preserve the known-input dropout RNG stream across paired arms.
    devices=[x.device.index] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        if x.is_cuda:torch.cuda.manual_seed(DROPOUT_SEED+step)
        else:torch.manual_seed(DROPOUT_SEED+step)
        return uniform_loss(model(x))


def train(work, config, initial, tensors, identity):
    out=runner.output_dir(work,config);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        r=READ(out/'metrics.json')
        assert r['status']=='complete' and r['config']==config and r['source_hashes']==identity
        assert r['checkpoint_sha256']==runner.legacy.digest(out/'best.pt')
        return r
    assert not (out/'history.csv').exists(),'Incomplete training: inspect before recovery'
    runner.atomic_json(out/'config.json',config)
    tx,ty,vx,vy,negative=tensors
    torch.manual_seed(config['seed']);model=t.make_model(config).cuda();model.load_state_dict(initial,strict=True)
    initial_hash=parameter_digest(model)
    buffers={k:v.clone() for k,v in model.named_buffers() if any(s in k for s in ['running_mean','running_var','num_batches_tracked'])}
    optimizer=t.optimizer_for(model,config)
    shuffle=torch.Generator().manual_seed(SHUFFLE_SEED);outside=torch.Generator().manual_seed(NEGATIVE_SEED)
    best,history,started,step=(-1.,float('-inf')),[],time.monotonic(),0
    for epoch in range(1,config['max_epochs']+1):
        model.train();known_total=outside_total=0.
        assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
        for indices in t._batches(torch.randperm(len(ty),generator=shuffle),config['batch']):
            indices=indices.cuda();known=F.cross_entropy(model(tx[indices]),ty[indices])
            if config['oe_weight']:
                neg_idx=torch.randint(len(negative),(len(indices),),generator=outside).cuda()
                extra=negative_loss(model,negative[neg_idx],step)
            else:extra=known.new_zeros(())
            loss=known+config['oe_weight']*extra
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite teacher objective')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();step+=1
            known_total+=float(known.detach())*len(indices);outside_total+=float(extra.detach())*len(indices)
        logits=runner.logits(model,vx);metrics=runner.metrics(vy.cpu().numpy(),logits.argmax(1).numpy())
        ce=float(F.cross_entropy(logits,vy.cpu()));assert math.isfinite(ce)
        key=(metrics['macro_f1'],-ce)
        history.append(dict(epoch=epoch,known_ce=known_total/len(ty),outside_uniform_ce=outside_total/len(ty),val_f1=key[0],val_ce=ce))
        if key>best:
            best,selected_epoch=key,epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        with (out/'history.csv').open('w',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        print('TEACHER_OE_EPOCH',json.dumps(dict(name=config['name'],**history[-1])),flush=True)
    assert all(torch.equal(v,dict(model.named_buffers())[k]) for k,v in buffers.items())
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu'),strict=True)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    logits=runner.logits(model,vx)
    r=dict(status='complete',config=config,selected_epoch=selected_epoch,epochs_run=len(history),
        val=runner.metrics(vy.cpu().numpy(),logits.argmax(1).numpy()),initial_sha256=initial_hash,
        checkpoint_sha256=runner.legacy.digest(out/'best.pt'),source_hashes=identity,
        parameters=sum(p.numel() for p in model.parameters()),optimization_seconds=time.monotonic()-started,
        bn_buffers_unchanged=True,known_examples_per_epoch=len(ty),extra_negative_unique_rows=len(negative) if config['oe_weight'] else 0,
        extra_negative_draws_per_epoch=len(ty) if config['oe_weight'] else 0,
        selection='Highest originalFebruary known macro-F1 among epochs1..20; CE tiebreak, no earlystop or evaluationselection')
    np.savez_compressed(out/'validation_predictions.npz',y=vy.cpu().numpy(),pred=logits.argmax(1).numpy())
    runner.atomic_json(out/'metrics.json',r)
    print('TEACHER_OE_TRAIN_COMPLETE',json.dumps(dict(name=config['name'],epoch=selected_epoch,f1=r['val']['macro_f1'])),flush=True)
    return r


def main(root):
    root=root.resolve();work=root/'scaled_size_mixture/seed42/mix25';report=root/'teacher_outlier_exposure';report.mkdir(exist_ok=True)
    prior=next(r for r in READ(root/'scaled_size_mixture/seed42/summary.json')['rows'] if r['role']=='mix25')
    checkpoint=Path(prior['run_dir'])/'best.pt';assert runner.legacy.digest(checkpoint)==prior['checkpoint_sha256']
    manifest=READ(work/'data_manifest.json');runner.legacy.CLASSES=manifest['classes']
    assert manifest['selected_augmented_rows']==25000 and manifest['changed_rows']==24796
    assert manifest['artifacts']['train_seed42.npz']=='04a5bab5394eda1ec3e19476fb9f0d178ccab870d2c22666df359b2aa5241033'
    negative_path=root/'rejector_data/january_rejector_train.npz'
    identity={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in
        [Path(__file__),Path(t.__file__),Path(g.__file__),Path(runner.__file__),Path(runner.legacy.__file__),
         Path(__import__('student_lab').__file__),Path(__import__('run_student_outlier_exposure').__file__),
         Path(__import__('run_monthly_open_set').__file__),Path(__import__('run_scaled_open_set').__file__),
         checkpoint,negative_path,work/'data_manifest.json',work/'train_seed42.npz',work/'validation.npz']}
    assert all(runner.legacy.digest(work/name)==sha for name,sha in manifest['artifacts'].items())
    assert runner.legacy.digest(negative_path)=='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    configs=[t.settings(dict(prior['config'],name='OE_teacher_'+role,lr=.0001,schedule='constant',max_epochs=20,patience=0,
        warmup_epochs=0.,oe_weight=weight,continuation_checkpoint_sha256=prior['checkpoint_sha256'])) for role,weight in [('control',0.),('uniform01',.1)]]
    assert all(c['bn_freeze'] and not c['bn_affine_freeze'] and c['freeze']=='none' and c['lr_mult']==1 and c['l2sp']==c['ldifs']==0 for c in configs)
    plan=dict(configs=configs,source_and_data_sha256=identity,initial_checkpoint=str(checkpoint),
        known_shuffle_seed=SHUFFLE_SEED,negative_sample_seed=NEGATIVE_SEED,negative_dropout_base_seed=DROPOUT_SEED,
        protocol='Paired20epoch constantLR1e-4 AdamWcontinuations; same25%SIZE-mixture100000knownrows, initialization, knownshuffle/dropout RNG. CE versusCE+0.1uniformnegativeCE;10000Januaryoutside rows.',
        checkpoint_selection='OriginalFebruary knownmacro-F1 epochs1..20,CEtiebreak; no evaluationselection',
        calibration='Fit eachselectedmodel temperature/90%retention only onoriginalFebruaryknownvalidation; reuse unchanged acrossMarchAprilMay',
        evaluation_hashes=MONTH_HASHES,method_reference='https://arxiv.org/html/1812.04606v3#S3',
        limitations=['Adaptivesingle-seedpilot, observedmonths, sameCESNETnetwork, artificial50/50prevalence.',
            'Outside-head categories exposed inJanuaryOE/publicpretraining, notgloballyunseenclasses.',
            'Sameknownpasses/optimizersteps; OEarmusesadditionalnegativecompute/labels. Notcompute/label-budgetmatched.',
            'SeparateRNGfornegativeforward preserves known-inputdropoutstream. BNbuffersfrozen, affineweightslearned.'])
    if (report/'plan.json').exists():assert READ(report/'plan.json')==plan
    else:runner.atomic_json(report/'plan.json',plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    raw,val,tx,vx,ty,vy=runner.training_data(work,42,5000,'cuda')
    negative_raw=read_npz(negative_path);outside=negative_raw['y']<0
    assert outside.sum()==10000 and np.char.startswith(negative_raw['date'][outside],'202501').all()
    assert all(not np.intersect1d(negative_raw['id'][outside],a['id']).size for a in [raw,val])
    negative=torch.from_numpy(runner.clip(negative_raw['X'][outside])).cuda()
    initial=torch.load(checkpoint,weights_only=True,map_location='cpu');rows=[];initial_hash=None
    for config in configs:
        runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
        record=train(work,config,initial,(tx,ty,vx,vy,negative),identity)
        initial_hash=record['initial_sha256'] if initial_hash is None else initial_hash
        assert record['initial_sha256']==initial_hash
        out=runner.output_dir(work,config);model,_,_=g.load_run(work,out,'cuda')
        february={v:runner.metrics(val['y'],g.scores(model,val['X'],config,'cuda',v).argmax(1).numpy()) for v in ['baseline','size0.95','size1.05']}
        assert february['baseline']['macro_f1']==record['val']['macro_f1'];del model
        months={};calibration=None
        for month,sha in MONTH_HASHES.items():
            runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month),completed=len(rows)))
            path=root/'evaluation'/f'open_set_{month}.npz';assert runner.legacy.digest(path)==sha
            data=read_npz(path)
            result=g.evaluate(work,out,path,variants=['baseline'],save_predictions=True)
            folder=out/'generalization'/path.stem;cal=READ(folder/'calibration.json')
            if calibration is None:calibration=cal
            else:assert cal==calibration
            pred=read_npz(folder/'baseline_predictions.npz');assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
            assert not np.intersect1d(data['id'],negative_raw['id'][outside]).size
            masks={'all':np.ones(len(data['id']),dtype=bool),'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),input_keys(negative_raw['X'][outside]))}
            names=READ(root/'evaluation/open_set_manifest.json')['app_names']
            months[month]=dict(results=result,groups={n:summarize(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,m) for n,m in masks.items()})
            a=months[month]['groups']['all']
            print('TEACHER_OE_MONTH',json.dumps(dict(name=config['name'],month=month,known_f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
        rows.append(dict(config=config,record=record,run_dir=str(out),february=february,calibration=calibration,months=months))
        runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,rows=rows))
    assert runner.legacy.digest(checkpoint)==prior['checkpoint_sha256']
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('TEACHER_OE_COMPLETE',2,flush=True)


def self_check():
    torch.set_num_threads(2)
    root=Path(__file__).parent;work=root/'current_runtime_results/scaled_size_mixture/seed42/mix25'
    model,config,_=g.load_run(work,work/'runs/seed42_n5000/Scaled_SIZE_mix25','cpu');model.train()
    raw=read_npz(root/'data/train_seed42.npz');neg=read_npz(root/'rejector_data/january_rejector_train.npz')
    x=torch.from_numpy(runner.clip(neg['X'][neg['y']<0][:8]));before=torch.get_rng_state().clone()
    loss=negative_loss(model,x,0);assert torch.equal(torch.get_rng_state(),before)
    loss=loss*.1+F.cross_entropy(model(torch.from_numpy(runner.clip(raw['X'][:8]))),torch.from_numpy(raw['y'][:8]))
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
    assert all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    print('PASS: realteacher/negativeexamples finitebackward, knownRNGpreserved, BNbuffersin evalmode')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--self-check',action='store_true');a=p.parse_args()
    if a.self_check:self_check()
    elif a.root:main(a.root)
    else:p.error('--root required')
