"""Matched 1-second feature distillation with unchanged width4 inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
import runner
import student_lab as s
import student_width4
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_deadline_student_distillation import materialize, READ
from run_deadline_teacher_ensemble import candidates, evaluate_scores, HISTORICAL_SHA, EXCLUSIONS_SHA
from run_teacher_outlier_exposure import MONTH_HASHES
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def objective(model, x, y, negative, logits, features, config):
    representation=model.forward_features(x)
    known=runner.legacy.loss_fn(model.head(representation),y,logits,config['alpha'],config['tau'])
    outside=oe.uniform_loss(model(negative))
    feature=F.mse_loss(F.normalize(model.adapter(representation),dim=1),features) if config['feature_weight'] else known.new_zeros(())
    return known+config['oe_weight']*outside+config['feature_weight']*feature,known,outside,feature


def initialize(config, initial, device):
    torch.manual_seed(config['seed']);model=s.make_model(config).to(device)
    missing,unexpected=model.load_state_dict(initial,strict=False)
    assert set(missing)==({'adapter.weight'} if config['feature_weight'] else set()) and not unexpected
    return model


def train(work,config,initial,tensors,logits,features,identity,expected_initial,control_expected=None):
    out=runner.output_dir(work,config)
    if control_expected is None and (out/'metrics.json').exists():
        record=READ(out/'metrics.json')
        assert record['status']=='complete' and record['config']==config and record['source_hashes']==identity
        assert runner.legacy.digest(out/'best.pt')==record['checkpoint_sha256']
        return record
    assert not (out/'history.csv').exists(),'Incomplete fit needs explicit recovery'
    model=initialize(config,initial,'cuda');initial_hash=s.parameter_digest(model);initial_main=s.parameter_digest(model,adapter=False)
    assert initial_main==expected_initial
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    shuffle=torch.Generator().manual_seed(20261009);outside_rng=torch.Generator().manual_seed(20261010)
    tx,ty,vx,vy,negative=tensors;history=[];best=(-1.,float('-inf'));started=time.monotonic()
    if control_expected is None:out.mkdir(parents=True,exist_ok=True);runner.atomic_json(out/'config.json',config)
    for epoch in range(1,2 if control_expected is not None else 21):
        model.train();known_total=outside_total=feature_total=0.;order=torch.randperm(len(ty),generator=shuffle)
        for indexes in order.split(config['batch']):
            indexes=indexes.cuda();neg_indexes=torch.randint(len(negative),(len(indexes),),generator=outside_rng).cuda()
            loss,known,extra,feature=objective(model,tx[indexes],ty[indexes],negative[neg_indexes],logits[indexes],features[indexes],config)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite feature objective')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);optimizer.step()
            known_total+=float(known.detach())*len(indexes);outside_total+=float(extra.detach())*len(indexes);feature_total+=float(feature.detach())*len(indexes)
        val_logits=runner.logits(model,vx);metrics=runner.metrics(vy.cpu().numpy(),val_logits.argmax(1).numpy())
        ce=float(F.cross_entropy(val_logits,vy.cpu()));assert math.isfinite(ce)
        entry=dict(epoch=epoch,known_kd_loss=known_total/len(ty),outside_uniform_ce=outside_total/len(ty),feature_mse=feature_total/len(ty),val_f1=metrics['macro_f1'],val_ce=ce)
        print('FEATURE_STUDENT_EPOCH',json.dumps(dict(name=config['name'],**entry)),flush=True)
        if control_expected is not None:
            assert entry['val_f1']==control_expected['val_f1']
            for key in ['known_kd_loss','outside_uniform_ce','val_ce']:
                assert math.isclose(entry[key],control_expected[key],rel_tol=1e-6,abs_tol=1e-7),(key,entry[key],control_expected[key])
            print('FEATURE_CONTROL_REPLAY_MATCHED',flush=True)
            return dict(status='first_epoch_matches_completed_control',actual=entry,expected=control_expected,initial_main_sha256=initial_main)
        history.append(entry);key=(metrics['macro_f1'],-ce)
        if key>best:
            best=key;selected_epoch=epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        with (out/'history.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(entry));writer.writeheader();writer.writerows(history)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu'),strict=True)
    val_logits=runner.logits(model,vx);assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    record=dict(status='complete',config=config,selected_epoch=selected_epoch,epochs_run=20,
        val=runner.metrics(vy.cpu().numpy(),val_logits.argmax(1).numpy()),initial_sha256=initial_hash,initial_main_sha256=initial_main,
        checkpoint_sha256=runner.legacy.digest(out/'best.pt'),source_hashes=identity,
        inference_parameters=sum(p.numel() for n,p in model.named_parameters() if not n.startswith('adapter.')),
        training_parameters=sum(p.numel() for p in model.parameters()),optimization_seconds=time.monotonic()-started)
    np.savez_compressed(out/'validation_predictions.npz',y=vy.cpu().numpy(),pred=val_logits.argmax(1).numpy())
    runner.atomic_json(out/'metrics.json',record)
    print('FEATURE_STUDENT_TRAIN_COMPLETE',json.dumps(dict(name=config['name'],selected_epoch=selected_epoch,val_f1=record['val']['macro_f1'])),flush=True)
    return record


def main(root):
    root = root.resolve(); report = root/'deadline_feature_student'; work = report/'work'
    work.mkdir(parents=True, exist_ok=True)
    previous = READ(root/'deadline_student_distillation/summary.json')
    ensemble = READ(root/'deadline_teacher_ensemble/summary.json')
    assert previous['status'] == ensemble['status'] == 'stage_complete'
    reference = next(r for r in previous['rows'] if r['config']['name'] == 'Deadline_student_KD_new')
    initial_path = Path(previous['plan']['initial_checkpoint'])
    assert runner.legacy.digest(initial_path) == reference['config']['continuation_checkpoint_sha256']
    old_work = root/'deadline_student_distillation/work'
    for name in ['train_seed42.npz', 'validation.npz', 'january_rejector_train.npz', 'data_manifest.json']:
        source = old_work/name; target = work/name
        if name.endswith('.npz'):
            assert runner.legacy.digest(source) == previous['plan']['inputs'][name]['cropped_sha256']
        if target.exists(): assert runner.legacy.digest(target) == runner.legacy.digest(source)
        else: shutil.copyfile(source, target)
    manifest = READ(work/'data_manifest.json'); runner.legacy.CLASSES = manifest['classes']
    selected = candidates(root)[:1]
    assert [m['checkpoint_sha256'] for m in selected] == [m['checkpoint_sha256'] for m in ensemble['plan']['members'][:1]]
    hashes = {**MONTH_HASHES, '202410': HISTORICAL_SHA}; evaluation_inputs = {}
    for month, sha in hashes.items():
        source = root/f'evaluation/open_set_{month}.npz'; assert runner.legacy.digest(source) == sha
        evaluation_inputs[month] = materialize(source, report/f'evaluation/open_set_{month}_1000ms.npz')
    exclusions_path = root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    paths = [Path(__file__), Path(oe.__file__), Path(s.__file__), Path(s.teacher_lab.__file__), Path(g.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__),
        Path(__import__('run_deadline_student_distillation').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_one_second_input').__file__), Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), initial_path, exclusions_path,
        *[work/name for name in ['data_manifest.json', 'train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']],
        *[Path(m['run_dir'])/'best.pt' for m in selected]]
    identity = {str(p.relative_to(root)) if p.is_relative_to(root) else p.name: runner.legacy.digest(p) for p in paths}
    base = {k:v for k,v in reference['config'].items() if not k.startswith('teacher_')}
    base.update(continuation_driver_sha256=runner.legacy.digest(__file__))
    with student_width4.enabled():
        configs = [s.settings(dict(base, name=f'Deadline_student_feature{weight}', feature_weight=weight)) for weight in [10.,100.]]
    plan = dict(configs=configs, source_and_data_sha256=identity, evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path), teacher=ensemble['plan']['members'][0],
        baseline_run=reference['run_dir'], baseline_checkpoint_sha256=reference['record']['checkpoint_sha256'],
        protocol='Two20epoch width4 continuations: normalized448D adapter featureMSE weights10 and100 added to unchanged raw single-teacher logitKD+OE. Existing feature0 run reused only after matching its first epoch with the new loop.',
        targets='Same frozen seed42 deadline teacher, same cropped100000 January known inputs. Raw logits exactly hash-match the prior baseline; normalized teacher representations are training-only supervision.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='Only1000msFebruaryvalidation fits temperature and90%knownretentionthreshold, reused on March-May and October.',
        limitations=['Single-seed adaptive sameCESNET comparison; evaluation months already observed, not independent validation.',
            'Previously KD-trained initialization. Extra256x448 adapter used only during feature-supervised training; unused by the inference forward pass.',
            'Fixed featureweights10/100 decided before evaluation; report both, do not choose a model on monthly results.',
            ensemble['plan']['limitations'][1]])
    if (report/'plan.json').exists(): assert READ(report/'plan.json') == plan
    else: runner.atomic_json(report/'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    raw,val,tx,vx,ty,vy = runner.training_data(work,42,5000,'cuda')
    negative_data = read_npz(work/'january_rejector_train.npz'); mask = negative_data['y'] < 0
    assert len(raw['y']) == 100000 and len(val['y']) == 4000 and mask.sum() == 10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert np.char.startswith(negative_data['date'][mask],'202501').all()
    assert all(not np.intersect1d(negative_data['id'][mask], a['id']).size for a in [raw,val])
    negative = torch.from_numpy(runner.clip(negative_data['X'][mask])).cuda()
    negative_keys = input_keys(negative_data['X'][mask])
    member=selected[0]; run=Path(member['run_dir']); model,teacher_config,teacher_record=g.load_run(run.parents[2],run,'cuda')
    assert teacher_record['checkpoint_sha256']==member['checkpoint_sha256']
    model.requires_grad_(False); logits,features=s.teacher_targets(model,tx,features=True);del model
    logits_hash=hashlib.sha256(logits.cpu().numpy().astype('<f4').tobytes()).hexdigest()
    assert logits_hash==previous['targets']['new']['logits_sha256']
    assert features.shape==(100000,448) and not features.requires_grad
    torch.testing.assert_close(features.norm(dim=1),torch.ones(len(features),device='cuda'),atol=1e-5,rtol=1e-5)
    target_meta=dict(teacher_sha256=member['checkpoint_sha256'],logits_sha256=logits_hash,
        feature_sha256=hashlib.sha256(features.cpu().numpy().astype('<f4').tobytes()).hexdigest(),feature_shape=list(features.shape),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),features_cached_in_memory_only=True)
    assert target_meta['training_ids_sha256']==previous['targets']['new']['training_ids_sha256']
    np.savez_compressed(report/'target_probe.npz',id=raw['id'][:128],logits=logits[:128].cpu().numpy(),features=features[:128].cpu().numpy())
    target_meta['probe_sha256']=runner.legacy.digest(report/'target_probe.npz')
    runner.atomic_json(report/'targets.json',target_meta)
    print('FEATURE_STUDENT_TARGETS',json.dumps(target_meta),flush=True)
    initial = torch.load(initial_path,weights_only=True,map_location='cpu'); rows=[]; initial_hash=None
    names=READ(root/'evaluation/open_set_manifest.json')['app_names']
    with student_width4.enabled():
        control_config=s.settings(dict(base,name='Deadline_feature_control_replay',feature_weight=0.))
        history_path=Path(reference['run_dir'])/'history.csv'
        with history_path.open() as stream:expected={k:float(v) for k,v in next(csv.DictReader(stream)).items()}
        control=train(work,control_config,initial,(tx,ty,vx,vy,negative),logits,features,identity,reference['record']['initial_main_sha256'],expected)
        runner.atomic_json(report/'control_replay.json',control)
        for config in configs:
            runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
            record=train(work,config,initial,(tx,ty,vx,vy,negative),logits,features,identity,reference['record']['initial_main_sha256'])
            record['selection']=plan['checkpoint_selection']; out=runner.output_dir(work,config); runner.atomic_json(out/'metrics.json',record)
            initial_hash=record['initial_sha256'] if initial_hash is None else initial_hash
            assert record['initial_sha256']==initial_hash and record['initial_main_sha256']==reference['record']['initial_main_sha256']
            assert record['inference_parameters']==302612
            months={}; calibration=None
            for month in hashes:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',current=dict(model=config['name'],month=month),completed=len(rows)))
                path=report/f'evaluation/open_set_{month}_1000ms.npz'; data=read_npz(path)
                assert not np.intersect1d(data['id'],negative_data['id'][mask]).size
                result=g.evaluate(work,out,path,variants=['baseline'],save_predictions=True)
                directory=out/'generalization'/path.stem; cal=READ(directory/'calibration.json')
                if calibration is None: calibration=cal
                else: assert cal==calibration
                pred=read_npz(directory/'baseline_predictions.npz')
                assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
                masks={'all':np.ones(len(data['y']),bool),'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
                if month=='202410': masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
                groups=evaluate_scores(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                months[month]=dict(results=result,groups=groups)
                a=groups['all'];print('FEATURE_STUDENT_MONTH',json.dumps(dict(label=config['name'],month=month,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            rows.append(dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=rows))
    assert len(rows)==2
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('FEATURE_STUDENT_COMPLETE',2,flush=True)


def self_check():
    torch.set_num_threads(1)
    common=dict(architecture='width4',capacity_variant_sha256=student_width4.source_sha256(),model='M5',seed=42,alpha=.5,tau=2.,oe_weight=.1)
    with student_width4.enabled():
        plain=s.make_model(dict(common,feature_weight=0.));initial=plain.state_dict()
        adapted=initialize(dict(common,feature_weight=100.),initial,'cpu')
        assert s.parameter_digest(plain,adapter=False)==s.parameter_digest(adapted,adapter=False)
        x=torch.zeros(4,3,30);x[:,1,:8]=1;x[:,2,:8]=1200;x[:,0,1:8]=10
        y=torch.arange(4);logits=torch.arange(4*len(runner.legacy.CLASSES)).float().reshape(4,-1)/10
        features=F.normalize(torch.randn(4,448),dim=1)
        opts=[torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001) for m in [plain,adapted]]
        for _ in range(2):
            baseline=runner.legacy.loss_fn(plain(x),y,logits,.5,2.)+.1*oe.uniform_loss(plain(x.flip(0)))
            actual,*_=objective(adapted,x,y,x.flip(0),logits,features,dict(common,feature_weight=0.))
            torch.testing.assert_close(actual,baseline,rtol=0,atol=0)
            for model,opt,loss in zip([plain,adapted],opts,[baseline,actual]):opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            assert s.parameter_digest(plain,adapter=False)==s.parameter_digest(adapted,adapter=False)
        adapted.zero_grad(set_to_none=True);loss,_,_,feature=objective(adapted,x,y,x.flip(0),logits,features,dict(common,feature_weight=100.));loss.backward()
        assert feature>0 and adapted.adapter.weight.grad.abs().sum()>0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in adapted.parameters())
        assert sum(p.numel() for n,p in adapted.named_parameters() if not n.startswith('adapter.'))==sum(p.numel() for p in plain.parameters())
    print('PASS: feature0 exact loss and two optimizer-step parity; same inference initialization; feature gradients finite and adapter training-only')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
