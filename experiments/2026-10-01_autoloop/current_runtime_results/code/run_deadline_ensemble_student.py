"""Matched width4 KD from calibrated seed42 or the fixed three-teacher ensemble."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import torch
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


def log_mean_probability(calibrated_logits):
    values = torch.stack(calibrated_logits)
    assert values.ndim == 3 and len(values) in [1, 3] and torch.isfinite(values).all()
    # Preserve the evaluated probability ensemble; KD then softens this distribution at tau=2.
    return torch.logsumexp(values.log_softmax(-1), dim=0) - math.log(len(values))


def main(root):
    root = root.resolve(); report = root/'deadline_ensemble_student'; work = report/'work'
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
    selected = candidates(root)
    assert [m['checkpoint_sha256'] for m in selected] == [m['checkpoint_sha256'] for m in ensemble['plan']['members']]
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
        configs = [s.settings(dict(base, name='Deadline_student_'+role, target_role=role))
                   for role in ['KD_calibrated_single', 'KD_calibrated_ensemble']]
    plan = dict(configs=configs, source_and_data_sha256=identity, evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path), members=ensemble['plan']['members'],
        protocol='Two matched20epoch width4 continuations: calibrated seed42 versus equal-weight calibrated seed42/43/44. Same initial checkpoint, January100k known+10k outside, AdamW3e-4,batch128,OE0.1,alpha0.5,tau2; unchanged training helper and RNGs.',
        targets='Log of mean softmax(logits/memberFebruaryTemperature) at tau1; existing KD loss applies softmax(logTarget/tau2). Single control uses the identical formula with only seed42. No teacher-confidence rejection on training rows.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='Matching1000msFebruaryvalidation only; temperatureand90%knownretentionthreshold reusedacross four cohorts.',
        limitations=ensemble['plan']['limitations'][:2]+['Single-seed student continuation from previously KD-trained initialization; not training from scratch.',
            'Both new arms use calibrated teachers; compare them directly. Earlier uncalibrated KD is contextual, not the matched control.',
            'Same student inference architecture; no three-teacher cost at student deployment. Training targets require three teachers.'])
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
    negative_keys = input_keys(negative_data['X'][mask]); calibrated = []; target_members = []; val_calibrated = []
    expected_path = root/'deadline_teacher_ensemble/validation_predictions.npz'
    assert runner.legacy.digest(expected_path) == ensemble['validation_predictions_sha256']
    expected = read_npz(expected_path)
    assert all(np.array_equal(expected[k], val[k]) for k in ['id','y'])
    for index,member in enumerate(selected):
        run = Path(member['run_dir']); model,config,record = g.load_run(run.parents[2],run,'cuda')
        assert record['checkpoint_sha256'] == member['checkpoint_sha256']
        model.requires_grad_(False); logits,_ = s.teacher_targets(model,tx)
        val_logits,_ = s.teacher_targets(model,vx); del model
        val_calibrated.append(val_logits/member['calibration']['temperature'])
        np.testing.assert_allclose(val_calibrated[-1].softmax(1).cpu().numpy(),expected['member_probabilities'][index],atol=1e-6,rtol=1e-5)
        calibrated.append(logits / member['calibration']['temperature'])
        target_members.append(dict(seed=member['seed'],logits_sha256=hashlib.sha256(logits.cpu().numpy().astype('<f4').tobytes()).hexdigest()))
    targets = dict(KD_calibrated_single=log_mean_probability(calibrated[:1]),
                   KD_calibrated_ensemble=log_mean_probability(calibrated))
    np.testing.assert_allclose(log_mean_probability(val_calibrated).softmax(1).cpu().numpy(),expected['ensemble_probabilities'],atol=1e-6,rtol=1e-5)
    target_path = report/'training_targets.npz'
    np.savez_compressed(target_path, id=raw['id'], y=raw['y'], **{k:v.cpu().numpy() for k,v in targets.items()})
    target_meta = dict(members=target_members, npz_sha256=runner.legacy.digest(target_path),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest())
    runner.atomic_json(report/'targets.json',target_meta)
    print('ENSEMBLE_STUDENT_TARGETS',json.dumps(target_meta),flush=True)
    initial = torch.load(initial_path,weights_only=True,map_location='cpu'); rows=[]; initial_hash=None
    names=READ(root/'evaluation/open_set_manifest.json')['app_names']
    with student_width4.enabled():
        for config in configs:
            runner.atomic_json(report/'progress.json',dict(status='training',current=config['name'],completed=len(rows)))
            record=oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets[config['target_role']],identity)
            record['selection']=plan['checkpoint_selection']; out=runner.output_dir(work,config); runner.atomic_json(out/'metrics.json',record)
            initial_hash=record['initial_sha256'] if initial_hash is None else initial_hash
            assert record['initial_sha256']==initial_hash==reference['record']['initial_sha256']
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
                a=groups['all'];print('ENSEMBLE_STUDENT_MONTH',json.dumps(dict(label=config['name'],month=month,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            rows.append(dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months))
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=rows))
    assert len(rows)==2
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=2))
    print('ENSEMBLE_STUDENT_COMPLETE',2,flush=True)


def self_check():
    a=torch.tensor([[2.,-1.,0.],[0.,1.,2.]]); b=torch.tensor([[-2.,1.,0.],[1.,2.,0.]])
    target=log_mean_probability([a,a,b]); expected=(2*a.softmax(1)+b.softmax(1))/3
    torch.testing.assert_close(target.softmax(1),expected)
    torch.testing.assert_close(log_mean_probability([a,a,a]),log_mean_probability([a]))
    x=torch.tensor([[.1,.2,.3],[1.,-1.,0.]],requires_grad=True); y=torch.tensor([1,0])
    for temperature in [1.,1.075]:
        direct=runner.legacy.loss_fn(x,y,a/temperature,.5,2.)
        actual=runner.legacy.loss_fn(x,y,log_mean_probability([a/temperature]),.5,2.)
        torch.testing.assert_close(actual,direct)
        torch.testing.assert_close(torch.autograd.grad(actual,x,retain_graph=True)[0],torch.autograd.grad(direct,x,retain_graph=True)[0])
    softened=expected.sqrt();softened/=softened.sum(1,keepdim=True)
    torch.testing.assert_close((target/2).softmax(1),softened)
    print('PASS: probability ensemble, identical-member invariance, calibrated single loss/gradient equivalence, tau2 softening')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
