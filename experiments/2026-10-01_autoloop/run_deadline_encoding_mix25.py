"""Matched learned-embedding student with existing fixed25% known SIZE augmentation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import runner
import student_lab as s
import student_width4
import student_teacher_encoding as encoding
import generalization_lab as g
import run_student_outlier_exposure as oe
from run_deadline_student_distillation import materialize, READ
from run_deadline_teacher_ensemble import evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys
from run_scaled_size_mixture import mixture
from run_one_second_input import crop


def verify_mixture(raw, mixed, budget=5000):
    expected, mask = mixture(raw, budget)
    assert set(mixed) == set(expected)
    assert all(np.array_equal(mixed[k], v) for k, v in expected.items()), 'Existing mixture differs'
    clean_x, _ = crop(raw['X']); mixed_x, _ = crop(mixed['X'])
    assert np.array_equal(clean_x[:, :2], mixed_x[:, :2])
    assert np.array_equal(clean_x[~mask], mixed_x[~mask])
    return dict(selected_augmented_rows=int(mask.sum()),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        raw_changed_rows=int(np.any(raw['X'] != mixed['X'], axis=(1, 2)).sum()),
        cropped_changed_rows=int(np.any(clean_x != mixed_x, axis=(1, 2)).sum()),
        preserved_ids_labels_dates=True, unchanged_time_direction_window=True)


def main(root):
    root = root.resolve(); report = root/'deadline_encoding_mix25'; work = report/'work'
    work.mkdir(parents=True, exist_ok=True)
    previous = READ(root/'deadline_encoding_student/summary.json')
    stress = READ(root/'deadline_encoding_size_stress/summary.json')
    assert previous['status'] == stress['status'] == 'stage_complete'
    reference = previous['rows'][0]; old_work = root/'deadline_encoding_student/work'
    initial_path = Path(previous['plan']['initial_checkpoint'])
    assert runner.legacy.digest(initial_path) == reference['config']['continuation_checkpoint_sha256']
    mix_source = root/'scaled_size_mixture/seed42/mix25'
    source_manifest = READ(mix_source/'data_manifest.json')
    train_source = mix_source/'train_seed42.npz'; original_source = root/'expanded/train_seed42.npz'
    assert runner.legacy.digest(train_source) == source_manifest['artifacts']['train_seed42.npz'] == '04a5bab5394eda1ec3e19476fb9f0d178ccab870d2c22666df359b2aa5241033'
    assert runner.legacy.digest(original_source) == source_manifest['original_sha256'] == '98aaf386285f33474a346c537998f9650de673cf15e260164b982183504bb315'
    verification = verify_mixture(read_npz(original_source), read_npz(train_source))
    assert verification['selected_augmented_rows'] == source_manifest['selected_augmented_rows'] == 25000
    assert verification['mask_sha256'] == source_manifest['mask_sha256']
    assert verification['raw_changed_rows'] == source_manifest['changed_rows']
    inputs = {'train_seed42.npz': materialize(train_source, work/'train_seed42.npz')}
    prior_manifest = READ(old_work/'data_manifest.json')
    for name in ['validation.npz', 'january_rejector_train.npz']:
        source = old_work/name; target = work/name
        assert runner.legacy.digest(source) == prior_manifest['artifacts'][name]
        if target.exists(): assert runner.legacy.digest(target) == runner.legacy.digest(source)
        else: shutil.copyfile(source, target)
    manifest = dict(classes=prior_manifest['classes'], codes=prior_manifest['codes'], deadline_ms=1000,
        artifacts={name:runner.legacy.digest(work/name) for name in ['train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']},
        source_train_sha256=source_manifest['artifacts']['train_seed42.npz'], augmentation=verification,
        protocol='Existing fixed25%perclass known SIZE mixture, then1sec crop; same uniqueIDs. CleanFebruary validation and Januarynegativepool unchanged.')
    if (work/'data_manifest.json').exists(): assert READ(work/'data_manifest.json') == manifest
    else: runner.atomic_json(work/'data_manifest.json', manifest)
    runner.legacy.CLASSES = manifest['classes']
    member = previous['plan']['teacher']; teacher_run = Path(member['run_dir'])
    assert runner.legacy.digest(teacher_run/'best.pt') == member['checkpoint_sha256']
    evaluation_inputs = {}
    for month, receipt in previous['plan']['evaluation_inputs'].items():
        path = root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        assert runner.legacy.digest(path) == receipt['cropped_sha256']
        evaluation_inputs[month] = dict(path=str(path), **receipt)
    exclusions_path = root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    paths = [Path(__file__), Path(oe.__file__), Path(s.__file__), Path(s.teacher_lab.__file__), Path(g.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__), Path(encoding.__file__),
        Path(__import__('run_deadline_student_distillation').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_one_second_input').__file__), Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), Path(__import__('run_scaled_size_mixture').__file__),
        Path(__import__('run_size_augmentation').__file__), initial_path, teacher_run/'best.pt', exclusions_path,
        train_source, original_source, mix_source/'data_manifest.json',
        *[work/name for name in ['data_manifest.json', 'train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']]]
    identity = {str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    for key, sha in identity.items():
        if key in previous['plan']['source_and_data_sha256']:
            assert sha == previous['plan']['source_and_data_sha256'][key], 'Changed shared dependency: '+key
    with encoding.enabled():
        config = s.settings(dict(reference['config'], name='Deadline_student_encoding_mix25',
            continuation_driver_sha256=runner.legacy.digest(__file__), known_size_augmentation='fixed_mix25'))
    plan = dict(configs=[config], source_and_data_sha256=identity, inputs=inputs, evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path), teacher=member, baseline_run=reference['run_dir'],
        baseline_checkpoint_sha256=reference['record']['checkpoint_sha256'], augmentation=verification,
        protocol='One matched20epoch continuation. Same original initialization, frozen learned embeddings, trainer, optimizer, known IDs/order, negatives and clean validation. Only25%known inputs replaced by existing fixed SIZE-jitter version; teacher targets computed on these same augmented inputs. No extra rows or steps.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='CleanFebruary only; temperature and90%knownretention threshold fixed across allvariants/months.',
        evaluations={'202503':['baseline','size0.95','size1.05'], '202504':['baseline','size0.95','size1.05'], '202505':['baseline','size0.95','size1.05'], '202410':['baseline']},
        cpu='Unchanged architecture; reuse prior timing, no new benchmark.',
        limitations=['Single seed; repeatedly observed sameCESNET months and synthetic label-preserving SIZE assumptions, not independent deployment evidence.',
            'Fixed augmentation reused each epoch; 25000selected rows need not all change after rounding/cropping.',
            'Known-retention-matched thresholds are diagnostics, not operating thresholds selected for deployment.',
            'Outside apps may be exposed in pretraining/OE; filtered groups remove specified exact patterns only.'])
    if (report/'plan.json').exists(): assert READ(report/'plan.json') == plan
    else: runner.atomic_json(report/'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    raw, val, tx, vx, ty, vy = runner.training_data(work,42,5000,'cuda')
    negatives = read_npz(work/'january_rejector_train.npz'); negative_mask = negatives['y'] < 0
    assert len(raw['y']) == 100000 and len(val['y']) == 4000 and negative_mask.sum() == 10000
    assert np.char.startswith(raw['date'],'202501').all() and np.char.startswith(val['date'],'202502').all()
    assert all(not np.intersect1d(negatives['id'][negative_mask],a['id']).size for a in [raw,val])
    negative = torch.from_numpy(runner.clip(negatives['X'][negative_mask])).cuda()
    negative_keys = input_keys(negatives['X'][negative_mask])
    teacher, _, _ = g.load_run(teacher_run.parents[2],teacher_run,'cuda'); teacher.requires_grad_(False)
    targets, _ = s.teacher_targets(teacher,tx); frozen_encoding = encoding.teacher_state(teacher)
    target_meta = dict(teacher_sha256=member['checkpoint_sha256'],shape=list(targets.shape),
        logits_sha256=hashlib.sha256(targets.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),
        encoding_tensors={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in frozen_encoding.items()})
    assert target_meta['training_ids_sha256'] == previous['targets']['training_ids_sha256']
    assert target_meta['encoding_tensors'] == previous['targets']['encoding_tensors']
    assert target_meta['logits_sha256'] != previous['targets']['logits_sha256']
    runner.atomic_json(report/'targets.json',target_meta)
    original_initial = torch.load(initial_path,weights_only=True,map_location='cpu')
    initial = encoding.extend_state(original_initial,frozen_encoding)
    names = READ(root/'evaluation/open_set_manifest.json')['app_names']
    with encoding.enabled():
        old = s.make_model({k:v for k,v in reference['config'].items() if k not in ['input_encoding','encoding_variant_sha256']}).cuda()
        old.load_state_dict(original_initial,strict=True)
        new = s.make_model(config).cuda(); new.load_state_dict(initial,strict=True)
        assert s.parameter_digest(new) == reference['record']['initial_sha256']
        for x in [vx, tx[:128]]: assert torch.equal(runner.logits(old,x),runner.logits(new,x))
        encoding.verify_encoding(new,teacher,tx[:128]); del teacher,old,new
        runner.atomic_json(report/'initial_agreement.json',dict(validation_rows=4000,augmented_train_probe_rows=128,exact_logits=True,exact_initial_parameter_digest=True))
        print('ENCODING_MIX25_INITIAL_AGREEMENT',json.dumps(verification),flush=True)
        runner.atomic_json(report/'progress.json',dict(status='training',completed=0))
        record = oe.train(work,config,initial,(tx,ty,vx,vy,negative),targets,identity)
        assert record['initial_sha256'] == reference['record']['initial_sha256'] and record['inference_parameters'] == 355112
        out = runner.output_dir(work,config); stored = torch.load(out/'best.pt',weights_only=True,map_location='cpu')
        assert all(torch.equal(stored[k],v) for k,v in frozen_encoding.items()); del stored
        months = {}; calibration = None; completed = 0
        for month, variants in plan['evaluations'].items():
            runner.atomic_json(report/'progress.json',dict(status='evaluating',month=month,completed=completed))
            path = Path(evaluation_inputs[month]['path']); data = read_npz(path)
            assert not np.intersect1d(data['id'],negatives['id'][negative_mask]).size
            result = g.evaluate(work,out,path,variants=variants,save_predictions=True)
            directory = out/'generalization'/path.stem; cal = READ(directory/'calibration.json')
            if calibration is None: calibration = cal
            else: assert cal == calibration
            masks = {'all':np.ones(len(data['y']),bool), 'without_original_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
            if month == '202410': masks['without_prior_exact_development_inputs'] = ~np.isin(data['id'],exclusions['matched_ids'])
            groups = {}
            for variant in variants:
                pred = read_npz(directory/f'{variant}_predictions.npz')
                assert all(np.array_equal(pred[k],data[k]) for k in ['id','y'])
                groups[variant] = evaluate_scores(data,pred['pred'],pred['confidence'],cal['rejection_threshold'],names,masks)
                a = groups[variant]['all']; completed += 1
                print('ENCODING_MIX25_RESULT',json.dumps(dict(month=month,variant=variant,f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            months[month] = dict(results=result,groups=groups)
            row = dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months)
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=[row]))
    assert completed == 10
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=[row]))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',fits=1,evaluations=completed))
    print('ENCODING_MIX25_COMPLETE',completed,flush=True)


def self_check():
    x = np.zeros((8,3,30),np.int32); x[:,0,:3]=[0,1000,1]; x[:,1,:3]=[1,-1,1]; x[:,2,:3]=[500,1200,900]
    raw = dict(X=x,id=np.arange(8,dtype=np.uint32),y=np.repeat([0,1],4),date=np.array(['20250101']*8))
    mixed, mask = mixture(raw,4); verified = verify_mixture(raw,mixed,4)
    assert verified['selected_augmented_rows']==2 and verified['cropped_changed_rows']==2
    assert np.array_equal(raw['X'],x) and not crop(mixed['X'])[0][:,:,2:].any()
    for key in ['id','X']:
        bad = {k:v.copy() for k,v in mixed.items()}; bad[key].flat[0] += 1
        try: verify_mixture(raw,bad,4)
        except AssertionError: pass
        else: raise AssertionError('Changed augmentation accepted: '+key)
    print('PASS: fixedperclass mixture identity, preservedID/time/direction, unchanged clean rows and1sec boundary; corrupteddata rejected')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path); parser.add_argument('--self-check',action='store_true'); args=parser.parse_args()
    if args.self_check: self_check()
    elif args.root: main(args.root)
    else: parser.error('--root or --self-check required')
