"""Matched knownSIZE25 student, adding fixed25% negative SIZE augmentation."""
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
from run_deadline_student_distillation import READ
from run_deadline_teacher_ensemble import evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys
from run_size_augmentation import scale_flows
from run_one_second_input import crop


def negative_mixture(data):
    indexes = np.flatnonzero(data['y'] < 0)
    assert len(indexes) >= 4 and len(indexes) % 4 == 0
    factors = np.random.default_rng(20261001).uniform(.95,1.05,len(indexes)).astype(np.float32)
    selected = np.random.default_rng(20261002).permutation(len(indexes))[:len(indexes)//4]
    mask = np.zeros(len(data['y']),bool); mask[indexes[selected]] = True
    changed = dict(data, X=data['X'].copy())
    changed['X'][indexes[selected]] = scale_flows(data['X'][indexes[selected]],factors[selected])
    assert np.array_equal(changed['X'][:,:2],data['X'][:,:2])
    assert np.array_equal(changed['X'][~mask],data['X'][~mask])
    assert all(np.array_equal(changed[k],data[k]) for k in data if k != 'X')
    receipt = dict(negative_rows=len(indexes),selected_augmented_rows=int(mask.sum()),
        changed_rows=int(np.any(changed['X']!=data['X'],axis=(1,2)).sum()),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        factors_sha256=hashlib.sha256(factors.astype('<f4').tobytes()).hexdigest(),
        selection='Uniform25%ofnegative rows, no replacement; one fixed factor per selectedflow; repeated every epoch.',
        factor_seed=20261001,mask_seed=20261002,interval=[.95,1.05],
        preserved_ids_labels_dates=True,unchanged_time_direction_window=True)
    return changed, receipt


def main(root):
    root = root.resolve(); report = root/'deadline_encoding_joint_mix25'; work = report/'work'
    work.mkdir(parents=True, exist_ok=True)
    previous = READ(root/'deadline_encoding_mix25/summary.json')
    stress = READ(root/'deadline_encoding_size_stress/summary.json')
    assert previous['status'] == stress['status'] == 'stage_complete'
    reference = previous['rows'][0]; old_work = root/'deadline_encoding_mix25/work'
    initial_path = Path(previous['plan']['initial_checkpoint'])
    assert runner.legacy.digest(initial_path) == reference['config']['continuation_checkpoint_sha256']
    prior_manifest = READ(old_work/'data_manifest.json')
    for name in ['train_seed42.npz','validation.npz']:
        source = old_work/name; target = work/name
        assert runner.legacy.digest(source) == prior_manifest['artifacts'][name]
        if target.exists(): assert runner.legacy.digest(target) == runner.legacy.digest(source)
        else: shutil.copyfile(source,target)
    negative_source = old_work/'january_rejector_train.npz'
    assert runner.legacy.digest(negative_source) == prior_manifest['artifacts'][negative_source.name]
    original_negatives = read_npz(negative_source)
    augmented_negatives, negative_verification = negative_mixture(original_negatives)
    assert negative_verification['negative_rows']==10000 and negative_verification['selected_augmented_rows']==2500
    negative_target = work/'january_rejector_train.npz'
    if negative_target.exists():
        cached=read_npz(negative_target)
        assert set(cached)==set(augmented_negatives) and all(np.array_equal(cached[k],v) for k,v in augmented_negatives.items())
    else: np.savez_compressed(negative_target,**augmented_negatives)
    verification = prior_manifest['augmentation']
    inputs = dict(known_cropped_sha256=prior_manifest['artifacts']['train_seed42.npz'],
        negative_original_cropped_sha256=runner.legacy.digest(negative_source),
        negative_augmented_cropped_sha256=runner.legacy.digest(negative_target))
    manifest = dict(classes=prior_manifest['classes'],codes=prior_manifest['codes'],deadline_ms=1000,
        artifacts={name:runner.legacy.digest(work/name) for name in ['train_seed42.npz','validation.npz','january_rejector_train.npz']},
        known_augmentation=verification,negative_augmentation=negative_verification,
        protocol='Reuse knownSIZE25/cleanvalidation byte-for-byte. Replace25%of Januarynegativepool by fixed rawSIZE jitter, after1sec crop beforeclipping. Same rowIDs/counts and training draws.')
    if (work/'data_manifest.json').exists(): assert READ(work/'data_manifest.json') == manifest
    else: runner.atomic_json(work/'data_manifest.json', manifest)
    runner.legacy.CLASSES = manifest['classes']
    member = previous['plan']['teacher']; teacher_run = Path(member['run_dir'])
    assert runner.legacy.digest(teacher_run/'best.pt') == member['checkpoint_sha256']
    evaluation_inputs = {}
    for month, receipt in previous['plan']['evaluation_inputs'].items():
        path = root/f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        assert runner.legacy.digest(path) == receipt['cropped_sha256']
        evaluation_inputs[month] = dict(receipt, path=str(path))
    exclusions_path = root/'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    paths = [Path(__file__), Path(oe.__file__), Path(s.__file__), Path(s.teacher_lab.__file__), Path(g.__file__),
        Path(runner.__file__), Path(runner.legacy.__file__), Path(student_width4.__file__), Path(encoding.__file__),
        Path(__import__('run_deadline_student_distillation').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_one_second_input').__file__), Path(__import__('run_monthly_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), Path(__import__('run_scaled_size_mixture').__file__),
        Path(__import__('run_size_augmentation').__file__), initial_path, teacher_run/'best.pt', exclusions_path,
        negative_source, old_work/'train_seed42.npz', old_work/'validation.npz', old_work/'data_manifest.json',
        *[work/name for name in ['data_manifest.json', 'train_seed42.npz', 'validation.npz', 'january_rejector_train.npz']]]
    identity = {str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in paths}
    for key, sha in identity.items():
        if key in previous['plan']['source_and_data_sha256']:
            assert sha == previous['plan']['source_and_data_sha256'][key], 'Changed shared dependency: '+key
    with encoding.enabled():
        config = s.settings(dict(reference['config'], name='Deadline_student_encoding_joint_mix25',
            continuation_driver_sha256=runner.legacy.digest(__file__), known_size_augmentation='fixed_mix25', negative_size_augmentation='fixed_mix25'))
    plan = dict(configs=[config], source_and_data_sha256=identity, inputs=inputs, evaluation_inputs=evaluation_inputs,
        initial_checkpoint=str(initial_path), teacher=member, baseline_run=reference['run_dir'],
        baseline_checkpoint_sha256=reference['record']['checkpoint_sha256'], augmentation=verification, negative_augmentation=negative_verification,
        protocol='One matched20epoch continuation versus known-onlySIZE25. Same initial weights, frozen tables, knowninputs/teacherlogits, optimizer, known/negative sampling and cleanvalidation. Only25%of unique negativepool rows receive fixed SIZE jitter; no extra rows or steps.',
        checkpoint_selection=previous['plan']['checkpoint_selection'],
        calibration='CleanFebruary only; temperature and90%knownretention threshold fixed across allvariants/months.',
        evaluations={'202503':['baseline','size0.95','size1.05'], '202504':['baseline','size0.95','size1.05'], '202505':['baseline','size0.95','size1.05'], '202410':['baseline']},
        cpu='Unchanged architecture; reuse prior timing, no new benchmark.',
        limitations=['Single seed; repeatedly observed sameCESNET months and synthetic label-preserving SIZE assumptions, not independent deployment evidence.',
            'Fixed augmentation reused every epoch; rounding may leave selected rows unchanged.',
            'Filtered groups use original negativepatterns for paired masks; new synthetic negativepatterns are not additionally excluded.',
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
    negative_keys = input_keys(original_negatives['X'][negative_mask])
    teacher, _, _ = g.load_run(teacher_run.parents[2],teacher_run,'cuda'); teacher.requires_grad_(False)
    targets, _ = s.teacher_targets(teacher,tx); frozen_encoding = encoding.teacher_state(teacher)
    target_meta = dict(teacher_sha256=member['checkpoint_sha256'],shape=list(targets.shape),
        logits_sha256=hashlib.sha256(targets.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
        training_ids_sha256=hashlib.sha256(raw['id'].astype('<u4').tobytes()).hexdigest(),
        encoding_tensors={k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy().tobytes()).hexdigest()) for k,v in frozen_encoding.items()})
    assert target_meta['training_ids_sha256'] == previous['targets']['training_ids_sha256']
    assert target_meta['encoding_tensors'] == previous['targets']['encoding_tensors']
    assert target_meta['logits_sha256'] == previous['targets']['logits_sha256']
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
        print('ENCODING_JOINT_MIX25_INITIAL_AGREEMENT',json.dumps(dict(known=verification,negative=negative_verification,exact_teacher_targets=True)),flush=True)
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
                print('ENCODING_JOINT_MIX25_RESULT',json.dumps(dict(month=month,variant=variant,f1=a['metrics']['natural']['macro_f1'],known_retention=a['operating']['known_coverage'],named_far=a['breakdown']['named_unknown_apps']['accept_rate'])),flush=True)
            months[month] = dict(results=result,groups=groups)
            row = dict(config=config,record=record,run_dir=str(out),calibration=calibration,months=months)
            runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,targets=target_meta,rows=[row]))
    assert completed == 10
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,targets=target_meta,rows=[row]))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',fits=1,evaluations=completed))
    print('ENCODING_JOINT_MIX25_COMPLETE',completed,flush=True)


def self_check():
    x=np.zeros((12,3,30),np.int32);x[:,0,:3]=[0,1000,1];x[:,1,:3]=[1,-1,1];x[:,2,:3]=[500,1200,900]
    raw=dict(X=x,id=np.arange(12,dtype=np.uint32),y=np.array([0,-1,-1,1,-1,-1,2,-1,-1,3,-1,-1]),date=np.array(['20250101']*12))
    original=x.copy();mixed,receipt=negative_mixture(raw)
    assert receipt['selected_augmented_rows']==receipt['changed_rows']==2
    changed=np.any(mixed['X']!=raw['X'],axis=(1,2))
    assert (raw['y'][changed]<0).all() and np.array_equal(raw['X'],original)
    assert all(np.array_equal(raw[k],mixed[k]) for k in ['id','y','date'])
    assert np.array_equal(mixed['X'][:,:2],raw['X'][:,:2])
    cropped=dict(raw,X=crop(raw['X'])[0]);after_crop,again=negative_mixture(cropped)
    assert np.array_equal(crop(mixed['X'])[0],after_crop['X']) and receipt['mask_sha256']==again['mask_sha256']
    repeated,repeat_receipt=negative_mixture(raw)
    assert receipt==repeat_receipt and np.array_equal(mixed['X'],repeated['X'])
    print('PASS: exactly25%onlynegatives; preservedIDs/labels/dates/timing/direction/source; deterministic factors/mask and crop/scale commutation')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path); parser.add_argument('--self-check',action='store_true'); args=parser.parse_args()
    if args.self_check: self_check()
    elif args.root: main(args.root)
    else: parser.error('--root or --self-check required')
