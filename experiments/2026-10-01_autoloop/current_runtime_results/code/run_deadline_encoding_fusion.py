"""Fixed 1:1 probability fusion of paired clean and SIZE-augmented students."""
import argparse
from pathlib import Path
import numpy as np
import torch
import runner
import student_teacher_encoding as encoding
import generalization_lab as g
from run_deadline_encoding_order import ROLES, VARIANTS
from run_deadline_teacher_ensemble import READ, evaluate_scores, EXCLUSIONS_SHA
from run_frozen_rejector import read_npz
from run_monthly_open_set import input_keys


def fuse(left, right):
    if left.shape != right.shape or left.ndim != 2 or not len(left):
        raise ValueError('Expected two equally shaped nonempty probability matrices')
    for p in [left, right]:
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError('Invalid probabilities')
        np.testing.assert_allclose(p.sum(1), 1, rtol=1e-5, atol=1e-7)
    return (left.astype(np.float64) + right.astype(np.float64)) / 2


def local_path(root, path):
    return root / Path(path).relative_to('/content/quic_autoloop_20261001')


def candidates(root):
    studies = {role: READ(root / name / 'summary.json') for role, name in ROLES.items()}
    order = READ(root / 'deadline_encoding_order/summary.json')
    stress = READ(root / 'deadline_encoding_size_stress/summary.json')
    assert all(x['status'] == 'stage_complete' for x in [*studies.values(), order, stress])
    pairs = []
    for repeat in range(3):
        pair = []
        for role in ROLES:
            row = studies[role]['rows'][0] if repeat == 0 else next(x for x in order['rows'] if x['repeat'] == repeat and x['role'] == role)
            run = local_path(root, row['run_dir']); refs = {}
            assert runner.legacy.digest(run / 'best.pt') == row['record']['checkpoint_sha256']
            for month, variants in VARIANTS.items():
                refs[month] = {}
                for variant in variants:
                    if repeat == 0 and role == 'clean' and variant != 'baseline':
                        item = next(x for x in stress['rows'] if x['role'] == 'learned' and x['month'] == month and x['variant'] == variant)
                        path = local_path(root, item['predictions_path'])
                    else:
                        item = row['months'][month]['results'][variant]
                        path = run / f'generalization/open_set_{month}_1000ms/{variant}_predictions.npz'
                    refs[month][variant] = dict(path=str(path), sha256=item['predictions_sha256'])
            pair.append(dict(role=role, repeat=repeat, run_dir=str(run), checkpoint_sha256=row['record']['checkpoint_sha256'],
                calibration=row['calibration'], selected_epoch=row['record']['selected_epoch'], prediction_references=refs))
        pairs.append(pair)
    return pairs, studies['clean']['plan']['evaluation_inputs']


def main(root):
    root = root.resolve(); report = root / 'deadline_encoding_fusion'; report.mkdir(exist_ok=True)
    pairs, receipts = candidates(root)
    validation_path = root / 'deadline_encoding_student/work/validation.npz'
    negative_path = root / 'deadline_encoding_student/work/january_rejector_train.npz'
    assert runner.legacy.digest(validation_path) == '0eaae4fb8fb7402ad61e58082b4879a9a2c2aa15a3f0c3b5981c11fc3947a528'
    assert runner.legacy.digest(negative_path) == 'e0596209f43ebee8d85494570452e1915c28f76d20d705f13b814f441619f607'
    exclusions_path = root / 'deadline_teacher_ensemble/historical_exclusions.json'
    assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path)
    inputs = {}
    for month in VARIANTS:
        path = root / f'deadline_encoding_student/evaluation/open_set_{month}_1000ms.npz'
        assert runner.legacy.digest(path) == receipts[month]['cropped_sha256']
        inputs[month] = dict(path=str(path), **receipts[month])
    sources = [Path(__file__), Path(encoding.__file__), Path(g.__file__), Path(runner.__file__), Path(runner.legacy.__file__),
        Path(__import__('student_lab').__file__), Path(__import__('student_width4').__file__),
        Path(__import__('run_deadline_encoding_order').__file__), Path(__import__('run_deadline_teacher_ensemble').__file__),
        Path(__import__('run_monthly_open_set').__file__), Path(__import__('run_scaled_open_set').__file__),
        Path(__import__('analyze_matched_coverage').__file__), validation_path, negative_path, exclusions_path]
    for name in [*ROLES.values(), 'deadline_encoding_order', 'deadline_encoding_size_stress']:
        sources.append(root / name / 'summary.json')
    plan = dict(pairs=pairs, evaluation_inputs=inputs, variants=VARIANTS, new_fits=0, evaluations=30,
        fusion='Fixed equal mean of two softmax(logits/member originalFebruarytemperature) matrices, accumulated inFP64. No weight or member search.',
        calibration='No new temperature fit. Fused maximumprobability threshold at cleanFebruaryknownvalidation10thquantile(method=lower), fixed for allmonths/variants.',
        masks='Original cropped Januarynegativepattern exclusion shared across bothmembers/fusion/variants; October additionally excludes prior exactdevelopmentinputs.',
        parameter_count_per_member=355112, nominal_pair_parameters=710224, forward_passes_per_flow=2,
        limitations=['Sameinitialweights/data/augmentation across3samplingorders; notthreeindependentinitializations.',
            'Previouslyobserved CESNET months andsynthetic SIZEscaling; notindependentnetwork generalization.',
            'Matched90%retention is a diagnostic, not anoperating threshold chosen on evaluationlabels.',
            'Outsideapps exposed duringOE/pretraining. Masks do notexclude allsyntheticpatterns.',
            'Twoforwardpasses; no deploymentlatency claim withoutmeasurement.'],
        source_sha256={str(p.relative_to(root)) if p.is_relative_to(root) else p.name:runner.legacy.digest(p) for p in sources})
    if (report / 'plan.json').exists(): assert READ(report / 'plan.json') == plan
    else: runner.atomic_json(report / 'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    validation=read_npz(validation_path); negative=read_npz(negative_path)
    assert len(validation['y']) == 4000 and (validation['y'] >= 0).all()
    negative_keys=input_keys(negative['X'][negative['y'] < 0])
    manifest=READ(root/'evaluation/open_set_manifest.json'); rows=[]; calibrations=[]
    for repeat, pair in enumerate(pairs):
        models=[]; validation_probs=[]; checks=[]
        out=report/f'order{repeat}'; out.mkdir(exist_ok=True)
        with encoding.enabled():
            for member in pair:
                run=Path(member['run_dir']); model,config,record=g.load_run(run.parents[2],run,'cuda'); model.requires_grad_(False)
                assert record['checkpoint_sha256']==member['checkpoint_sha256'] and runner.legacy.CLASSES==manifest['classes']
                logits=g.scores(model,validation['X'],config,'cuda'); saved=read_npz(run/'validation_predictions.npz')
                assert np.array_equal(saved['y'],validation['y']) and np.array_equal(saved['pred'],logits.argmax(1).numpy())
                probs=(logits/member['calibration']['temperature']).softmax(1).numpy()
                error=abs(float(np.quantile(probs.max(1),.1,method='lower'))-member['calibration']['rejection_threshold']); assert error<=1e-7
                checks.append(dict(role=member['role'],exact_argmax=True,threshold_absolute_error=error))
                validation_probs.append(probs); models.append((model,config))
        combined=fuse(*validation_probs); threshold=float(np.quantile(combined.max(1),.1,method='lower'))
        validation_file=out/'validation_predictions.npz'
        np.savez_compressed(validation_file,id=validation['id'],y=validation['y'],probabilities=combined,member_probabilities=np.asarray(validation_probs))
        calibration=dict(repeat=repeat,threshold=threshold,known_retention=float((combined.max(1)>=threshold).mean()),
            macro_f1=runner.metrics(validation['y'],combined.argmax(1))['macro_f1'],member_checks=checks,
            predictions_sha256=runner.legacy.digest(validation_file))
        runner.atomic_json(out/'calibration.json',calibration); calibrations.append(calibration)
        print('ENCODING_FUSION_CALIBRATION',repeat,calibration,flush=True)
        for month, variants in VARIANTS.items():
            data=read_npz(inputs[month]['path']); assert len(data['id'])==len(np.unique(data['id']))==200000
            assert np.char.startswith(data['date'],month).all()
            assert all(not np.intersect1d(data['id'],a['id']).size for a in [validation,negative])
            masks={'all':np.ones(len(data['id']),bool),'without_original_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
            if month=='202410':masks['without_prior_exact_development_inputs']=~np.isin(data['id'],exclusions['matched_ids'])
            directory=out/month; directory.mkdir(exist_ok=True)
            for variant in variants:
                runner.atomic_json(report/'progress.json',dict(status='evaluating',repeat=repeat,month=month,variant=variant,completed=len(rows)))
                record_path=directory/f'{variant}.json'; prediction_path=directory/f'{variant}_predictions.npz'
                if record_path.exists():
                    result=READ(record_path); assert runner.legacy.digest(prediction_path)==result['predictions_sha256']
                else:
                    probabilities=[]; members=[]; predictions=[]
                    for member,(model,config) in zip(pair,models):
                        logits=g.scores(model,data['X'],config,'cuda',variant); probs=(logits/member['calibration']['temperature']).softmax(1).numpy()
                        pred=probs.argmax(1); confidence=probs.max(1); ref=member['prediction_references'][month][variant]
                        assert runner.legacy.digest(ref['path'])==ref['sha256']; saved=read_npz(ref['path'])
                        assert all(np.array_equal(saved[k],data[k]) for k in ['id','y']) and np.array_equal(saved['pred'],pred)
                        np.testing.assert_allclose(saved['confidence'],confidence,atol=1e-7,rtol=1e-6)
                        members.append(dict(role=member['role'],reference_sha256=ref['sha256'],exact_argmax_replay=True,
                            max_confidence_error=float(np.max(np.abs(saved['confidence']-confidence))),
                            groups=evaluate_scores(data,pred,confidence,member['calibration']['rejection_threshold'],manifest['app_names'],masks)))
                        probabilities.append(probs); predictions.append(pred)
                    mean=fuse(*probabilities); pred=mean.argmax(1); confidence=mean.max(1)
                    disagreement=predictions[0]!=predictions[1]
                    np.savez_compressed(prediction_path,id=data['id'],y=data['y'],pred=pred.astype(np.int16),confidence=confidence,member_disagreement=disagreement)
                    result=dict(repeat=repeat,month=month,variant=variant,members=members,
                        groups=evaluate_scores(data,pred,confidence,threshold,manifest['app_names'],masks),
                        disagreement_known=float(disagreement[data['y']>=0].mean()),
                        predictions_path=str(prediction_path),predictions_sha256=runner.legacy.digest(prediction_path))
                    runner.atomic_json(record_path,result)
                rows.append(result); a=result['groups']['all']
                print('ENCODING_FUSION_RESULT',repeat,month,variant,dict(f1=a['metrics']['natural']['macro_f1'],named_far=a['breakdown']['named_unknown_apps']['accept_rate']),flush=True)
                runner.atomic_json(report/'summary.json',dict(status='running',plan=plan,calibrations=calibrations,rows=rows))
        del models
    assert len(rows)==30 and len(calibrations)==3
    runner.atomic_json(report/'summary.json',dict(status='stage_complete',plan=plan,calibrations=calibrations,rows=rows))
    runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=30))
    print('ENCODING_FUSION_COMPLETE',30,flush=True)


def self_check():
    p=np.array([[.9,.1],[.2,.8]],np.float32);q=np.array([[.3,.7],[.8,.2]],np.float32)
    np.testing.assert_allclose(fuse(p,q),[[.6,.4],[.5,.5]],rtol=1e-7)
    assert np.array_equal(fuse(p,p),p) and np.array_equal(fuse(p,q),fuse(q,p))
    for bad in [q[:1],q[:0],np.full_like(q,np.nan),np.full_like(q,-1),np.full_like(q,2),np.zeros_like(q)]:
        try:fuse(p,bad)
        except (ValueError,AssertionError):pass
        else:raise AssertionError('Invalid probabilities accepted')
    pairs,_=candidates(Path(__file__).resolve().parent/'current_runtime_results')
    assert len(pairs)==3 and all([m['role'] for m in pair]==['clean','joint'] for pair in pairs)
    assert len({m['checkpoint_sha256'] for pair in pairs for m in pair})==6
    print('PASS: equal FP64 fusion, identity/symmetry, invalid matrices rejected, six selected checkpoint anchors. Full A100member replay required.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root or --self-check required')
