"""Equal-weight calibrated-probability ensemble of the three fixed deadline teachers."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import runner
import generalization_lab as g
from run_one_second_input import crop
from run_frozen_rejector import read_npz
from run_monthly_open_set import summarize, input_keys
from run_teacher_outlier_exposure import MONTH_HASHES
from analyze_matched_coverage import matched_retention, TARGETS

READ = lambda p: json.loads(Path(p).read_text())
ANCHORS = {42:'150dfa7755058ae3fbaa80c6d429f61580c617ea290dbd3eaf77ffe2cb85075e',
    43:'75ccc8218b98adc9328ea2ca5a9610aed28f3c3a7b1c2d0bf49d7a5a500452ad',
    44:'71fb4f177c29395cd1d9fea78842867bb0c36dceb0b23b2db878b95be74f5023'}
HISTORICAL_SHA = '8985f76ecefb1df47c998fe2c949af9134f4d1971cfb824b1de9efcc02d22c16'
EXCLUSIONS_SHA = '7d766a0a5f0c466a17ecfc952d9fbca59ffb762aec283f65723f0053b01689cc'
VALIDATION_SHA = '4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844'
NAME = 'Deadline_teacher_1000ms'


def average_probabilities(values):
    probabilities = np.asarray(values)
    assert probabilities.ndim == 3 and probabilities.shape[0] == 3
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(2), 1, rtol=1e-5, atol=1e-7)
    return probabilities.mean(0, dtype=np.float64)


def candidates(root):
    first = READ(root / 'deadline_teacher_adaptation/summary.json')
    extra = READ(root / 'deadline_teacher_seed_confirmation/summary.json')
    assert first['status'] == extra['status'] == 'stage_complete'
    selected = []
    for seed in ANCHORS:
        study = first if seed == 42 else extra['seeds'][str(seed)]
        row = next(r for r in study['training'] if r['config']['name'] == NAME)
        calibration = next(r['calibration'] for r in study['rows'] if r['label'] == NAME and r['input_mode'] == '1000ms')
        assert row['record']['checkpoint_sha256'] == ANCHORS[seed] and row['config']['seed'] == seed
        run = root / Path(row['run_dir']).relative_to('/content/quic_autoloop_20261001')
        selected.append(dict(seed=seed, run_dir=str(run), checkpoint_sha256=ANCHORS[seed],
            selected_epoch=row['record']['selected_epoch'], parameters=row['record']['parameters'], calibration=calibration,
            monthly_records={r['month']:r for r in study['rows'] if r['label'] == NAME and r['input_mode'] == '1000ms'}))
    return selected


def evaluate_scores(data, pred, score, threshold, names, masks):
    groups = {}
    for group, mask in masks.items():
        y = data['y'][mask]; app = data['app'][mask]; known = y >= 0
        named = (~known) & ~np.isin(app, [0,51,52]); relevant = known | named
        entry = summarize(data, pred, score, threshold, names, mask)
        entry['named_auroc'] = float(roc_auc_score(known[relevant],score[mask][relevant]))
        entry['matched'] = [matched_retention(y,pred[mask],score[mask],app,q) for q in TARGETS]
        groups[group] = entry
    return groups


def main(root):
    root = root.resolve(); report = root / 'deadline_teacher_ensemble'; report.mkdir(exist_ok=True)
    selected = candidates(root); hashes = {**MONTH_HASHES, '202410':HISTORICAL_SHA}
    exclusions_path = report / 'historical_exclusions.json'; assert runner.legacy.digest(exclusions_path) == EXCLUSIONS_SHA
    exclusions = READ(exclusions_path); assert exclusions['cohort_sha256'] == HISTORICAL_SHA
    validation_path = Path(selected[0]['run_dir']).parents[2] / 'validation.npz'
    assert runner.legacy.digest(validation_path) == VALIDATION_SHA
    plan = dict(members=[{k:v for k,v in c.items() if k != 'monthly_records'} for c in selected],
        weights=[1/3]*3, fusion='Mean of member softmax(logits / previously-fitted February temperature), accumulated in float64.',
        calibration='No additional ensemble temperature fitting. Ensemble maximum mean probability threshold at February10th quantile(method=lower).',
        selection='Allthree completed improveddeadline teachers, fixed equalweights; no member/weight/threshold selection on evaluation cohorts.',
        validation_sha256=VALIDATION_SHA, evaluation_sha256=hashes, historical_exclusions_sha256=EXCLUSIONS_SHA,
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__, runner.__file__, g.__file__,
            __import__('run_one_second_input').__file__, __import__('run_monthly_open_set').__file__, __import__('analyze_matched_coverage').__file__]},
        timing='Synchronized A100 batch1024 forward elapsed time; excludes loading, capture and packet waiting; not single-flow deployment latency.',
        limitations=['SameCESNETnetwork, repeatedly observed months, sharedpretraining/negativepool/validation; not independent generalization.',
            exclusions['limitation'], 'Three-model ensemble requires three classifier forwards per flow; no new training.'])
    if (report / 'plan.json').exists(): assert READ(report / 'plan.json') == plan
    else: runner.atomic_json(report / 'plan.json', plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    validation = read_npz(validation_path); validation['X'] = crop(validation['X'])[0]
    manifest = READ(root / 'evaluation/open_set_manifest.json'); names = manifest['app_names']
    models, validation_probabilities = [], []
    for candidate in selected:
        run = Path(candidate['run_dir']); model, config, record = g.load_run(run.parents[2],run,'cuda')
        assert record['checkpoint_sha256'] == candidate['checkpoint_sha256'] and runner.legacy.CLASSES == manifest['classes']
        model.requires_grad_(False); logits = g.scores(model,validation['X'],config,'cuda')
        expected = read_npz(run / 'validation_predictions.npz')
        assert np.array_equal(expected['y'],validation['y']) and np.array_equal(expected['pred'],logits.argmax(1).numpy())
        probs = (logits / candidate['calibration']['temperature']).softmax(1).numpy()
        assert float(np.quantile(probs.max(1),.1,method='lower')) == candidate['calibration']['rejection_threshold']
        validation_probabilities.append(probs); models.append((model,config))
    mean_validation = average_probabilities(validation_probabilities)
    threshold = float(np.quantile(mean_validation.max(1),.1,method='lower'))
    calibration = dict(threshold=threshold, target_known_retention=.9,
        achieved_known_retention=float((mean_validation.max(1)>=threshold).mean()),
        validation_macro_f1=runner.metrics(validation['y'],mean_validation.argmax(1))['macro_f1'],
        validation_nll=float(-np.log(np.maximum(mean_validation[np.arange(len(validation['y'])),validation['y']],1e-300)).mean()))
    np.savez_compressed(report / 'validation_predictions.npz', id=validation['id'], y=validation['y'],
        ensemble_probabilities=mean_validation, member_probabilities=np.asarray(validation_probabilities))
    print('ENSEMBLE_CALIBRATION',json.dumps(calibration),flush=True)
    negative_path = root / 'rejector_data/january_rejector_train.npz'
    assert runner.legacy.digest(negative_path) == '34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    negatives = read_npz(negative_path); negative_keys = input_keys(crop(negatives['X'][negatives['y']<0])[0])
    rows = []
    for month, expected_sha in hashes.items():
        source = root / f'evaluation/open_set_{month}.npz'; assert runner.legacy.digest(source) == expected_sha
        data = read_npz(source); data['X'] = crop(data['X'])[0]
        assert len(data['id']) == len(np.unique(data['id'])) == 200000 and np.char.startswith(data['date'],month).all()
        assert not np.intersect1d(data['id'],validation['id']).size and not np.intersect1d(data['id'],negatives['id']).size
        masks = {'all':np.ones(len(data['id']),bool), 'without_exact_negative_training_inputs':~np.isin(input_keys(data['X']),negative_keys)}
        if month == '202410':
            prior_matches = np.isin(data['id'],exclusions['matched_ids']); assert prior_matches.sum() == 13551
            masks['without_prior_exact_development_inputs'] = ~prior_matches
        destination = report / month; destination.mkdir(exist_ok=True)
        members, probabilities, predictions, timings = [], [], [], []
        for candidate,(model,config) in zip(selected,models):
            seed = candidate['seed']; runner.atomic_json(report / 'progress.json',dict(status='running',month=month,seed=seed,completed_months=len(rows)))
            print('ENSEMBLE_MEMBER_START',month,seed,flush=True)
            torch.cuda.synchronize(); started = time.monotonic(); logits = g.scores(model,data['X'],config,'cuda'); torch.cuda.synchronize()
            timings.append(time.monotonic()-started)
            probs = (logits / candidate['calibration']['temperature']).softmax(1).numpy(); pred = probs.argmax(1); confidence = probs.max(1)
            if month != '202410':
                prefix = root / 'deadline_teacher_adaptation' / NAME / '1000ms' if seed == 42 else root / 'deadline_teacher_seed_confirmation' / f'seed{seed}' / NAME
                reference_path = prefix / month / 'predictions.npz'
                assert runner.legacy.digest(reference_path) == candidate['monthly_records'][month]['predictions_sha256']
                original = read_npz(reference_path)
                assert all(np.array_equal(original[k],data[k]) for k in ['id','y']) and np.array_equal(original['pred'],pred)
                np.testing.assert_allclose(original['confidence'],confidence,atol=1e-7,rtol=1e-6)
            else:
                np.savez_compressed(destination / f'member_seed{seed}_predictions.npz', id=data['id'], y=data['y'], pred=pred.astype(np.int16), confidence=confidence)
            members.append(dict(seed=seed, groups=evaluate_scores(data,pred,confidence,candidate['calibration']['rejection_threshold'],names,masks)))
            probabilities.append(probs); predictions.append(pred)
        fusion_started = time.monotonic(); mean_probability = average_probabilities(probabilities)
        pred = mean_probability.argmax(1); confidence = mean_probability.max(1); fusion_seconds = time.monotonic()-fusion_started
        disagreement = np.any(np.asarray(predictions) != predictions[0],axis=0)
        path = destination / 'ensemble_predictions.npz'
        np.savez_compressed(path,id=data['id'],y=data['y'],pred=pred.astype(np.int16),confidence=confidence,member_disagreement=disagreement)
        row = dict(month=month, data_sha256=expected_sha, members=members,
            ensemble=dict(groups=evaluate_scores(data,pred,confidence,threshold,names,masks)),
            disagreement_rate=float(disagreement.mean()), disagreement_known_rate=float(disagreement[data['y']>=0].mean()),
            member_forward_seconds=timings, ensemble_forward_seconds=sum(timings), fusion_seconds=fusion_seconds,
            artifacts={p.name:runner.legacy.digest(p) for p in destination.glob('*.npz')})
        runner.atomic_json(destination / 'metrics.json',row); rows.append(row)
        runner.atomic_json(report / 'summary.json',dict(status='running',plan=plan,calibration=calibration,rows=rows))
        a=row['ensemble']['groups']['all'];print('ENSEMBLE_MONTH',json.dumps(dict(month=month,f1=a['metrics']['natural']['macro_f1'],operating=a['operating'],
            named_far=a['breakdown']['named_unknown_apps']['accept_rate'],named_far_at90=a['matched'][2]['named_false_accept'],disagreement_known=row['disagreement_known_rate'])),flush=True)
    assert len(rows) == 4
    runner.atomic_json(report / 'summary.json',dict(status='stage_complete',plan=plan,calibration=calibration,rows=rows,
        validation_predictions_sha256=runner.legacy.digest(report/'validation_predictions.npz')))
    runner.atomic_json(report / 'progress.json',dict(status='stage_complete',completed_months=4))
    print('DEADLINE_ENSEMBLE_COMPLETE',4,flush=True)


def self_check():
    p=np.array([[.9,.1],[.2,.8]],np.float32);q=np.array([[.3,.7],[.8,.2]],np.float32)
    np.testing.assert_allclose(average_probabilities([p,p,q]),(2*p.astype(float)+q)/3)
    np.testing.assert_allclose(average_probabilities([p,p,p]),p)
    local=Path(__file__).resolve().parent; selected=candidates(local/'current_runtime_results')
    raw=crop(read_npz(local/'data/validation.npz')['X'][:128])[0]; probs=[]
    torch.set_num_threads(1)
    for candidate in selected:
        run=Path(candidate['run_dir']);model,config,_=g.load_run(run.parents[2],run,'cpu')
        logits=g.scores(model,raw,config,'cpu',batch=8)
        assert np.array_equal(logits.argmax(1).numpy(),read_npz(run/'validation_predictions.npz')['pred'][:128])
        probs.append((logits/candidate['calibration']['temperature']).softmax(1).numpy())
    combined=average_probabilities(probs);assert combined.shape==(128,20)
    print('PASS: equal-probability fusion, identical-member invariance, three checkpoint anchors and cropped validation predictions')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
