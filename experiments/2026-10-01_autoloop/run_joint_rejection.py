"""One fixed product of knownness and calibrated class confidence; no refitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import student_width4
import generalization_lab as g
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app


def joint_score(knownness, confidence):
    knownness, confidence = map(np.asarray, [knownness, confidence])
    if knownness.ndim != 1 or knownness.shape != confidence.shape:
        raise ValueError('Expected matching vectors')
    if any(not np.isfinite(x).all() or ((x < 0) | (x > 1)).any() for x in [knownness, confidence]):
        raise ValueError('Expected finite probability scores')
    return knownness.astype(np.float64) * confidence


def class_retention(y, pred, accepted, names):
    return {name:dict(rows=int((y == i).sum()), coverage=float(accepted[y == i].mean()),
        correct_and_accepted=float((accepted[y == i] & (pred[y == i] == i)).mean())) for i, name in enumerate(names)}


def main(root):
    root = root.resolve(); out = root/'joint_rejection'; out.mkdir(exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    prior = read(root/'frozen_rejector/summary.json'); assert prior['status'] == 'stage_complete'
    baseline = read(root/'scaled_open_set/summary.json'); assert baseline['status'] == 'stage_complete'
    val_path = root/'expanded/validation.npz'; val_sha = runner.legacy.digest(val_path)
    assert val_sha == prior['plan']['data_sha256']['validation']
    manifest = read(root/'rejector_data/data_manifest.json')
    plan = dict(rule='score = frozen_detector_known_probability * calibrated_classifier_max_probability',
        interpretation='Fixed ranking heuristic, not a calibrated joint probability. No exponent, weight or March threshold tuning.',
        candidates=[r['candidate']['label'] for r in prior['rows']],
        calibration='Original February4000 known samples; 10th percentile method=lower; accept score>=threshold',
        prior_summary_sha256=runner.legacy.digest(root/'frozen_rejector/summary.json'),
        baseline_summary_sha256=runner.legacy.digest(root/'scaled_open_set/summary.json'), validation_sha256=val_sha,
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__, runner.__file__, g.__file__, student_width4.__file__,
            Path(__file__).with_name('run_frozen_rejector.py'), Path(__file__).with_name('run_scaled_open_set.py')]},
        limitations=prior['plan']['limitations'])
    if (out/'plan.json').exists():
        assert read(out/'plan.json') == plan
    else:
        runner.atomic_json(out/'plan.json', plan)
    val = read_npz(val_path); rows = []
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with student_width4.enabled():
        for row in prior['rows']:
            candidate = row['candidate']; label = candidate['label']; directory = out/label; directory.mkdir(exist_ok=True)
            original = next(r for r in baseline['rows'] if r['candidate']['label'] == label)
            paths = {name:root/'frozen_rejector'/label/name for name in row['artifacts']}
            assert all(runner.legacy.digest(path) == row['artifacts'][name] for name, path in paths.items())
            detector = read_npz(paths['predictions.npz']); cal = read_npz(paths['calibration_predictions.npz'])
            msp_path = Path(candidate['run_dir'])/'generalization/open_set_202503/baseline_predictions.npz'
            assert runner.legacy.digest(msp_path) == original['results']['baseline']['predictions_sha256']
            msp = read_npz(msp_path)
            assert all(np.array_equal(msp[k], detector[k]) for k in ['id','y','pred'])
            assert all(np.array_equal(cal[k], val[k]) for k in ['id','y'])
            model, config, record = g.load_run(candidate['work'], candidate['run_dir'], 'cuda')
            assert record['checkpoint_sha256'] == candidate['checkpoint_sha256']
            logits = g.scores(model, val['X'], config, 'cuda'); del model
            assert np.array_equal(logits.argmax(1).numpy(), cal['pred'])
            val_msp = g.confidence(logits, original['calibration']['temperature'])
            assert float(np.quantile(val_msp, .1, method='lower')) == original['calibration']['rejection_threshold']
            validation_score = joint_score(cal['known_probability'], val_msp)
            threshold = float(np.quantile(validation_score, .1, method='lower'))
            score = joint_score(detector['known_probability'], msp['confidence'])
            accepted = score >= threshold; known = detector['y'] >= 0
            operating = g.rejection_curve(detector['y'], detector['pred'], score, [threshold])[0]
            breakdown = acceptance_by_app(detector['app'], detector['y'], score, threshold, manifest['app_names'])
            np.savez_compressed(directory/'predictions.npz', id=detector['id'], y=detector['y'], pred=detector['pred'], score=score, accepted=accepted)
            np.savez_compressed(directory/'calibration_predictions.npz', id=val['id'], y=val['y'], pred=cal['pred'],
                classifier_confidence=val_msp, detector_known_probability=cal['known_probability'], joint_score=validation_score)
            result = dict(candidate=label, operating=operating, breakdown=breakdown,
                calibration=dict(threshold=threshold, known_coverage=float((validation_score >= threshold).mean())),
                correct_and_accepted_known_rate=float((accepted[known] & (detector['pred'][known] == detector['y'][known])).mean()),
                class_retention=class_retention(detector['y'], detector['pred'], accepted, manifest['classes']),
                original_msp=dict(operating=original['operating'], breakdown=original['breakdown']),
                detector_only=dict(operating=row['operating'], breakdown=row['breakdown']),
                artifacts={p.name:runner.legacy.digest(p) for p in directory.glob('*.npz')})
            runner.atomic_json(directory/'result.json', result); rows.append(result)
            print('JOINT_REJECTION_RESULT', json.dumps(dict(candidate=label, operating=operating,
                named_unknown_accept=breakdown['named_unknown_apps']['accept_rate'],
                correct_and_accepted_known_rate=result['correct_and_accepted_known_rate'])), flush=True)
    runner.atomic_json(out/'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    print('JOINT_REJECTION_COMPLETE', len(rows), flush=True)


def self_check():
    np.testing.assert_allclose(joint_score([0., .5, 1.], [.7, .6, .8]), [0., .3, .8])
    for a, b in [([np.nan],[.5]), ([1.01],[.5]), ([[.5]], [[.5]]), ([.5], [.5,.6])]:
        try:
            joint_score(a,b)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid score accepted')
    result = class_retention(np.array([0,0,1]), np.array([0,1,1]), np.array([True,False,True]), ['a','b'])
    assert result['a']['coverage'] == result['a']['correct_and_accepted'] == .5
    print('PASS: fixed product, invalid inputs and class retention denominators')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path); parser.add_argument('--self-check', action='store_true')
    args=parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root:
        main(args.root)
    else:
        parser.error('--root required')
