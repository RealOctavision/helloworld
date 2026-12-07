"""Local diagnostic: fixed thresholds, with exact negative-training inputs excluded."""
import json
from pathlib import Path
import numpy as np
import runner
import generalization_lab as g
from run_frozen_rejector import read_npz
from run_scaled_open_set import acceptance_by_app

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'current_runtime_results'


def main():
    read = lambda p: json.loads(p.read_text())
    summary = read(RESULTS/'student_outlier_exposure/summary.json'); assert summary['status'] == 'stage_complete'
    original = next(r for r in read(RESULTS/'scaled_open_set/summary.json')['rows'] if r['candidate']['label'] == 'student_width4_kd_mix25')
    raw = read_npz(ROOT/'evaluation/open_set_202503.npz')
    overlap = read_npz(RESULTS/'student_outlier_exposure/input_overlap_mask.npz')
    assert np.array_equal(raw['id'], overlap['id'])
    manifest = read(ROOT/'evaluation/open_set_manifest.json'); runner.legacy.CLASSES = manifest['classes']
    assert runner.legacy.digest(ROOT/'evaluation/open_set_202503.npz') == manifest['npz_sha256']
    selected = [(original['candidate']['label'], original['candidate']['run_dir'], original['results']['baseline']['predictions_sha256'])]
    selected += [(row['config']['name'], row['run_dir'], row['results']['baseline']['predictions_sha256']) for row in summary['rows']]
    results = []
    lengths = (raw['X'][:, 1] != 0).sum(1)
    masks = {'all':np.ones(len(raw['y']), dtype=bool), 'without_exact_negative_train_inputs':~overlap['matches_negative_train_input']}
    masks.update({f'packets_{a}_{b}':(lengths >= a)&(lengths <= b) for a,b in [(2,5),(6,10),(11,20),(21,30)]})
    for label, remote, expected in selected:
        assert remote.startswith('/content/quic_autoloop_20261001/')
        folder = RESULTS/remote.removeprefix('/content/quic_autoloop_20261001/')/'generalization/open_set_202503'
        path = folder/'baseline_predictions.npz'; assert runner.legacy.digest(path) == expected
        pred = read_npz(path); assert all(np.array_equal(pred[k],raw[k]) for k in ['id','y'])
        threshold = read(folder/'calibration.json')['rejection_threshold']
        groups = {}
        for name, mask in masks.items():
            y, guess, score = pred['y'][mask], pred['pred'][mask], pred['confidence'][mask]
            groups[name] = dict(rows=int(mask.sum()), known_f1=g.known_metrics(y,guess)['natural']['macro_f1'],
                operating=g.rejection_curve(y,guess,score,[threshold])[0],
                breakdown=acceptance_by_app(raw['app'][mask],y,score,threshold,manifest['app_names']))
        results.append(dict(model=label, groups=groups))
    report = dict(rows=results, source_sha256=runner.legacy.digest(__file__),
        overlap_mask_sha256=runner.legacy.digest(RESULTS/'student_outlier_exposure/input_overlap_mask.npz'),
        interpretation='Post-hoc diagnostic, no model selection. Original February thresholds unchanged across subsets. Removing exact input overlap does not create unseen app categories or an independent test.')
    runner.atomic_json(RESULTS/'student_outlier_exposure/posthoc_input_groups.json',report)
    for row in results:
        print(row['model'], json.dumps({name:dict(known_f1=v['known_f1'], known_coverage=v['operating']['known_coverage'],
            unknown_far=v['operating']['unknown_false_accept'], named_far=v['breakdown']['named_unknown_apps']['accept_rate'])
            for name,v in row['groups'].items() if name in ['all','without_exact_negative_train_inputs']}))


if __name__ == '__main__':
    main()
