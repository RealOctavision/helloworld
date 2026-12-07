"""Descriptive matched-retention comparison of saved predictions; no deployment tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import runner

READ = lambda p: json.loads(Path(p).read_text())
TARGETS = [.8, .85, .9, .95]


def matched_retention(y, pred, confidence, app, target):
    known = y >= 0
    assert 0 < target <= 1 and known.any()
    assert np.isfinite(confidence).all() and ((confidence >= 0) & (confidence <= 1)).all()
    count = int(known.sum()); wanted = target * count
    threshold = np.sort(confidence[known])[::-1][int(np.ceil(wanted)) - 1]
    above = confidence > threshold; tied = confidence == threshold
    fraction = (wanted - (above & known).sum()) / (tied & known).sum()
    weights = above.astype(float) + fraction * tied
    assert 0 <= fraction <= 1 and np.isclose(weights[known].mean(), target)
    outside = ~known; background = outside & np.isin(app, [0, 51, 52]); named = outside & ~background
    return dict(target_known_retention=target, threshold_for_diagnosis_only=float(threshold),
        tied_acceptance_fraction=float(fraction),
        deterministic_known_retention_band=[float(above[known].mean()), float((above | tied)[known].mean())],
        known_retention=float(weights[known].mean()),
        accepted_known_accuracy=float(weights[known & (y == pred)].sum() / wanted),
        outside_false_accept=float(weights[outside].mean()),
        background_false_accept=float(weights[background].mean()),
        named_false_accept=float(weights[named].mean()))


def main():
    root = Path(__file__).resolve().parent; local = root / 'current_runtime_results'
    report = local / 'matched_coverage'; report.mkdir(exist_ok=True)
    records = []
    teacher = READ(local / 'deadline_teacher_adaptation/summary.json')
    student = READ(local / 'deadline_student_distillation/summary.json')
    history = READ(root / 'historical_open_set/summary.json')
    assert teacher['status'] == student['status'] == history['status'] == 'stage_complete'
    for row in teacher['rows']:
        if row['input_mode'] != '1000ms': continue
        path = local / 'deadline_teacher_adaptation' / row['label'] / '1000ms' / row['month'] / 'predictions.npz'
        records.append(dict(label=row['label'], month=row['month'], path=str(path.relative_to(root)),
            predictions_sha256=row['predictions_sha256'], cohort_sha256=row['data_sha256']))
    hashes = {r['month']: r['cohort_sha256'] for r in records}
    for model in student['rows']:
        for month, row in model['months'].items():
            run = Path(model['run_dir']).relative_to('/content/quic_autoloop_20261001')
            path = local / run / 'generalization' / f'open_set_{month}_1000ms/baseline_predictions.npz'
            records.append(dict(label=model['config']['name'], month=month, path=str(path.relative_to(root)),
                predictions_sha256=row['results']['baseline']['predictions_sha256'], cohort_sha256=hashes[month]))
    for row in history['rows']:
        records.append(dict(label=row['label'], month='202410',
            path=f"historical_open_set/{row['label']}/predictions.npz",
            predictions_sha256=row['predictions_sha256'], cohort_sha256=row['cohort_sha256']))
    assert len(records) == 20 and len({(r['label'], r['month']) for r in records}) == 20
    plan = dict(records=records, targets=TARGETS, script_sha256=runner.legacy.digest(__file__),
        protocol='Saved seed42 predictions, all5models/all4months, calibrated confidence unchanged. Known-retention-matched descriptive comparison; threshold selected on each diagnostic cohort, never deployed.',
        ties='Fractional acceptance at the boundary represents label-independent randomization among all equal scores; not a deterministic operating threshold.',
        limitations=['Adaptive same-network analysis, not independent validation.',
            'Historical filtered subset removes exact listed development inputs; changes class composition.',
            'No threshold, calibration, model, epoch or training data updated using these curves.'])
    if (report / 'plan.json').exists(): assert READ(report / 'plan.json') == plan
    else: runner.atomic_json(report / 'plan.json', plan)
    rows = []
    for month in sorted({r['month'] for r in records}):
        cohort_path = root / ('historical_open_set/cohort.npz' if month == '202410' else f'evaluation/open_set_{month}.npz')
        digest = runner.legacy.digest(cohort_path)
        with np.load(cohort_path, allow_pickle=False) as z: data = {k: z[k] for k in ['id', 'y', 'app']}
        masks = {'all': np.ones(len(data['id']), bool)}
        if month == '202410':
            with np.load(root / 'historical_open_set/input_matches.npz', allow_pickle=False) as z:
                assert np.array_equal(z['id'], data['id'])
                masks['without_exact_development_inputs'] = ~z['matches']
        for record in [r for r in records if r['month'] == month]:
            assert digest == record['cohort_sha256']
            path = root / record['path']; assert runner.legacy.digest(path) == record['predictions_sha256']
            with np.load(path, allow_pickle=False) as z: predictions = dict(z)
            assert np.array_equal(predictions['id'], data['id']) and np.array_equal(predictions['y'], data['y'])
            for group, mask in masks.items():
                y = data['y'][mask]; pred = predictions['pred'][mask]
                confidence = predictions['confidence'][mask]; app = data['app'][mask]
                known = y >= 0; named = (~known) & ~np.isin(app, [0, 51, 52]); relevant = known | named
                rows.append(dict(label=record['label'], month=month, group=group, rows=int(mask.sum()),
                    all_outside_auroc=float(roc_auc_score(known, confidence)),
                    named_outside_auroc=float(roc_auc_score(known[relevant], confidence[relevant])),
                    matched=[matched_retention(y, pred, confidence, app, q) for q in TARGETS]))
    assert len(rows) == 25
    runner.atomic_json(report / 'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    for r in rows:
        print(json.dumps(dict(label=r['label'], month=r['month'], group=r['group'],
            named_auroc=r['named_outside_auroc'], named_far_at_90=r['matched'][2]['named_false_accept'])), flush=True)


def self_check():
    y = np.array([0, 0, 0, 0, -1, -1, -1]); pred = np.array([0, 1, 0, 0, 0, 0, 0])
    confidence = np.array([.9, .8, .8, .1, .8, .2, .8]); app = np.array([1, 1, 1, 1, 9, 9, 0])
    r = matched_retention(y, pred, confidence, app, .5)
    assert r['known_retention'] == .5 and r['tied_acceptance_fraction'] == .5
    assert r['accepted_known_accuracy'] == .75 and r['named_false_accept'] == .25
    assert r['background_false_accept'] == .5
    for q in TARGETS:
        r = matched_retention(y, pred, np.full(7, .5), app, q)
        assert np.isclose(r['outside_false_accept'], q) and np.isclose(r['accepted_known_accuracy'], .75)
    assert matched_retention(y, pred, confidence, app, 1)['known_retention'] == 1
    print('PASS: exact retention, shared-score ties, group denominators, accepted correctness')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--self-check', action='store_true'); args = parser.parse_args()
    if args.self_check: self_check()
    else: main()
