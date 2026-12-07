"""Frozen seed42 teacher/student comparisons on the existing March open-set pool."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import runner
import student_lab
import student_width4
import generalization_lab as g


def acceptance_by_app(app, y, confidence, threshold, names):
    app, y, confidence = map(np.asarray, [app, y, confidence])
    assert app.shape == y.shape == confidence.shape and np.isfinite(confidence).all()
    assert 0 <= threshold <= 1
    accepted = confidence >= threshold
    background = np.isin(app, [0, 51, 52]) & (y < 0)
    unknown_apps = (y < 0) & ~background
    result = {}
    for label, mask in [('known', y >= 0), ('background', background), ('named_unknown_apps', unknown_apps)]:
        assert mask.any(), label
        result[label] = dict(rows=int(mask.sum()), accepted=int(accepted[mask].sum()), accept_rate=float(accepted[mask].mean()))
    result['per_unknown_app'] = {str(int(code)):dict(name=names[str(int(code))],
        rows=int((app == code).sum()), accept_rate=float(accepted[app == code].mean())) for code in np.unique(app[y < 0])}
    return result


def main(root):
    root = root.resolve(); report = root/'scaled_open_set'; source = root/'evaluation/open_set_202503.npz'
    read = lambda p: json.loads(p.read_text())
    manifest = read(root/'evaluation/open_set_manifest.json')
    assert runner.legacy.digest(source) == manifest['npz_sha256'] == '69029b5d76ae117997e84a22fd20763802be5f7bd5f30421d301f8cc09545203'
    selected = []
    for study, prefix in [('scaled_size_mixture/seed42', 'teacher'), ('robust_teacher_distillation/seed42', 'student_width2'), ('student_capacity/seed42', 'student_width4')]:
        summary = read(root/study/'summary.json')
        assert summary['status'] == 'stage_complete'
        for row in summary['rows']:
            assert row['config']['seed'] == 42 and row['config']['budget'] == 5000
            work = root/study/row['role'] if prefix == 'teacher' else root/'expanded'
            assert read(work/'data_manifest.json')['classes'] == manifest['classes']
            assert runner.legacy.digest(Path(row['run_dir'])/'best.pt') == row['checkpoint_sha256']
            selected.append(dict(label=prefix+'_'+row['role'], work=str(work), run_dir=row['run_dir'],
                checkpoint_sha256=row['checkpoint_sha256'], config=row['config']))
    assert len(selected) == len({r['label'] for r in selected}) == 8
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    plan = dict(candidates=selected, data_sha256=manifest['npz_sha256'],
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__, g.__file__, student_lab.__file__, student_width4.__file__, runner.__file__, runner.legacy.__file__]},
        scope='Previously observed March pool:100000 known and100000 outside the20-class output space; all eight predeclared candidates reported',
        calibration='Temperature and90% known-retention threshold fitted only on original clean February validation; actual March known coverage reported',
        limitations=['Artificial50/50 prevalence; not a deployment prevalence estimate',
            'Background separated from named outside-head apps; small per-app counts reported',
            'Outside-head apps may have appeared in public or earlier pretraining; not guaranteed globally unseen classes',
            'Single seed diagnostic; no model/threshold selection on this March pool'])
    report.mkdir(exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json', plan)
    with np.load(source, allow_pickle=False) as archive:
        raw = dict(archive)
    assert len(raw['y']) == 200000 and (raw['y'] < 0).sum() == (raw['y'] >= 0).sum() == 100000
    rows = []
    with student_width4.enabled():
        for candidate in selected:
            runner.atomic_json(report/'progress.json', dict(status='running', current=candidate['label'], completed=len(rows)))
            out = Path(candidate['run_dir'])
            results = g.evaluate(Path(candidate['work']), out, source, variants=['baseline'], save_predictions=True)
            directory = out/'generalization'/source.stem
            calibration = read(directory/'calibration.json')
            with np.load(directory/'baseline_predictions.npz', allow_pickle=False) as archive:
                predictions = dict(archive)
            assert np.array_equal(predictions['id'], raw['id']) and np.array_equal(predictions['y'], raw['y'])
            threshold = calibration['rejection_threshold']
            breakdown = acceptance_by_app(raw['app'], raw['y'], predictions['confidence'], threshold, manifest['app_names'])
            operating = next(r for r in results['baseline']['rejection'] if r['threshold'] == threshold)
            assert breakdown['known']['accept_rate'] == operating['known_coverage']
            row = dict(candidate=candidate, calibration=calibration, results=results, breakdown=breakdown, operating=operating)
            rows.append(row)
            runner.atomic_json(report/'summary.json', dict(status='running', plan=plan, rows=rows))
            print('SCALED_OPEN_SET_RESULT', json.dumps(dict(candidate=candidate['label'], known_f1=results['baseline']['metrics']['natural']['macro_f1'],
                known_coverage=operating['known_coverage'], unknown_false_accept=operating['unknown_false_accept'],
                background_accept=breakdown['background']['accept_rate'], named_unknown_accept=breakdown['named_unknown_apps']['accept_rate'])), flush=True)
    runner.atomic_json(report/'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    runner.atomic_json(report/'progress.json', dict(status='stage_complete', completed=len(rows)))
    print('SCALED_OPEN_SET_COMPLETE', len(rows), flush=True)


def self_check():
    result = acceptance_by_app([1, 2, 0, 51, 9, 9], [0, 1, -1, -1, -1, -1], [.9, .2, .8, .1, .9, .3], .5,
        {'0':'background','51':'google-background','9':'google-drive'})
    assert all(result[k]['rows'] == 2 and result[k]['accept_rate'] == .5 for k in ['known','background','named_unknown_apps'])
    assert result['per_unknown_app']['9']['rows'] == 2 and result['per_unknown_app']['0']['accept_rate'] == 1
    print('PASS: known/background/named-outside-head grouping and acceptance denominators')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is not None:
        main(args.root)
    else:
        parser.error('--root required')
