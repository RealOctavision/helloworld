"""Batch128 teacher/alpha comparison, then budget-matched student label screens."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from run_pretrain_followup import finite_numbers

SEEDS = [42, 43, 44]
TYPES = ['old_public200', 'domain_public200', 'public5000']


def configuration(selected, teacher_type='ce', teacher=None, seed=42, budget=200, alpha=.25):
    config = {k: v for k, v in selected.items() if not k.startswith('teacher_')}
    config.update(model='M3' if teacher is None else 'M5', seed=seed, budget=budget, batch=128,
                  alpha=.5 if teacher is None else alpha, feature_weight=0. if teacher is None else selected['feature_weight'])
    config['name'] = f"Followup_b128_{teacher_type}_a{str(config['alpha']).replace('.', 'p')}"
    if teacher is not None:
        assert teacher['config']['seed'] == seed, 'Teacher downstream seed must match student'
        config.update(teacher_path=teacher['path'], teacher_config=teacher['config'],
                      teacher_sha256=teacher['sha256'], teacher_label_budget=teacher['config']['budget'],
                      teacher_seed_policy='matched downstream seed')
    return config


def screen_plan(selected, teachers):
    assert selected['architecture'] == 'width2' and selected['budget'] == 200
    assert selected['packets'] == 30 and selected['drop'] is None and selected['feature_weight'] == 0.
    assert selected['batch'] == 256, 'This follow-up explicitly changes batch256 to batch128'
    return [configuration(selected)] + [configuration(selected, kind, teachers[kind]['42'], alpha=alpha)
        for kind in TYPES for alpha in [.25, .5]]


def paired_gain(direct, distilled):
    finite_numbers([direct, distilled])
    assert direct['config']['model'] == 'M3' and distilled['config']['model'] == 'M5'
    keys = ['architecture', 'seed', 'budget', 'batch', 'packets', 'drop', 'lr', 'max_epochs', 'patience', 'weight_decay']
    assert all(direct['config'][k] == distilled['config'][k] for k in keys), 'CE/KD training settings differ'
    assert direct['initial_main_sha256'] == distilled['initial_main_sha256'], 'Paired initialization differs'
    return dict(seed=direct['config']['seed'], student_budget=distilled['config']['budget'],
                teacher_budget=distilled['config']['teacher_label_budget'],
                extra_teacher_labels=distilled['config']['teacher_label_budget'] > distilled['config']['budget'],
                gain=distilled['val']['macro_f1'] - direct['val']['macro_f1'])


def main(root):
    import torch
    import runner
    import student_lab
    import teacher_lab
    import run_student_stage as stage
    import run_scale_confirmation as scale_stage

    root, read = Path(root).resolve(), lambda p: json.loads(p.read_text())
    work = root / 'expanded'
    student, scale = read(work / 'student_summary.json'), read(work / 'scale_confirmation_summary.json')
    assert student['status'] == scale['status'] == 'stage_complete', 'Complete student and scale confirmation first'
    finite_numbers([student, scale])
    original = read(root / 'teacher/teacher_summary.json')
    assert original['status'] == 'stage_complete'
    manifest = read(work / 'data_manifest.json')
    scale_stage.check_data_contract(manifest)
    assert manifest['classes'] == read(root / 'teacher/data_manifest.json')['classes']
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == teacher_lab.PUBLIC_SHA256
    data_hashes = {name: runner.legacy.digest(work / name) for name in
                   ['validation.npz', *[f'train_seed{s}.npz' for s in SEEDS]]}
    assert all(sha == manifest['artifacts'][name] for name, sha in data_hashes.items())
    teachers = {'old_public200': {}, 'domain_public200': {}, 'public5000': {}}
    for seed in SEEDS:
        teachers['old_public200'][str(seed)] = stage.teacher_run(root / 'teacher', dict(original['selected']['config'], seed=seed))
        teachers['domain_public200'][str(seed)] = stage.teacher_run(work, dict(student['teacher_selection']['selected']['config'], seed=seed))
        saved = [r['config'] for r in scale['rows'] if r['config']['budget'] == 5000 and r['config']['seed'] == seed]
        assert len(saved) == 1
        teachers['public5000'][str(seed)] = stage.teacher_run(work, saved[0])
    assert all(t['config']['budget'] == (5000 if kind == 'public5000' else 200)
               for kind, runs in teachers.items() for t in runs.values())
    assert all(t['config']['tap'] == 'refined' and not t['config'].get('encoder_path')
               for kind in ['old_public200', 'public5000'] for t in teachers[kind].values())
    assert all(t['config'].get('encoder_path') for t in teachers['domain_public200'].values())
    finite_numbers(teachers)
    label_teachers = {}
    for budget in [1000, 5000]:
        saved = [r['config'] for r in scale['rows'] if r['config']['budget'] == budget and r['config']['seed'] == 42]
        assert len(saved) == 1
        label_teachers[budget] = stage.teacher_run(work, saved[0])
    finite_numbers(label_teachers)
    screens = screen_plan(student['selected'], teachers)
    identity = dict(driver_sha256=runner.legacy.digest(__file__), data_sha256=data_hashes,
        source_sha256={Path(p).name: runner.legacy.digest(p) for p in
            [student_lab.__file__, stage.__file__, teacher_lab.__file__, runner.__file__, runner.legacy.__file__,
             Path(__file__).with_name('run_pretrain_followup.py')]},
        input_sha256={str(p.relative_to(root)): runner.legacy.digest(p) for p in
            [work / 'student_summary.json', work / 'scale_confirmation_summary.json', root / 'teacher/teacher_summary.json']})
    plan = dict(screen=screens, teachers=teachers, label_teachers=label_teachers, identity=identity, new_run_limit=15,
        selection='February macro-F1; tie lowest alpha, then listed teacher order',
        previous_batch256_means=student['means'], previous_batch256_paired_gain=student['paired_kd_gain'],
        motivation='Current selected batch256 KD essentially matches CE; stronger teacher has not established a better student.',
        scope='Batch128 versus previous batch256 changes optimization steps; teacher effects use fixed batch128 and student200.',
        label_screen='Separate seed42 student1000/5000 CE+KD with budget-matched public teacher; no automatic confirmation.',
        reference_tests='March-April-May previously observed; excluded from selection and not fresh independent tests')
    plan_path = work / 'student_followup_plan.json'
    if plan_path.exists():
        assert read(plan_path) == plan, 'Follow-up inputs/configuration changed'
    else:
        runner.atomic_json(plan_path, plan)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    rows, current = [], None

    def save(status, **extra):
        runner.atomic_json(work / 'student_followup_summary.json', dict(status=status, rows=rows, identity=identity, **extra))
        runner.atomic_json(work / 'student_followup_progress.json', dict(status=status, current=current,
            completed_runs=len(rows), new_run_limit=15, updated_unix=time.time()))

    def run(config):
        nonlocal current
        current = student_lab.settings(config)
        save('running')
        record = student_lab.train_one(work, current)
        assert record['status'] == 'complete' and record['config'] == current
        finite_numbers(record)
        out = runner.output_dir(work, current)
        with (out / 'history.csv').open(newline='') as stream:
            finite_numbers([{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)])
        assert all(torch.isfinite(v).all() for v in torch.load(out / 'best.pt', weights_only=True, map_location='cpu').values())
        row = dict(config=current, val=record['val'], initial_main_sha256=record['initial_main_sha256'],
                   checkpoint_sha256=record['checkpoint_sha256'], epochs_run=record['epochs_run'], run_dir=str(out))
        rows.append(row)
        save('running')
        return row

    try:
        screened = [run(c) for c in screens]
        screen_gains = [paired_gain(screened[0], r) for r in screened[1:]]
        winner = max(screened[1:], key=lambda r: (r['val']['macro_f1'], -r['config']['alpha']))
        selected = winner['config']
        kind = next(k for k in TYPES if selected['name'].startswith(f'Followup_b128_{k}_'))
        # List order resolves ties after F1 and alpha.
        confirmed = [paired_gain(screened[0], winner)]
        values = {'M3': [screened[0]['val']['macro_f1']], 'M5': [winner['val']['macro_f1']]}
        for seed in SEEDS[1:]:
            direct = run(configuration(student['selected'], seed=seed))
            distilled = run(configuration(student['selected'], kind, teachers[kind][str(seed)], seed=seed, alpha=selected['alpha']))
            confirmed.append(paired_gain(direct, distilled))
            for model, row in [('M3', direct), ('M5', distilled)]:
                values[model].append(row['val']['macro_f1'])
        label_gains = []
        for budget in [1000, 5000]:
            teacher = label_teachers[budget]
            direct = run(configuration(student['selected'], budget=budget))
            distilled = run(configuration(student['selected'], f'public{budget}', teacher, budget=budget, alpha=selected['alpha']))
            label_gains.append(paired_gain(direct, distilled))
        assert len(rows) == 15
        current = None
        gains = [r['gain'] for r in confirmed]
        save('stage_complete', selected=selected, screen_gains=screen_gains, confirmed=confirmed,
             means={model: dict(mean=statistics.mean(v), sd=statistics.stdev(v), seeds=v) for model, v in values.items()},
             paired_gain=dict(mean=statistics.mean(gains), sd=statistics.stdev(gains), student_budget=200,
                              teacher_budget=selected['teacher_label_budget'],
                              extra_teacher_labels=selected['teacher_label_budget'] > 200), label_screen=label_gains,
             previous_batch256_means=plan['previous_batch256_means'],
             previous_batch256_paired_gain=plan['previous_batch256_paired_gain'],
             motivation=plan['motivation'], interpretation=plan['scope'],
             reference_tests=plan['reference_tests'], next_stage_automatic=False)
        print('STUDENT_FOLLOWUP_STAGE_COMPLETE', flush=True)
    except Exception as error:
        save('failed', error_type=type(error).__name__, error=str(error))
        raise


def self_check():
    selected = dict(model='M5', architecture='width2', budget=200, batch=256, packets=30, drop=None,
                    feature_weight=0., lr=.003, max_epochs=120, patience=20, weight_decay=.0001, tau=2.)
    teachers = {kind: {str(seed): dict(path=f'/tmp/{kind}_{seed}.pt', sha256=f'{kind}_{seed}',
                config=dict(seed=seed, budget=5000 if kind == 'public5000' else 200)) for seed in SEEDS} for kind in TYPES}
    screens = screen_plan(selected, teachers)
    assert len(screens) == len({c['name'] for c in screens}) == 7
    configs = screens + [configuration(selected, kind, teachers[kind][str(seed)], seed=seed)
                        for seed in SEEDS[1:] for kind in ['domain_public200']]
    assert all(c['batch'] == 128 and c['budget'] == 200 for c in configs)
    assert all(c['teacher_config']['seed'] == c['seed'] for c in configs if c['model'] == 'M5')
    all_configs = configs + [configuration(selected, seed=s) for s in SEEDS[1:]]
    for budget in [1000, 5000]:
        teacher = dict(teachers['public5000']['42'], config=dict(seed=42, budget=budget))
        all_configs += [configuration(selected, budget=budget), configuration(selected, f'public{budget}', teacher, budget=budget)]
        assert all_configs[-1]['teacher_label_budget'] == all_configs[-1]['budget']
    assert len(all_configs) == len({(c['seed'], c['budget'], c['name']) for c in all_configs}) == 15
    direct = dict(config=screens[0], initial_main_sha256='same', val=dict(macro_f1=.6))
    distilled = dict(config=screens[-1], initial_main_sha256='same', val=dict(macro_f1=.7))
    gain = paired_gain(direct, distilled)
    assert abs(gain['gain'] - .1) < 1e-12 and gain['extra_teacher_labels'] and gain['student_budget'] == 200
    for bad in [dict(distilled, initial_main_sha256='changed'), dict(distilled, val=dict(macro_f1=float('nan')))]:
        try:
            paired_gain(direct, bad)
        except (AssertionError, RuntimeError):
            pass
        else:
            raise AssertionError('Unpaired/nonfinite comparison accepted')
    print('PASS: unique screen, matched teacher seed, batch/student budget, paired gains and extra-label separation; stdlib only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root required unless --self-check is used')
    else:
        main(args.root)
