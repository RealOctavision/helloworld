"""Adaptive student experiments; every selection uses February validation only."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import runner
import student_lab
import teacher_lab

SEEDS = [42, 43, 44]


def read(path):
    return json.loads(Path(path).read_text())


def teacher_run(work, config):
    config = teacher_lab.settings(config)
    directory = runner.output_dir(Path(work), config)
    record = read(directory / 'metrics.json')
    if record.get('status') != 'complete' or record['config'] != config:
        raise ValueError(f'Incomplete or inconsistent teacher run: {directory}')
    checkpoint = directory / 'best.pt'
    if runner.legacy.digest(checkpoint) != record['checkpoint_sha256']:
        raise ValueError(f'Teacher checkpoint changed: {checkpoint}')
    return dict(work=str(work), path=str(checkpoint.resolve()), config=config,
                sha256=record['checkpoint_sha256'], val=record['val'])


def select_teacher(root):
    original = read(root / 'teacher/teacher_summary.json')
    transfer = read(root / 'expanded/transfer_summary.json')
    assert original['status'] == transfer['status'] == 'stage_complete'
    recipes = [(root / 'teacher', original['selected']['config'])]
    recipes += [(root / 'expanded', config) for config in transfer['confirmed']]
    candidates = []
    for work, config in recipes:
        assert config['budget'] == 200, 'Primary teacher must use the student label budget'
        runs = {str(seed): teacher_run(work, dict(config, seed=seed)) for seed in SEEDS}
        values = [runs[str(seed)]['val']['macro_f1'] for seed in SEEDS]
        candidates.append(dict(work=str(work), config=runs['42']['config'], runs=runs,
                               mean=statistics.mean(values), sd=statistics.stdev(values)))
    selected = max(candidates, key=lambda row: row['mean'])
    return dict(selection='Highest three downstream seed mean February macro-F1',
                selected=selected, candidates=candidates,
                pretraining_seed_policy=transfer.get('repeat_scope'),
                reference_tests='March-April-May are excluded from all decisions')


def configuration(architecture, model, teacher=None, **changes):
    config = student_lab.settings(dict(architecture=architecture, model=model, **changes))
    token = lambda value: str(value).replace('.', 'p')
    config['name'] = (f"S_{architecture}_{model}_p{config['packets']}_d{config['drop']}"
                      f"_f{token(config['feature_weight'])}_a{token(config['alpha'])}_t{token(config['tau'])}")
    if model == 'M5':
        if teacher is None:
            raise ValueError('KD configuration requires a completed teacher run')
        config.update(teacher_path=teacher['path'], teacher_config=teacher['config'],
                      teacher_sha256=teacher['sha256'], teacher_label_budget=teacher['config']['budget'],
                      teacher_seed_policy='matched downstream seed')
    return student_lab.settings(config)


def paired_ce(config):
    keys = ['seed', 'budget', 'lr', 'packets', 'drop', 'max_epochs', 'patience', 'batch', 'weight_decay']
    return configuration(config['architecture'], 'M3', **{key: config[key] for key in keys})


def matched_seed(config, seed, selected_teacher):
    config = dict(config, seed=seed)
    if config['model'] == 'M5':
        teacher = selected_teacher['runs'][str(seed)]
        config.update(teacher_path=teacher['path'], teacher_config=teacher['config'], teacher_sha256=teacher['sha256'])
    return student_lab.settings(config)


def run(work, config):
    config = student_lab.settings(config)
    runner.atomic_json(work / 'progress.json', dict(status='running', stage='student',
                       current=config, updated_unix=time.time()))
    record = student_lab.train_one(work, config)
    assert record['status'] == 'complete' and record['config'] == config
    row = dict(config=config, val=record['val'], train=record['train'],
               run_dir=str(runner.output_dir(work, config).resolve()),
               checkpoint_sha256=record['checkpoint_sha256'],
               initial_main_sha256=record['initial_main_sha256'],
               inference_parameters=record['inference_parameters'],
               optimization_seconds=record['optimization_seconds'])
    runner.log('STUDENT_STAGE_RESULT', name=config['name'], seed=config['seed'],
               val_f1=row['val']['macro_f1'], train_f1=row['train']['macro_f1'])
    return row


def main(root):
    root = Path(root).resolve()
    work = root / 'expanded'
    manifest = read(work / 'data_manifest.json')
    if manifest['classes'] != read(root / 'teacher/data_manifest.json')['classes']:
        raise ValueError('Teacher and student class order differs')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    for name in [*[f'train_seed{seed}.npz' for seed in SEEDS], 'validation.npz']:
        assert runner.legacy.digest(work / name) == manifest['artifacts'][name], name
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    evidence = select_teacher(root)
    selected_teacher = evidence['selected']
    runner.atomic_json(work / 'student_teacher_selection.json', evidence)
    teacher = selected_teacher['runs']['42']

    screens = [configuration(architecture, model, teacher)
               for architecture in ['small', 'width2', 'depthwise'] for model in ['M3', 'M5']]
    runner.atomic_json(work / 'student_screen_plan.json', dict(configs=screens,
        selection='February macro-F1; ties prefer fewer inference parameters', label_budget=200,
        teacher_selection=evidence['selection']))
    rows = [run(work, config) for config in screens]
    score = lambda row: (row['val']['macro_f1'], -row['inference_parameters'])
    best_architecture = max((row for row in rows if row['config']['model'] == 'M5'), key=score)['config']['architecture']
    refinements = [configuration(best_architecture, model, teacher, packets=packets)
                   for packets in [10, 20] for model in ['M3', 'M5']]
    refinements += [configuration(best_architecture, 'M5', teacher, drop=channel) for channel in [0, 1, 2]]
    refinements += [configuration(best_architecture, 'M5', teacher, feature_weight=weight) for weight in [1., 10.]]
    refinements += [configuration(best_architecture, 'M5', teacher, **change)
                    for change in [dict(alpha=.25), dict(alpha=.75), dict(tau=4.)]]
    runner.atomic_json(work / 'student_refinement_plan.json', dict(configs=refinements,
        reason='Best seed42 KD architecture on February; change one factor at a time',
        teacher_input_packets=30, short_student_context='Teacher has full30-packet context during training'))
    rows += [run(work, config) for config in refinements]
    winner = max((row for row in rows if row['config']['model'] == 'M5'), key=score)
    kd, ce = winner['config'], paired_ce(winner['config'])
    runner.atomic_json(work / 'student_confirmation_plan.json', dict(configs=[kd, ce], seeds=SEEDS,
        reason='Best February KD variant and its matching architecture/input CE baseline',
        teacher_seed_policy='Corresponding completed teacher checkpoint for each downstream seed'))
    confirmed = {model: [run(work, matched_seed(config, seed, selected_teacher)) for seed in SEEDS]
                 for model, config in [('M5', kd), ('M3', ce)]}
    for direct, distilled in zip(confirmed['M3'], confirmed['M5']):
        assert direct['initial_main_sha256'] == distilled['initial_main_sha256'], 'Paired model initialization differs'
    values = {model: [row['val']['macro_f1'] for row in records] for model, records in confirmed.items()}
    gains = [kd_f1 - ce_f1 for kd_f1, ce_f1 in zip(values['M5'], values['M3'])]

    scales = read(work / 'scale_summary.json')['rows']
    scale = next(row['config'] for row in scales if row['config']['budget'] == 5000 and row['config']['seed'] == 42)
    larger_teacher = teacher_run(work, scale)
    extra = dict(kd, name=kd['name'] + '_teacher5000', teacher_path=larger_teacher['path'],
                 teacher_config=larger_teacher['config'], teacher_sha256=larger_teacher['sha256'],
                 teacher_label_budget=5000, teacher_fixed_seed=42, teacher_seed_policy='fixed seed42 extra-label teacher')
    runner.atomic_json(work / 'student_extra_label_plan.json', dict(config=extra,
        comparison='Student still uses200 labels/class; teacher uses5000. Separate from matched-label KD gains.'))
    extra_row = run(work, extra)
    summary = dict(status='stage_complete', selection='February validation only', teacher_selection=evidence,
        selected=kd, paired_ce=ce, screened=rows, confirmed=confirmed,
        means={model: dict(mean=statistics.mean(scores), sd=statistics.stdev(scores), seeds=scores)
               for model, scores in values.items()},
        paired_kd_gain=dict(mean=statistics.mean(gains), sd=statistics.stdev(gains), seeds=gains),
        extra_label_teacher=extra_row,
        extra_label_teacher_gain_seed42=extra_row['val']['macro_f1'] - confirmed['M5'][0]['val']['macro_f1'],
        limitations=['Architecture/input/objective screening uses one downstream seed before confirmation',
                    'Transferred encoders are fixed at pretraining seed42',
                    'Short-input student KD uses full30-packet teacher context during training',
                    '5000-label teacher experiment is a fixed seed42 extra-label comparison'],
        next_stage='generalization_and_deployment')
    runner.atomic_json(work / 'student_summary.json', summary)
    runner.atomic_json(work / 'progress.json', dict(status='student_stage_complete', next_stage=summary['next_stage'],
                       updated_unix=time.time()))
    print('STUDENT_STAGE_COMPLETE', json.dumps(summary['means']), flush=True)
    return summary


def self_check():
    import tempfile

    teacher = dict(path='/tmp/teacher42.pt', config=dict(name='T', budget=200, seed=42), sha256='a' * 64)
    selected = dict(runs={str(seed): dict(teacher, path=f'/tmp/teacher{seed}.pt',
                                         config=dict(teacher['config'], seed=seed), sha256=str(seed) * 32)
                          for seed in SEEDS})
    recipes = [configuration(architecture, model, teacher)
               for architecture in ['small', 'width2', 'depthwise'] for model in ['M3', 'M5']]
    assert len({recipe['name'] for recipe in recipes}) == 6
    kd = configuration('width2', 'M5', teacher, packets=10, drop=0, feature_weight=10., alpha=.75)
    ce = paired_ce(kd)
    assert ce['model'] == 'M3' and ce['packets'] == 10 and ce['drop'] == 0
    assert ce['feature_weight'] == 0 and not any(key.startswith('teacher_') for key in ce)
    assert ce == configuration('width2', 'M3', packets=10, drop=0)
    for seed in SEEDS:
        matched = matched_seed(kd, seed, selected)
        assert matched['seed'] == matched['teacher_config']['seed'] == seed
        assert matched['teacher_sha256'] == selected['runs'][str(seed)]['sha256']
        assert matched_seed(ce, seed, selected) == dict(ce, seed=seed)
    assert configuration('width2', 'M5', teacher, alpha=.25)['name'] != kd['name']
    with tempfile.TemporaryDirectory(prefix='quic-student-driver-') as directory:
        root = Path(directory)
        (root / 'teacher').mkdir()
        (root / 'expanded').mkdir()
        control = teacher_lab.settings(dict(name='control'))
        public = teacher_lab.settings(dict(name='public'))
        transfer = teacher_lab.settings(dict(name='transfer'))
        runner.atomic_json(root / 'teacher/teacher_summary.json', dict(status='stage_complete', selected=dict(config=control)))
        runner.atomic_json(root / 'expanded/transfer_summary.json', dict(status='stage_complete', confirmed=[public, transfer]))
        for work, config, values in [(root / 'teacher', control, [.9, .5, .5]),
                                     (root / 'expanded', public, [.7, .7, .7]),
                                     (root / 'expanded', transfer, [.8, .8, .4])]:
            for seed, value in zip(SEEDS, values):
                config_seed = dict(config, seed=seed)
                path = runner.output_dir(work, config_seed)
                path.mkdir(parents=True)
                (path / 'best.pt').write_bytes(f'{seed}:{config["name"]}'.encode())
                runner.atomic_json(path / 'metrics.json', dict(status='complete', config=config_seed,
                    checkpoint_sha256=runner.legacy.digest(path / 'best.pt'), val=dict(macro_f1=value)))
        evidence = select_teacher(root)
        assert evidence['selected']['config']['name'] == 'public'
        assert len(evidence['candidates']) == 3 and evidence['selected']['mean'] == .7
    print('STUDENT_DRIVER_CHECK_PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root is required unless --self-check is selected')
    else:
        main(args.root)
