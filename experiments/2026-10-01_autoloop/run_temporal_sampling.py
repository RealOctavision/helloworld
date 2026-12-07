"""Compare temporal diversity at 200 labels/class after scale confirmation."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import time

SEEDS = [42, 43, 44]


def configurations(selected):
    assert selected['model'] == 'M2' and selected['tap'] == 'refined'
    assert selected['budget'] == 200 and selected['batch'] == 128
    assert not selected.get('encoder_path'), 'Use the unchanged public initialization'
    return [dict(selected, name=selected['name'] + '_Temporal', seed=seed) for seed in SEEDS]


def check_data_contract(manifest):
    data = manifest['downstream']
    assert len(manifest['classes']) == len(manifest['codes']) == 20
    assert manifest['seeds'] == SEEDS
    assert data['per_class_train'] == data['valid_training_budget'] == 200
    assert data['total_train'] == 4000 and data['january_per_class'] == data['historical_per_class'] == 100
    assert data['validation_month'] == '202502' and data['validation_per_class'] == 200
    assert list(data['historical_month_quotas']) == [f'2024{month:02d}' for month in range(6, 13)]
    quotas = list(data['historical_month_quotas'].values())
    assert sum(quotas) == 100 and max(quotas) - min(quotas) <= 1
    for seed in SEEDS:
        summary = manifest['summaries'][f'train_seed{seed}.npz']
        assert summary['shape'] == [4000, 3, 30] and summary['rows'] == 4000
        assert summary['historical_overlap_with_exclusions'] == 0


def summarize(rows):
    rows = sorted(rows, key=lambda row: row['seed'])
    assert [row['seed'] for row in rows] == SEEDS
    recent = [row['recent_val_macro_f1'] for row in rows]
    mixed = [row['mixed_val_macro_f1'] for row in rows]
    gains = [b - a for a, b in zip(recent, mixed)]
    return dict(status='stage_complete', selection='February fixed validation only', rows=rows,
        recent=dict(values=recent, mean=statistics.mean(recent), sd=statistics.stdev(recent)),
        mixed=dict(values=mixed, mean=statistics.mean(mixed), sd=statistics.stdev(mixed)),
        paired_gain=dict(comparison='mixed-recent', values=gains, mean=statistics.mean(gains),
                         sd=statistics.stdev(gains), all_positive=all(gain > 0 for gain in gains)),
        effect='Same 200 labels/class, recipe, public QUIC2022 initialization, seeds and February validation; replace100 January labels/class with100 labeled June-Dec2024 examples.',
        caveat='Changes temporal label availability as well as diversity; cannot attribute a gain solely to an algorithm. Repeated February use makes this exploratory evidence.',
        reference_tests='March/April/May excluded from all decisions', next_stage_automatic=False)


def main(root):
    root = root.resolve()
    scale = json.loads((root / 'expanded/scale_confirmation_summary.json').read_text())
    assert scale['status'] == 'stage_complete', 'Finish scale confirmation before using the GPU'
    import numpy as np
    import torch
    import runner
    import run_loop
    import teacher_lab

    work, teacher_work = root / 'temporal_sampling', root / 'teacher'
    teacher_path = teacher_work / 'teacher_summary.json'
    teacher = json.loads(teacher_path.read_text())
    assert teacher['status'] == 'stage_complete' and teacher['selection'] == 'February only'
    selected = teacher['selected']['config']
    configs = configurations(selected)
    manifest = json.loads((work / 'data_manifest.json').read_text())
    check_data_contract(manifest)
    assert manifest['comparison_plan']['selected_teacher'] == selected
    runner.legacy.CLASSES = manifest['classes']
    weight_name = '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    source_weight = root / 'expanded' / weight_name
    assert runner.legacy.digest(source_weight) == teacher_lab.PUBLIC_SHA256
    checkpoint = work / weight_name
    if not checkpoint.exists():
        shutil.copyfile(source_weight, checkpoint)
    assert runner.legacy.digest(checkpoint) == teacher_lab.PUBLIC_SHA256
    runner.legacy.CHECKPOINT = checkpoint
    for name, expected in manifest['artifacts'].items():
        assert runner.legacy.digest(work / name) == expected, name
    baselines = {}
    for config in configs:
        seed = config['seed']
        baseline_config = teacher_lab.settings(dict(selected, seed=seed))
        directory = runner.output_dir(teacher_work, baseline_config)
        record = json.loads((directory / 'metrics.json').read_text())
        assert record['status'] == 'complete' and record['config'] == baseline_config
        assert runner.legacy.digest(directory / 'best.pt') == record['checkpoint_sha256']
        assert record['public_pretrained_checkpoint_sha256'] == teacher_lab.PUBLIC_SHA256
        assert record['source_hashes']['validation'] == manifest['artifacts']['validation.npz']
        for key, path in [('teacher_lab', teacher_lab.__file__), ('runner', runner.__file__), ('legacy', runner.legacy.__file__)]:
            assert record['source_hashes'][key] == runner.legacy.digest(path), f'Baseline implementation changed: {key}'
        baseline_train = teacher_work / f'train_seed{seed}.npz'
        assert runner.legacy.digest(baseline_train) == record['source_hashes']['train']
        # Exercise the real reader on CPU: all mixed rows must survive budget200.
        train, val, tx, vx, ty, vy = runner.training_data(work, seed, 200, 'cpu')
        assert tx.shape == vx.shape == (4000, 3, 30) and len(ty) == len(vy) == 4000
        assert np.array_equal(np.bincount(train['y']), [200] * 20)
        assert not np.intersect1d(train['id'], val['id']).size
        with np.load(baseline_train, allow_pickle=False) as old:
            for label in range(20):
                mixed_rows = np.flatnonzero(train['y'] == label)
                old_rows = np.flatnonzero(old['y'] == label)[:100]
                for key in old.files:
                    assert np.array_equal(train[key][mixed_rows[:100]], old[key][old_rows]), f'January anchor changed: {seed}/{label}/{key}'
                assert np.char.startswith(train['date'][mixed_rows[:100]], '202501').all()
                for month, quota in manifest['downstream']['historical_month_quotas'].items():
                    assert np.char.startswith(train['date'][mixed_rows], month).sum() == quota
        baselines[seed] = dict(value=record['val']['macro_f1'], checkpoint_sha256=record['checkpoint_sha256'],
                               metrics_sha256=runner.legacy.digest(directory / 'metrics.json'), run_dir=str(directory))
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runner.atomic_json(work / 'temporal_sampling_plan.json', dict(configs=configs,
        labels_per_class=200, selection='February only; all three fixed seeds',
        source_hashes=dict(driver=runner.legacy.digest(__file__), data_manifest=runner.legacy.digest(work / 'data_manifest.json'),
                           teacher_summary=runner.legacy.digest(teacher_path),
                           scale_confirmation=runner.legacy.digest(root / 'expanded/scale_confirmation_summary.json')),
        baselines=baselines, intervention='100 January +100 historical instead of200 January labels/class'))
    rows = []
    for config in configs:
        runner.atomic_json(work / 'temporal_sampling_progress.json', dict(status='running', current=config,
                                                                        updated_unix=time.time()))
        record = run_loop.run(work, config)
        assert record['initial_sha256'] == json.loads((Path(baselines[config['seed']]['run_dir']) / 'metrics.json').read_text())['initial_sha256']
        rows.append(dict(seed=config['seed'], config=record['config'], recent_val_macro_f1=baselines[config['seed']]['value'],
                         mixed_val_macro_f1=record['val']['macro_f1'], baseline=baselines[config['seed']],
                         mixed_checkpoint_sha256=record['checkpoint_sha256'], run_dir=str(runner.output_dir(work, config)),
                         optimization_seconds=record['optimization_seconds']))
        runner.atomic_json(work / 'temporal_sampling_summary.json', dict(status='running', rows=rows))
    summary = summarize(rows)
    runner.atomic_json(work / 'temporal_sampling_summary.json', summary)
    runner.atomic_json(work / 'temporal_sampling_progress.json', dict(status='stage_complete', next_stage_automatic=False,
                                                                    updated_unix=time.time()))
    print('TEMPORAL_SAMPLING_STAGE_COMPLETE', json.dumps(summary), flush=True)
    return summary


def self_check():
    selected = dict(name='T_refined_bn1_cosine_lr0.001', model='M2', seed=42, budget=200, batch=128,
                    tap='refined', lr=.001, bn_freeze=True, schedule='cosine')
    configs = configurations(selected)
    assert [config['seed'] for config in configs] == SEEDS
    assert all({key: value for key, value in config.items() if key not in ['name', 'seed']} ==
               {key: value for key, value in selected.items() if key not in ['name', 'seed']} for config in configs)
    manifest = json.loads((Path(__file__).parent / 'temporal_sampling/data_manifest.json').read_text())
    check_data_contract(manifest)
    rows = [dict(seed=seed, recent_val_macro_f1=.8 + (seed - 43) * .01,
                 mixed_val_macro_f1=.82 + (seed - 43) * .01) for seed in SEEDS]
    summary = summarize(rows)
    assert abs(summary['recent']['mean'] - .8) < 1e-12 and abs(summary['recent']['sd'] - .01) < 1e-12
    assert abs(summary['paired_gain']['mean'] - .02) < 1e-12 and summary['paired_gain']['all_positive']
    rows[-1]['mixed_val_macro_f1'] = .7
    assert not summarize(rows)['paired_gain']['all_positive']
    print('PASS: unchanged recipe, exact temporal data contract, paired gains and sample SD')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root is required unless --self-check is used')
    else:
        main(args.root)
