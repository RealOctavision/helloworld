"""Confirm January label scaling on three seeds after run_remaining completes."""
import argparse
import json
from pathlib import Path
import statistics
import time


SEEDS = [42, 43, 44]
BUDGETS = [1000, 5000]


def confirmation_plan(selected, screen):
    configs = []
    for budget in BUDGETS:
        expected = dict(selected, name='Scale_' + selected['name'], seed=42,
                        budget=budget, batch=256)
        saved = [c for c in screen if c['seed'] == 42 and c['budget'] == budget]
        assert saved == [expected], 'Scale screen must match the selected teacher exactly'
        configs.extend(dict(saved[0], seed=seed) for seed in SEEDS)
    return configs


def check_data_contract(manifest):
    downstream = manifest['downstream']
    assert len(manifest['classes']) == 20
    assert downstream['train_month'] == '202501' and downstream['validation_month'] == '202502'
    assert downstream['per_class_train'] == 5000 and downstream['validation_per_class'] == 200
    for seed in SEEDS:
        nested = downstream['nested_preserved'][str(seed)]
        assert nested['first_1000_per_class_all_fields_exact'] is True
        assert all(budget in nested['budgets'] for budget in BUDGETS)
    for name, count, month in [('validation.npz', 4000, '202502'),
                             *[(f'train_seed{s}.npz', 100000, '202501') for s in SEEDS]]:
        summary = manifest['summaries'][name]
        assert summary['rows'] == count and summary['shape'] == [count, 3, 30]
        assert summary['dates'] and all(day.startswith(month) for day in summary['dates'])


def summarize(rows):
    groups = []
    for budget in BUDGETS:
        group = sorted((row for row in rows if row['config']['budget'] == budget),
                       key=lambda row: row['config']['seed'])
        assert [r['config']['seed'] for r in group] == SEEDS
        values = [r['val']['macro_f1'] for r in group]
        groups.append(dict(budget=budget, seeds=SEEDS, values=values,
                           mean=statistics.mean(values), sd=statistics.stdev(values)))
    differences = [large - small for small, large in zip(groups[0]['values'], groups[1]['values'])]
    gain = dict(comparison='5000-1000', seeds=SEEDS, values=differences,
                mean=statistics.mean(differences), sd=statistics.stdev(differences))
    next_stage = ('matched_scratch_5000_control' if all(d > 0 for d in differences)
                  else 'review_scale_seed_variation')
    return dict(status='stage_complete', selection='February validation only', rows=rows,
                confirmed=groups, paired_gain=gain, next_stage=next_stage,
                next_stage_reason='All three paired gains positive' if all(d > 0 for d in differences)
                else 'Scaling gain is not consistent across seeds',
                next_stage_automatic=False,
                repeat_scope='Three downstream seeds; fixed public initialization and February validation')


def main(root):
    # Imports stay inside the GPU entry point so --self-check uses only stdlib.
    import torch
    import runner
    import run_loop

    root = root.resolve()
    work = root / 'expanded'
    previous = json.loads((work / 'generalization_summary.json').read_text())
    assert previous['status'] == 'stage_complete', 'Run run_remaining.py to completion first'
    teacher = json.loads((work / 'teacher_summary.json').read_text())
    assert teacher['status'] == 'stage_complete' and teacher['selection'] == 'February only'
    selected = teacher['selected']['config']
    screen = json.loads((work / 'scale_plan.json').read_text())['configs']
    configs = confirmation_plan(selected, screen)
    manifest = json.loads((work / 'data_manifest.json').read_text())
    check_data_contract(manifest)
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    assert runner.legacy.digest(runner.legacy.CHECKPOINT) == run_loop.teacher_lab.PUBLIC_SHA256
    data_hashes = {}
    for name in ['validation.npz', *[f'train_seed{s}.npz' for s in SEEDS]]:
        data_hashes[name] = runner.legacy.digest(work / name)
        assert data_hashes[name] == manifest['artifacts'][name], name
    for config in configs:
        if config['seed'] == 42:
            assert (runner.output_dir(work, config) / 'metrics.json').exists(), 'Seed42 screen must already exist'
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runner.atomic_json(work / 'scale_confirmation_plan.json', dict(configs=configs,
        selection='February validation only; exact selected teacher and existing nested January rows',
        cached_seeds=[42], new_seeds=[43, 44], budgets=BUDGETS,
        source_hashes=dict(data_hashes, driver=runner.legacy.digest(__file__),
                          scale_plan=runner.legacy.digest(work / 'scale_plan.json'),
                          teacher_summary=runner.legacy.digest(work / 'teacher_summary.json')),
        reference_tests='March-April-May excluded from all decisions'))
    # Validate both cached baselines before spending GPU time on new repetitions.
    cached = {c['budget']: run_loop.run(work, c) for c in configs if c['seed'] == 42}
    rows = []
    for config in configs:
        # Existing seed42 runs pass the same config/source/checkpoint checks as new runs.
        record = cached[config['budget']] if config['seed'] == 42 else run_loop.run(work, config)
        rows.append(dict(config=record['config'], val=record['val'], train=record['train'],
                         run_dir=str(runner.output_dir(work, config)),
                         checkpoint_sha256=record['checkpoint_sha256'],
                         optimization_seconds=record['optimization_seconds'],
                         cached_seed42=config['seed'] == 42))
        runner.atomic_json(work / 'scale_confirmation_summary.json', dict(status='running', rows=rows))
    summary = summarize(rows)
    runner.atomic_json(work / 'scale_confirmation_summary.json', summary)
    runner.atomic_json(work / 'progress.json', dict(status='scale_confirmation_stage_complete',
        next_stage=summary['next_stage'], next_stage_automatic=False, updated_unix=time.time()))
    print('SCALE_CONFIRMATION_STAGE_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def self_check():
    selected = dict(name='T_refined_bn1_cosine_lr0.001', model='M2', seed=42, budget=200,
                    lr=.001, tap='refined', bn_freeze=True, bn_affine_freeze=False,
                    schedule='cosine', batch=128)
    screen = [dict(selected, name='Scale_' + selected['name'], budget=n, batch=256)
              for n in [200, *BUDGETS]]
    configs = confirmation_plan(selected, screen)
    assert [(c['budget'], c['seed']) for c in configs] == [(n, s) for n in BUDGETS for s in SEEDS]
    assert all(c['name'] == screen[0]['name'] and c['model'] == 'M2' and c['batch'] == 256 for c in configs)
    manifest = json.loads((Path(__file__).parent / 'data_manifest.json').read_text())
    check_data_contract(manifest)
    manifest['downstream']['nested_preserved']['43']['first_1000_per_class_all_fields_exact'] = False
    try:
        check_data_contract(manifest)
    except AssertionError:
        pass
    else:
        raise AssertionError('Changed nesting contract was accepted')
    rows = [dict(config=c, val=dict(macro_f1=.8 + (c['budget'] == 5000) * .05
                                   + (c['seed'] - 43) * .01)) for c in configs]
    summary = summarize(rows)
    assert abs(summary['confirmed'][0]['mean'] - .8) < 1e-12
    assert abs(summary['confirmed'][0]['sd'] - .01) < 1e-12
    assert abs(summary['paired_gain']['mean'] - .05) < 1e-12
    assert summary['next_stage'] == 'matched_scratch_5000_control'
    rows[-1]['val']['macro_f1'] = .7
    assert summarize(rows)['next_stage'] == 'review_scale_seed_variation'
    print('PASS: exact scale configs, nested January/February contract, sample SD and paired progression')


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
