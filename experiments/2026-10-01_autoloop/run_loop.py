"""Run a research stage; decisions use February validation, never reference-test scores."""
import argparse
import itertools
import json
from pathlib import Path
import statistics
import time

import torch
import runner
import teacher_lab


def configuration(name, **changes):
    config = dict(name=name, model='M2', seed=42, budget=200, lr=.0001,
                alpha=.5, tau=2., drop=None, tap='refined', bn_freeze=False,
                bn_affine_freeze=False, schedule='constant', freeze='none',
                max_epochs=120, patience=20, batch=128)
    config.update(changes)
    return config


def result(work, config):
    return json.loads((runner.output_dir(work, config) / 'metrics.json').read_text())


def run(work, config):
    runner.atomic_json(work / 'progress.json', dict(status='running', current=config,
                       updated_unix=time.time(), stage='teacher'))
    record = teacher_lab.train_one(work, config)
    print(json.dumps(dict(event='RESULT', name=config['name'], seed=config['seed'],
                     budget=config['budget'], validation_f1=record['val']['macro_f1'],
                     train_f1=record['train']['macro_f1']), ensure_ascii=False), flush=True)
    return record


def teacher_stage(work):
    screens = []
    for tap, bn, schedule in itertools.product(['refined', 'pooled'], [False, True], ['constant', 'cosine']):
        config = configuration(f'T_{tap}_bn{int(bn)}_{schedule}')
        config.update(tap=tap, bn_freeze=bn, schedule=schedule)
        screens.append(config)
    runner.atomic_json(work / 'teacher_screen_plan.json', dict(configs=screens,
        selection='February macro-F1, tie break validation CE; seed42 screening then3seed confirmation',
        reference_tests='March-April-May previously observed; excluded from decisions'))
    for config in screens:
        run(work, config)
    best = max(screens, key=lambda c: result(work, c)['val']['macro_f1'])
    refinements = []
    for lr in [.00003, .0003, .001]:
        config = dict(best, name=best['name'] + f'_lr{lr}', lr=lr)
        refinements.append(config)
    for freeze in ['head', 'last']:
        refinements.append(dict(best, name=best['name'] + '_' + freeze, freeze=freeze))
    if best['bn_freeze']:
        refinements.append(dict(best, name=best['name'] + '_bn_affine_fixed', bn_affine_freeze=True))
    runner.atomic_json(work / 'teacher_refinement_plan.json', dict(
        reason='highest seed42 February validation among factorial screen', parent=best, configs=refinements))
    for config in refinements:
        run(work, config)
    candidates = sorted(screens + refinements, key=lambda c: result(work, c)['val']['macro_f1'], reverse=True)
    # Include the original recipe as a control in every3seed confirmation.
    control = next(c for c in screens if c['name'] == 'T_refined_bn0_constant')
    finalists = list({c['name']: c for c in [*candidates[:2], control]}.values())
    for candidate in finalists:
        for seed in [43, 44]:
            run(work, dict(candidate, seed=seed))
    records = []
    for candidate in finalists:
        values = [result(work, dict(candidate, seed=seed))['val']['macro_f1'] for seed in [42, 43, 44]]
        records.append(dict(config=candidate, mean=statistics.mean(values), sd=statistics.stdev(values), seeds=values))
    selected = max(records, key=lambda r: r['mean'])
    summary = dict(status='stage_complete', selection='February only', selected=selected,
                   confirmed=records, screened=[dict(config=c, val=result(work, c)['val']) for c in screens + refinements])
    runner.atomic_json(work / 'teacher_summary.json', summary)
    runner.atomic_json(work / 'progress.json', dict(status='teacher_stage_complete', selected=selected,
                       next_stage='data_scale_and_representation_pretraining', updated_unix=time.time()))
    print('TEACHER_STAGE_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def scale_stage(work):
    selected = json.loads((work / 'teacher_summary.json').read_text())['selected']['config']
    plans = [dict(selected, name='Scale_' + selected['name'], seed=seed, budget=budget, batch=256)
             for budget in [1000, 5000] for seed in [42, 43, 44]]
    runner.atomic_json(work / 'scale_plan.json', dict(configs=plans,
        reason='Teacher recipe selected on February; same nested source rows, expanded label budgets'))
    for config in plans:
        run(work, config)
    rows = [dict(config=c, val=result(work, c)['val'], train=result(work, c)['train']) for c in plans]
    runner.atomic_json(work / 'scale_summary.json', dict(status='stage_complete', rows=rows))
    runner.atomic_json(work / 'progress.json', dict(status='scale_stage_complete',
                       next_stage='historical_pretraining', updated_unix=time.time()))
    print('SCALE_STAGE_COMPLETE', json.dumps(rows, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--stage', choices=['teacher', 'scale'], default='teacher')
    args = parser.parse_args()
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((args.work / 'data_manifest.json').read_text())
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = args.work / '30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    for name, digest in manifest['artifacts'].items():
        assert runner.legacy.digest(args.work / name) == digest, name
    (teacher_stage if args.stage == 'teacher' else scale_stage)(args.work)


if __name__ == '__main__':
    main()
