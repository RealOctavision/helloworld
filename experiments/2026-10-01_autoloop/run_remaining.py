"""Run students, then evaluate validation-selected checkpoints under fixed conditions."""
import argparse
import json
from pathlib import Path
import time

import torch
import check_stage_outputs
import generalization_lab as evaluation
import runner
import run_student_stage


def stress_variants(config):
    packets = config.get('packets', 30)
    return [name for name in evaluation.VARIANTS
            if not name.startswith('prefix') or int(name[6:]) < packets]


def main(root):
    root = Path(root).resolve()
    work = root / 'expanded'
    check_stage_outputs.check_teacher(root / 'teacher')
    check_stage_outputs.check_transfer(work)
    summary = run_student_stage.main(root)
    selected = summary['teacher_selection']['selected']
    runs = []
    for seed in [42, 43, 44]:
        teacher = selected['runs'][str(seed)]
        runs.append(dict(role='teacher', seed=seed, work=teacher['work'],
                         run_dir=str(Path(teacher['path']).parent), config=teacher['config']))
        for role, model in [('student_CE', 'M3'), ('student_KD', 'M5')]:
            row = next(r for r in summary['confirmed'][model] if r['config']['seed'] == seed)
            runs.append(dict(role=role, seed=seed, work=str(work),
                             run_dir=row['run_dir'], config=row['config']))
    extra = summary['extra_label_teacher']
    runs.append(dict(role='student_KD_teacher5000', seed=42, work=str(work),
                     run_dir=extra['run_dir'], config=extra['config']))
    sources = [root / 'evaluation' / f'evaluation_{month}.npz' for month in ['202503', '202504', '202505']]
    assert all(path.exists() for path in sources), 'Reference datasets must be uploaded first'
    open_set = root / 'evaluation/open_set_202503.npz'
    assert open_set.exists(), 'Open-set dataset must be uploaded first'
    plan = dict(selection='February validation only; checkpoints selected before reference evaluation',
                runs=runs, source_hashes={p.name: runner.legacy.digest(p) for p in [*sources, open_set]},
                reference_note='March-April-May were observed earlier; open-set mixture has artificial prevalence')
    runner.atomic_json(work / 'evaluation_model_plan.json', plan)
    torch.set_num_threads(2)
    rows = []
    for run in runs:
        for source in sources:
            variants = (stress_variants(run['config']) if run['seed'] == 42 and source == sources[0]
                        and run['role'] != 'student_KD_teacher5000' else ['baseline'])
            runner.atomic_json(work / 'progress.json', dict(status='running', stage='generalization',
                current=dict(role=run['role'], seed=run['seed'], source=source.name), updated_unix=time.time()))
            results = evaluation.evaluate(run['work'], run['run_dir'], source, variants=variants)
            rows.append(dict(role=run['role'], seed=run['seed'], source=source.name, results=results))
            runner.atomic_json(work / 'generalization_summary.json', dict(status='running', rows=rows))
        if run['seed'] == 42:
            results = evaluation.evaluate(run['work'], run['run_dir'], open_set, variants=['baseline'])
            rows.append(dict(role=run['role'], seed=42, source=open_set.name, results=results))
    benchmarks = []
    for run in runs:
        if run['seed'] == 42 and run['role'] in ['teacher', 'student_KD']:
            benchmarks.append(dict(role=run['role'], result=evaluation.benchmark_fresh(run['work'], run['run_dir'])))
    runner.atomic_json(work / 'generalization_summary.json', dict(status='stage_complete', rows=rows,
                       benchmarks=benchmarks, selection=plan['selection']))
    runner.atomic_json(work / 'progress.json', dict(status='generalization_stage_complete',
                       next_stage='adaptive_followup_from_observed_training_and_validation', updated_unix=time.time()))
    print('GENERALIZATION_STAGE_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
