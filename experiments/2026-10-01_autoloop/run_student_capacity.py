"""Three width4 fits paired with saved width2 CE/clean-KD/robust-KD controls."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import runner
import student_lab
import student_width4
import generalization_lab as g
from run_student_stage import run
from run_pretrain_followup import finite_numbers
from run_size_augmentation import VARIANTS


def configurations(control):
    assert control['status'] == 'stage_complete' and len(control['rows']) == 3
    result = []
    for row in control['rows']:
        config = row['config']
        assert config['architecture'] == 'width2' and config['feature_weight'] == 0
        assert config['budget'] == 5000 and config['packets'] == 30 and config['batch'] == 128
        result.append(dict(config, name='Capacity_width4_'+row['role'], architecture='width4',
            capacity_variant_sha256=student_width4.source_sha256()))
    return result


def main(root, seed):
    root = root.resolve(); work = root/'expanded'; report = root/f'student_capacity/seed{seed}'
    read = lambda p: json.loads(p.read_text())
    digest = runner.legacy.digest
    source = root/f'robust_teacher_distillation/seed{seed}/summary.json'
    control = read(source)
    configs = configurations(control)
    assert all(c['seed'] == seed for c in configs)
    manifest = read(work/'data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    data = {name: digest(work/name) for name in [f'train_seed{seed}.npz', 'validation.npz']}
    assert all(value == manifest['artifacts'][name] for name, value in data.items())
    assert data == control['plan']['data_sha256']
    for module in [student_lab, runner, runner.legacy, g]:
        assert digest(module.__file__) == control['plan']['source_sha256'][Path(module.__file__).name]
    for row in control['rows']:
        out = Path(row['run_dir'])
        assert read(out/'metrics.json')['status'] == 'complete'
        assert digest(out/'best.pt') == row['checkpoint_sha256']
    monthly = {m:root/f'evaluation/evaluation_{m}.npz' for m in ['202503','202504','202505']}
    previous = read(root/'scaled_reference/summary.json')
    assert all(digest(p) == previous['plan']['evaluation_sha256'][m] for m,p in monthly.items())
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    plan = dict(configs=configs, new_fit_limit=3, control_summary_sha256=digest(source),
        controls=control['rows'], data_sha256=data, monthly_sha256={m:digest(p) for m,p in monthly.items()},
        source_sha256={Path(p).name:digest(p) for p in [__file__, student_width4.__file__, student_lab.__file__,
            runner.__file__, runner.legacy.__file__, g.__file__, __import__('run_student_stage').__file__]},
        selection='Original4000 clean February validation only for checkpoint selection; all three arms reported',
        scope='Continuous-input CNN channels64/128/128 versus128/256/256; same30 packets,100000 January rows and learning recipe',
        limitation='Adaptive capacity screening at seed42. Old monthly references are already observed. No new reserved-cohort predictions.',
        runtime=dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    report.mkdir(parents=True, exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json', plan)
    with np.load(work/'validation.npz', allow_pickle=False) as archive:
        val = dict(archive)
    rows = []; initial = None
    with student_width4.enabled():
        for prior, config in zip(control['rows'], configs):
            runner.atomic_json(report/'progress.json', dict(status='running', current=config, completed=len(rows)))
            row = run(work, config); finite_numbers(row)
            initial = row['initial_main_sha256'] if initial is None else initial
            assert row['initial_main_sha256'] == initial
            out = Path(row['run_dir'])
            with (out/'history.csv').open(newline='') as stream:
                finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)])
            assert all(torch.isfinite(v).all() for v in torch.load(out/'best.pt', weights_only=True, map_location='cpu').values())
            model, loaded, record = g.load_run(work, out, 'cuda')
            predictions = {v:g.scores(model, val['X'], loaded, 'cuda', v).argmax(1).numpy() for v in VARIANTS}
            february = {v:runner.metrics(val['y'], predictions[v]) for v in VARIANTS}
            assert february['baseline']['macro_f1'] == record['val']['macro_f1']
            path = report/f"{prior['role']}_february_predictions.npz"
            np.savez_compressed(path, id=val['id'], y=val['y'], **predictions)
            row['predictions_sha256'] = digest(path)
            del model
            references = {}
            for month, path in monthly.items():
                variants = VARIANTS if month == '202503' else ['baseline']
                evaluated = g.evaluate(work, out, path, variants=variants, save_predictions=False)
                references[month] = {v:evaluated[v]['metrics']['natural'] for v in variants}
            row.update(role=prior['role'], february=february, references=references,
                width2_february_gain_pp={v:100*(february[v]['macro_f1']-prior['february'][v]['macro_f1']) for v in VARIANTS},
                width2_monthly_gain_pp={m:100*(references[m]['baseline']['macro_f1']-prior['references'][m]['baseline']['macro_f1']) for m in monthly})
            finite_numbers(row); rows.append(row)
            runner.atomic_json(report/'summary.json', dict(status='running', plan=plan, rows=rows))
            print('CAPACITY_RESULT', json.dumps(dict(role=row['role'], parameters=row['inference_parameters'],
                february={v:metrics['macro_f1'] for v,metrics in february.items()}, width2_gain_pp=row['width2_february_gain_pp'],
                monthly_gain_pp=row['width2_monthly_gain_pp'])), flush=True)
    runner.atomic_json(report/'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    runner.atomic_json(report/'progress.json', dict(status='stage_complete', completed=len(rows)))
    print('CAPACITY_STAGE_COMPLETE', seed, len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=[42,43,44], default=42)
    args = parser.parse_args()
    main(args.root, args.seed)
