"""Matched fresh students: CE, clean-teacher KD, SIZE-augmented-teacher KD."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from run_student_followup import configuration, paired_gain
from run_size_augmentation import VARIANTS
from run_pretrain_followup import finite_numbers


def configs_for(selected, teachers, seed):
    configs = [configuration(selected,seed=seed,budget=5000)]
    configs[0]['name'] = 'RobustTeacher_CE'
    for role in ['clean','mix25']:
        teacher = teachers[role]
        assert teacher['config']['seed'] == seed and teacher['config']['budget'] == 5000
        config = configuration(selected,role,teacher,seed=seed,budget=5000,alpha=.5)
        config['name'] = 'RobustTeacher_KD_' + role
        configs.append(config)
    return configs


def main(root,seed):
    import torch
    import runner,student_lab,teacher_lab,pretrain_lab,generalization_lab as g
    from run_student_stage import teacher_run
    root = root.resolve(); work = root/'expanded'; report = root/'robust_teacher_distillation'/f'seed{seed}'
    read = lambda p: json.loads(p.read_text())
    teacher_study = root/f'scaled_size_mixture/seed{seed}'
    prior = read(teacher_study/'summary.json')
    assert prior['status'] == 'stage_complete'
    selected = read(work/'student_summary.json')['selected']
    assert selected['architecture'] == 'width2' and selected['feature_weight'] == 0
    assert selected['lr'] == .003 and selected['tau'] == 2 and selected['packets'] == 30
    manifest = read(work/'data_manifest.json')
    runner.legacy.CLASSES = manifest['classes']
    runner.legacy.CHECKPOINT = work/'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    data_hashes = {name:runner.legacy.digest(work/name) for name in [f'train_seed{seed}.npz','validation.npz']}
    assert all(value == manifest['artifacts'][name] for name,value in data_hashes.items())
    teachers = {}
    for row in prior['rows']:
        role = row['role']; teacher_work = teacher_study/role
        teachers[role] = teacher_run(teacher_work,row['config'])
        assert teachers[role]['sha256'] == row['checkpoint_sha256']
        teacher_manifest = read(teacher_work/'data_manifest.json')
        assert teacher_manifest['original_sha256'] == data_hashes[f'train_seed{seed}.npz']
        assert teacher_manifest['classes'] == manifest['classes']
        assert teacher_manifest['artifacts']['validation.npz'] == data_hashes['validation.npz']
    assert set(teachers) == {'clean','mix25'}
    configs = [student_lab.settings(c) for c in configs_for(selected,teachers,seed)]
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monthly = {month:root/f'evaluation/evaluation_{month}.npz' for month in ['202503','202504','202505']}
    previous = read(root/'scaled_reference/summary.json')
    assert all(runner.legacy.digest(path) == previous['plan']['evaluation_sha256'][month] for month,path in monthly.items())
    plan = dict(seed=seed,configs=configs,teachers=teachers,new_fit_limit=3,data_sha256=data_hashes,
        input_sha256={str(p.relative_to(root)):runner.legacy.digest(p) for p in [*monthly.values(),teacher_study/'summary.json']},
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__,runner.__file__,runner.legacy.__file__,
            student_lab.__file__,teacher_lab.__file__,pretrain_lab.__file__,g.__file__,
            __import__('run_student_followup').__file__,__import__('run_student_stage').__file__,
            __import__('run_size_augmentation').__file__,__import__('run_pretrain_followup').__file__]},
        selection='Unchanged clean February macro-F1 checkpoint selection; no teacher/student hyperparameter sweep',
        comparison='Three fresh students, same original100000 labeled flows and initialization; only KD teacher differs between two KD arms',
        limit='Adaptive follow-up of saved matched teachers. February and March-May already observed; references and synthetic stress are not independent tests.')
    report.mkdir(parents=True,exist_ok=True)
    if (report/'plan.json').exists():
        assert read(report/'plan.json') == plan
    else:
        runner.atomic_json(report/'plan.json',plan)
    with np.load(work/'validation.npz',allow_pickle=False) as archive:
        val = dict(archive)
    rows = []; initial = None
    try:
        for role,config in zip(['ce','kd_clean','kd_mix25'],configs):
            runner.atomic_json(report/'progress.json',dict(status='running',current=config,completed=len(rows)))
            record = student_lab.train_one(work,config); finite_numbers(record)
            initial = record['initial_main_sha256'] if initial is None else initial
            assert record['initial_main_sha256'] == initial
            out = runner.output_dir(work,config)
            with (out/'history.csv').open(newline='') as stream:
                finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)])
            pretrain_lab.finite_state(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
            model,loaded,_ = g.load_run(work,out,'cuda')
            predictions = {v:g.scores(model,val['X'],loaded,'cuda',v).argmax(1).numpy() for v in VARIANTS}
            february = {v:runner.metrics(val['y'],predictions[v]) for v in VARIANTS}
            assert february['baseline']['macro_f1'] == record['val']['macro_f1']
            prediction_path = report/f'{role}_february_predictions.npz'
            np.savez_compressed(prediction_path,id=val['id'],y=val['y'],**predictions)
            del model
            torch.cuda.empty_cache()
            references = {}
            for month,path in monthly.items():
                variants = VARIANTS if month == '202503' else ['baseline']
                evaluated = g.evaluate(work,out,path,variants=variants,save_predictions=False)
                references[month] = {v:evaluated[v]['metrics']['natural'] for v in variants}
            row = dict(role=role,config=config,val=record['val'],february=february,references=references,
                run_dir=str(out),checkpoint_sha256=record['checkpoint_sha256'],initial_main_sha256=initial,
                predictions_sha256=runner.legacy.digest(prediction_path),optimization_seconds=record['optimization_seconds'])
            finite_numbers(row); rows.append(row)
            runner.atomic_json(report/'summary.json',dict(status='running',rows=rows,plan=plan))
            print('ROBUST_TEACHER_STUDENT_RESULT',json.dumps(dict(role=role,
                february={v:february[v]['macro_f1'] for v in VARIANTS},
                monthly={m:v['baseline']['macro_f1'] for m,v in references.items()})),flush=True)
        assert len(rows) == 3
        comparisons = dict(kd_clean_vs_ce=paired_gain(rows[0],rows[1]),kd_mix25_vs_ce=paired_gain(rows[0],rows[2]),
            kd_mix25_minus_kd_clean_pp={v:100*(rows[2]['february'][v]['macro_f1']-rows[1]['february'][v]['macro_f1']) for v in VARIANTS},
            monthly_mix25_minus_clean_pp={m:100*(rows[2]['references'][m]['baseline']['macro_f1']-
                rows[1]['references'][m]['baseline']['macro_f1']) for m in monthly})
        runner.atomic_json(report/'summary.json',dict(status='stage_complete',rows=rows,plan=plan,comparisons=comparisons))
        runner.atomic_json(report/'progress.json',dict(status='stage_complete',completed=3))
        print('ROBUST_TEACHER_STUDENT_COMPLETE',json.dumps(comparisons),flush=True)
    except Exception as error:
        runner.atomic_json(report/'summary.json',dict(status='failed',rows=rows,plan=plan,error=str(error)))
        raise


def self_check():
    root = Path(__file__).parent/'current_runtime_results'
    read = lambda p: json.loads(p.read_text())
    selected = read(root/'expanded/student_summary.json')['selected']
    rows = read(root/'scaled_size_mixture/seed42/summary.json')['rows']
    teachers = {r['role']:dict(config=r['config'],path=r['run_dir']+'/best.pt',sha256=r['checkpoint_sha256']) for r in rows}
    configs = configs_for(selected,teachers,42)
    previous = read(root/'expanded/runs/seed42_n5000/Followup_b128_ce_a0p5/metrics.json')['config']
    import student_lab
    assert dict(student_lab.settings(configs[0]),name=previous['name']) == previous
    clean,mix = [{k:v for k,v in c.items() if k != 'name' and not k.startswith('teacher_')} for c in configs[1:]]
    assert clean == mix and len({c['name'] for c in configs}) == 3
    assert all(c['teacher_label_budget'] == c['budget'] == 5000 for c in configs[1:])
    try:
        configs_for(selected,teachers,43)
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched teacher seed accepted')
    print('PASS: saved CE recipe unchanged, KD arms differ only by teacher, equal label budgets and matched seeds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    parser.add_argument('--self-check',action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    elif args.root is None:
        parser.error('--root required')
    else:
        main(args.root,args.seed)
